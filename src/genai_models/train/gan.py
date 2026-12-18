import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from .. import config
from ..data import phenobench as pb
from ..data.quadrants import load_catalogue, load_split
from ..data.streams import GanCrops
from ..models import flux
from ..models.discriminator import LatentD, OASISDiscriminator
from ..models.losses import labelmix, oasis_d_loss, oasis_g_loss, translate_pair
from .common import EMA, reseed, save_atomic
FIXED = {'mode': 'oasis', 'stage_cond': 1, 'g_norm': 'group', 'resample': 'bilinear', 'diffaug': 'translation', 'policy': 'translation', 'num_up': 7}

def build_generator(a, dev):
    nc_g = pb.NUM_CLASSES + 3
    if a.gen == 'spade':
        from ..models.gan_spadeg import SPADEGenerator
        return (SPADEGenerator(nc_g, a.z_dim, a.ch_g).to(dev), {})
    if a.gen == 'unet':
        from ..models.gan_unet import UNetGenerator
        return (UNetGenerator(nc_g, a.z_dim, a.ch_g).to(dev), {})
    if a.gen == 'gat':
        from ..models.gan_gat import LatentGAN
        gen = LatentGAN(a.z_dim, a.vae_repo, a.vae_revision).to(dev)
        vae = flux.load_vae(a.vae_repo, a.vae_revision, torch.float32, dev)
        if a.vae_grad_ckpt:
            vae.enable_gradient_checkpointing()
        gen.set_vae(vae)
        return (gen, {'gat_conv_head': 1, 'vae_revision': a.vae_revision})
    raise SystemExit(f'unknown generator {a.gen!r} (spade | unet | gat)')

def compile_models(gen, disc, mode):
    torch._dynamo.config.cache_size_limit = 64
    if getattr(gen, 'latent', False):
        gen.net.compile(mode=mode)
        for m in (gen.vae.encoder, gen.vae.decoder):
            m.compile(mode=mode)
    else:
        gen.compile(mode=mode)
    disc.compile(mode=mode)

def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda'
    if a.crop_size != 512:
        raise SystemExit("the published GAN arms train on 512 crops (gan_gat's token grid is fixed)")
    num_up = FIXED['num_up']
    pool = load_split(a.splits, a.train_split)
    ds = GanCrops(a.cache, load_catalogue(a.quadrants), pool, crop=a.crop_size, p_weed=a.p_weed, p_crop=a.p_crop, jitter=a.jitter, size_w=bool(a.size_w), seed=a.seed, limit=a.limit)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    resume = os.path.join(a.out, 'latest.pt')
    ck = torch.load(resume, map_location='cpu', weights_only=False) if os.path.exists(resume) else None
    if ck is not None and ck['args'].get('gen') != a.gen:
        raise SystemExit(f"{resume} is a {ck['args'].get('gen')!r} run, the config says {a.gen!r}")
    latent = a.gen == 'gat'
    lambda_latd = getattr(a, 'lambda_latd', 0.0)
    gen, gen_fields = build_generator(a, dev)
    disc = OASISDiscriminator(pb.NUM_CLASSES, a.ch_d).to(dev)
    betas = (a.beta1, a.beta2)
    opt_g = torch.optim.Adam(gen.parameters(), lr=a.lr_g, betas=betas, fused=True)
    opt_d = torch.optim.Adam(disc.parameters(), lr=a.lr_d, betas=betas, fused=True)
    latd = opt_latd = None
    if latent and lambda_latd:
        latd = LatentD(gen.cond_latent_nc).to(dev)
        opt_latd = torch.optim.Adam(latd.parameters(), lr=a.lr_d, betas=betas, fused=True)
    discs = [m for m in (disc, latd) if m is not None]
    ema = EMA(gen, a.ema) if a.ema else None
    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(a.amp)
    scaler = torch.amp.GradScaler('cuda', enabled=a.amp == 'fp16')
    start_iter = 0
    aug_p = 0.0 if a.ada_target else 1.0
    if ck is not None:
        gen.load_state_dict(ck['gen'])
        disc.load_state_dict(ck['disc'])
        opt_g.load_state_dict(ck['opt_g'])
        opt_d.load_state_dict(ck['opt_d'])
        if latd is not None and ck.get('latd'):
            latd.load_state_dict(ck['latd'])
            opt_latd.load_state_dict(ck['opt_latd'])
        start_iter = ck['iter']
        aug_p = ck.get('aug_p', aug_p)
        if ema and ck.get('ema'):
            live = gen.state_dict()
            ema.shadow = {k: v.to(torch.float32).to(live[k].device) for k, v in ck['ema'].items() if k in ema.shadow}
        print(f'[resume] {resume} @ iter {start_iter}')
        del ck
    args = {**vars(a), **FIXED, **gen_fields, 'quadrants': len(ds.names)}
    with open(os.path.join(a.out, 'args.json'), 'w') as f:
        json.dump(args, f, indent=2)
    with open(os.path.join(a.out, 'launches.jsonl'), 'a') as f:
        f.write(json.dumps({'start_iter': start_iter, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'args': vars(a)}) + '\n')
    if a.compile != 'none':
        compile_models(gen, disc, a.compile)
        if latd is not None:
            latd.compile(mode=a.compile)
    print(f'[{a.arm}] G {sum((p.numel() for p in gen.parameters())) / 1000000.0:.1f}M params, D {sum((p.numel() for p in disc.parameters())) / 1000000.0:.1f}M, {len(ds.names)} {a.train_split} quadrants, crop {a.crop_size}, p={aug_p:.2f}, compile={a.compile}, reuse_fake={a.reuse_fake}' + (f', latent D {sum((p.numel() for p in latd.parameters())) / 1000000.0:.1f}M x {lambda_latd}' if latd is not None else ''), flush=True)

    def gen_forward(oh):
        if latent:
            t = gen.tokens(oh)
            return (t, gen.decode(t, *oh.shape[-2:]))
        return (None, gen(oh))
    if start_iter:
        ds.start_iter = start_iter
        reseed(a.seed, 0, start_iter)
        print(f'[resume] crop stream and torch draws reseeded from (seed {a.seed}, iter {start_iter})', flush=True)
    reuse = bool(a.reuse_fake)
    it = start_iter
    t0 = time.time()
    losses = {'d': 0.0, 'g': 0.0, 'dabs': 0.0, 'rt': 0.0, 'ld': 0.0, 'lg': 0.0, 'n': 0}
    last_window = (0.0, 0.0)
    while it < a.iters:
        for batch in dl:
            if it >= a.iters:
                break
            real = batch['image'].to(dev, non_blocking=True)
            onehot = batch['onehot'].to(dev, non_blocking=True)
            wmap = batch['wmap'].to(dev, non_blocking=True)
            if latent:
                with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                    real_tok, real = gen.ae_pair(real)
            onehot3 = onehot[:, :pb.NUM_CLASSES]
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                if reuse:
                    tok_g, fake_g = gen_forward(onehot)
                    fake = fake_g.detach()
                    tok = tok_g.detach() if tok_g is not None else None
                else:
                    with torch.no_grad():
                        tok, fake = gen_forward(onehot)
                rng = torch.cuda.get_rng_state()
                r_in, r_lab, r_w = translate_pair(real, onehot3, wmap, p=aug_p)
                torch.cuda.set_rng_state(rng)
                f_in, _, _ = translate_pair(fake, onehot3, wmap, p=aug_p)
                d_real, d_fake = (disc(r_in), disc(f_in))
                d_loss = oasis_d_loss(d_real, d_fake, r_lab, pb.NUM_CLASSES, wmap=r_w)
                if a.lambda_lm:
                    mask, mixed = labelmix(r_lab, r_in.detach(), f_in.detach())
                    p_mixed = F.softmax(disc(mixed).float(), 1)
                    lm_target = mask * F.softmax(d_real.detach().float(), 1) + (1 - mask) * F.softmax(d_fake.detach().float(), 1)
                    d_loss = d_loss + a.lambda_lm * F.mse_loss(p_mixed, lm_target)
                with torch.no_grad():
                    margin = d_real.float().gather(1, r_lab[:, None])[:, 0] - d_real.float()[:, pb.NUM_CLASSES]
                    r_t = float(torch.sign(margin.flatten(1).mean(1)).mean())
                    d_abs = float(d_real.float().abs().mean())
            scaler.scale(d_loss).backward()
            scaler.step(opt_d)
            if latd is not None:
                opt_latd.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                    gh, gw = (onehot.shape[-2] // flux.TOKEN_F, onehot.shape[-1] // flux.TOKEN_F)
                    c_lat = gen.cond_latent(onehot)
                    ld_loss = F.relu(1 - latd(flux.latent_of(real_tok, gh, gw), c_lat)).mean() + F.relu(1 + latd(flux.latent_of(tok, gh, gw), c_lat)).mean()
                scaler.scale(ld_loss).backward()
                scaler.step(opt_latd)
                losses['ld'] += float(ld_loss.detach())
            for m in discs:
                m.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                tok, fake = (tok_g, fake_g) if reuse else gen_forward(onehot)
                f_in, f_lab, f_w = translate_pair(fake, onehot3, wmap, p=aug_p)
                g_loss = oasis_g_loss(disc(f_in), f_lab, pb.NUM_CLASSES, wmap=f_w)
                if latd is not None:
                    lg_loss = -latd(flux.latent_of(tok, gh, gw), c_lat).mean()
                    g_loss = g_loss + lambda_latd * lg_loss
                    losses['lg'] += float(lg_loss.detach())
            scaler.scale(g_loss).backward()
            for m in discs:
                m.requires_grad_(True)
            scaler.step(opt_g)
            scaler.update()
            if ema:
                ema.update()
            if a.ada_target and it % 4 == 0:
                aug_p += np.sign(r_t - a.ada_target) * (a.batch_size * 4) / 500000.0
                aug_p = float(np.clip(aug_p, 0.0, a.aug_p_max))
            losses['d'] += float(d_loss.detach())
            losses['g'] += float(g_loss.detach())
            losses['dabs'] += d_abs
            losses['rt'] += r_t
            losses['n'] += 1
            it += 1
            if it % a.log_every == 0:
                n = max(1, losses['n'])
                ips = losses['n'] * a.batch_size / (time.time() - t0)
                mem = torch.cuda.max_memory_allocated() / 2 ** 30
                line = f"it {it}/{a.iters}  d {losses['d'] / n:.3f}  g {losses['g'] / n:.3f}  |d| {losses['dabs'] / n:.2f}  rt {losses['rt'] / n:.2f}  p {aug_p:.2f}  {ips:.1f} img/s  {(time.time() - t0) / 60:.1f} min  peak {mem:.1f} GB" + (f"  latd {losses['ld'] / n:.3f} lg {losses['lg'] / n:.3f}" if latd is not None else '')
                print(line, flush=True)
                with open(os.path.join(a.out, 'log.jsonl'), 'a') as f:
                    f.write(json.dumps({'it': it, 'd': losses['d'] / n, 'g': losses['g'] / n, 'absd': losses['dabs'] / n, 'rt': losses['rt'] / n, 'p': aug_p}) + '\n')
                last_window = (losses['d'] / n, losses['g'] / n)
                losses = {'d': 0.0, 'g': 0.0, 'dabs': 0.0, 'rt': 0.0, 'ld': 0.0, 'lg': 0.0, 'n': 0}
                t0 = time.time()
            if it % a.ckpt_every == 0 or it == a.iters:
                if not all((np.isfinite(v) and abs(v) < 1000000.0 for v in last_window)):
                    print(f'[abort] diverged at it {it}: last window D {last_window[0]:.3g}, G {last_window[1]:.3g}; latest.pt keeps the last healthy checkpoint', flush=True)
                    sys.exit(3)
                tag = f'it{it:07d}'
                snap = {'gen': gen.state_dict(), 'ema': ema.shadow if ema else None, 'iter': it, 'args': args, 'num_up': num_up, 'aug_p': aug_p}
                save_atomic({**snap, 'disc': disc.state_dict(), 'opt_g': opt_g.state_dict(), 'opt_d': opt_d.state_dict(), **({'latd': latd.state_dict(), 'opt_latd': opt_latd.state_dict()} if latd is not None else {})}, resume)
                if a.keep_every and it % a.keep_every == 0:
                    save_atomic(snap, os.path.join(a.out, f'{tag}.pt'))
                print(f'[ckpt] {tag} -> {resume}', flush=True)
    print('done')

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, help='a resolved config (the runner writes one per run)')
    p.add_argument('--out', required=True, help='the run directory')
    args = p.parse_args(argv)
    a = config.namespace(config.load_file(args.config))
    a.out = os.path.abspath(args.out)
    train(a)
if __name__ == '__main__':
    main()
