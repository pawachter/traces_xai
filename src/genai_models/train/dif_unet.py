import argparse
import json
import os
import time
import numpy as np
import torch
import torch.distributed as dist
from .. import config
from ..data.conditioning import COND_CH
from ..data.quadrants import load_catalogue, load_split
from ..data.streams import DiffusionCrops
from ..models import dif_unet as mdl
from .common import EMA, lr_lambda, reseed, save_atomic

def train(a):
    from diffusers import AutoencoderKL, DDPMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    ddp = world > 1
    if a.batch_size * world != a.global_batch:
        raise SystemExit(f'batch_size {a.batch_size} x {world} GPUs != global_batch {a.global_batch}: set batch_size={a.global_batch // world} (the recipe is the global batch)')
    if ddp:
        dist.init_process_group(os.environ.get('DDP_BACKEND', 'nccl'))
    if local >= torch.cuda.device_count():
        print(f'[warn] LOCAL_RANK {local} >= {torch.cuda.device_count()} GPUs; sharing cuda:0', flush=True)
        local = 0
    torch.cuda.set_device(local)
    dev = f'cuda:{local}'
    is_main = rank == 0
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'off': torch.float32}[a.amp]
    L = {'local_files_only': True, 'revision': a.revision}
    vae = AutoencoderKL.from_pretrained(a.repo, subfolder='vae', torch_dtype=dtype, **L).to(dev).eval().requires_grad_(False)
    tok = CLIPTokenizer.from_pretrained(a.repo, subfolder='tokenizer', **L)
    te = CLIPTextModel.from_pretrained(a.repo, subfolder='text_encoder', torch_dtype=dtype, **L).to(dev).eval().requires_grad_(False)
    sched = DDPMScheduler.from_pretrained(a.repo, subfolder='scheduler', **L)
    model = mdl.build(a.repo, a.revision, cond_ch=COND_CH, hidden=a.hidden, dtype=torch.float32, device=dev)
    if a.grad_ckpt:
        model.unet.enable_gradient_checkpointing()
    model.train()
    new = {id(p) for p in model.new_parameters()}
    groups = [{'params': [p for p in model.parameters() if id(p) not in new], 'lr': a.lr}, {'params': [p for p in model.parameters() if id(p) in new], 'lr': a.lr_new}]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd, fused=True)
    sizes = [sum((p.numel() for p in g['params'])) / 1000000.0 for g in groups]
    ema = EMA(model, a.ema, ramp=True) if a.ema and is_main else None
    step = 0
    resume = os.path.join(a.out, 'latest.pt')
    if os.path.exists(resume):
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step = ck['step']
        if ema and ck.get('ema'):
            ema.shadow = {k: v.float().to(dev) for k, v in ck['ema'].items() if k in ema.shadow}
        if is_main:
            print(f'[resume] {resume} @ step {step}', flush=True)
    reseed(a.seed, rank, step)
    if a.compile != 'none':
        torch._dynamo.config.optimize_ddp = False
        model.compile(mode=a.compile)
    net = model
    if ddp:
        net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=False, static_graph=bool(a.grad_ckpt))
    pool = load_split(a.splits, a.train_split)
    ds = DiffusionCrops(a.cache, load_catalogue(a.quadrants), pool, crop=a.resolution, seed=a.seed, rank=rank, start_step=step, p_weed=a.p_weed, p_crop=a.p_crop, jitter=a.jitter, weed_w=a.weed_w, size_w=bool(a.size_w))
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    cfg_fields = {'cond_ch': COND_CH, 'hidden': a.hidden, 'spade': True, 'stage_cond': False}
    if is_main:
        os.makedirs(a.out, exist_ok=True)
        json.dump({**vars(a), **cfg_fields, 'world': world, 'quadrants': len(pool)}, open(os.path.join(a.out, 'args.json'), 'w'), indent=2)
        with open(os.path.join(a.out, 'launches.jsonl'), 'a') as f:
            f.write(json.dumps({'start_step': step, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'args': vars(a)}) + '\n')
        print(f'[dif_unet] {sizes[0]:.0f}M base + {sizes[1]:.1f}M new params, {len(pool)} {a.train_split} quadrants @ {a.resolution}, global batch {a.batch_size * world}, {a.steps * a.batch_size * world / 1000000.0:.2f}M samples', flush=True)
    ac = sched.alphas_cumprod.to(dev)
    snr_all = ac / (1 - ac)
    sf = vae.config.scaling_factor
    acc = {'loss': 0.0, 'mse': 0.0, 'n': 0}
    t0, step0 = (time.time(), step)
    emb_cache = {}

    def text_emb(cap):
        if cap not in emb_cache:
            ids = tok([cap], padding='max_length', truncation=True, max_length=tok.model_max_length, return_tensors='pt').input_ids.to(dev)
            emb_cache[cap] = te(ids)[0][0].float()
        return emb_cache[cap]

    def snapshot(opt_state):
        return {'model': model.state_dict(), 'ema': ema.state_dict() if ema else None, 'opt': opt_state, 'step': step, 'cfg': cfg_fields, 'args': vars(a)}
    for batch in dl:
        if step >= a.steps:
            break
        cond = batch['cond'].to(dev, non_blocking=True)
        wmap = batch['wmap'].to(dev, non_blocking=True)
        with torch.no_grad():
            img = batch['image'].to(dev, non_blocking=True)
            lat = vae.encode(img.to(dtype)).latent_dist.sample().float() * sf
            caps = list(batch['caption'])
            if a.caption_dropout > 0:
                caps = ['' if float(torch.rand(())) < a.caption_dropout else c for c in caps]
            emb = torch.stack([text_emb(c) for c in caps])
        noise = torch.randn_like(lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (lat.shape[0],), device=dev).long()
        noisy = sched.add_noise(lat, noise, t)
        keep = (torch.rand(lat.shape[0], 1, 1, 1, device=dev) >= a.mask_dropout).float()
        with torch.autocast('cuda', dtype=dtype, enabled=a.amp != 'off'):
            pred = net(noisy, t, encoder_hidden_states=emb, cond=cond, keep=keep)
        err = (pred.float() - noise).pow(2).mean(1)
        per = (wmap * err).sum((1, 2)) / wmap.sum((1, 2))
        w_snr = snr_all[t].clamp(max=a.snr_gamma) / snr_all[t]
        loss = (w_snr * per).mean()
        loss.backward()
        for g, base in zip(opt.param_groups, (a.lr, a.lr_new)):
            g['lr'] = base * lr_lambda(step, a.warmup)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if ema:
            ema.update(step)
        acc['loss'] += float(loss.detach())
        acc['mse'] += float(err.mean().detach())
        acc['n'] += 1
        if is_main and step % a.log_every == 0:
            line = f"step {step}/{a.steps}  loss {acc['loss'] / acc['n']:.4f}  mse {acc['mse'] / acc['n']:.4f}  lr {opt.param_groups[0]['lr']:.2e}  weed {100 * float(batch['weed'].mean()):.2f}%  {(time.time() - t0) / 60:.1f} min  {(time.time() - t0) / max(1, step - step0):.2f} s/step  {step * a.batch_size * world / 1000.0:.0f}k samples  peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB"
            print(line, flush=True)
            with open(os.path.join(a.out, 'log.jsonl'), 'a') as stream:
                stream.write(json.dumps({'step': step, 'loss': acc['loss'] / acc['n'], 'lr': opt.param_groups[0]['lr']}) + '\n')
            acc = {'loss': 0.0, 'mse': 0.0, 'n': 0}
        if is_main and (step % a.ckpt_every == 0 or step == a.steps):
            save_atomic(snapshot(opt.state_dict()), resume)
            print(f'[ckpt] step {step} -> {resume}', flush=True)
        if is_main and a.keep_every and (step % a.keep_every == 0 or step == a.steps):
            snap = os.path.join(a.out, f'step{step:06d}.pt')
            save_atomic(snapshot(None), snap)
            print(f'[keep] step {step} -> {snap}', flush=True)
        if ddp and step % a.ckpt_every == 0:
            dist.barrier()
    if is_main:
        print('done', flush=True)
    if ddp:
        dist.destroy_process_group()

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
