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
from ..models import dif_pix as mdl
from .common import EMA, lr_lambda, reseed, save_atomic
BINS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)

def step_loss(net, real, planes, dmap, a, amp):
    b = real.shape[0]
    dev = real.device
    sigma = mdl.sigma_of(torch.rand(b, device=dev), a.shift).clamp(*mdl.SIGMA_CLAMP)
    eps = torch.randn_like(real)
    xs = (1 - sigma)[:, None, None, None] * real + sigma[:, None, None, None] * eps
    keep_m = (torch.rand(b, 1, 1, 1, device=dev) >= a.mask_dropout).float()
    keep_s = (torch.rand(b, 1, 1, 1, device=dev) >= a.stage_dropout).float()
    planes = torch.cat([planes[:, :pb.NUM_CLASSES] * keep_m, planes[:, pb.NUM_CLASSES:] * keep_s], 1)
    with torch.autocast('cuda', dtype=amp, enabled=amp is not None):
        pred = net(xs, planes, sigma)
    err = (pred - real).pow(2).mean(1)
    dm = F.interpolate(dmap[:, None], scale_factor=8, mode='nearest')[:, 0]
    per = (dm * err).sum((1, 2)) / dm.sum((1, 2))
    return ((per / sigma.clamp(min=a.sigma_clip) ** 2).mean(), per, sigma)

def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda'
    if a.crop_size != 512:
        raise SystemExit('dif_pix trains on 512 crops')
    amp = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'off': None}[a.amp]
    if a.precond and a.sigma_data is None:
        raise SystemExit('precond needs model.sigma_data (scripts/sigma_data.py measures it on train_1)')
    resume = os.path.join(a.out, 'latest.pt')
    ck = torch.load(resume, map_location='cpu', weights_only=False) if os.path.exists(resume) else None
    net = mdl.build(a).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(a.beta1, a.beta2), weight_decay=a.wd, fused=True)
    ema = EMA(net, a.ema, ramp=True)
    step = 0
    if ck is not None:
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step = ck['step']
        ema.shadow = {k: v.to(torch.float32).to(dev) for k, v in ck['ema'].items() if k in ema.shadow}
        print(f'[resume] {resume} @ step {step}', flush=True)
        del ck
    pool = load_split(a.splits, a.train_split)
    ds = GanCrops(a.cache, load_catalogue(a.quadrants), pool, crop=a.crop_size, p_weed=a.p_weed, p_crop=a.p_crop, jitter=a.jitter, size_w=False, seed=a.seed, limit=a.limit, start_iter=step, diffusion_wmap=True, weed_w=a.weed_w)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    if step:
        reseed(a.seed, 0, step)
        print(f'[resume] crop stream and torch draws reseeded from (seed {a.seed}, step {step})', flush=True)
    args = {**vars(a), 'quadrants': len(ds.names)}
    with open(os.path.join(a.out, 'args.json'), 'w') as f:
        json.dump(args, f, indent=2)
    with open(os.path.join(a.out, 'launches.jsonl'), 'a') as f:
        f.write(json.dumps({'start_step': step, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'args': vars(a)}) + '\n')
    if a.compile != 'none':
        net.compile(mode=a.compile)
    print(f'[{a.arm}] {mdl.count(net):.1f}M params, {len(ds.names)} {a.train_split} quadrants, batch {a.batch_size}, {a.workers} workers, precond={a.precond}, hires_blocks={a.hires_blocks}, attn_res={list(a.attn_res or [])}, {a.steps * a.batch_size / 1000000.0:.2f}M samples', flush=True)
    edges = torch.tensor(BINS[1:-1], device=dev)
    nb = len(BINS) - 1
    acc = {'loss': 0.0, 'n': 0, 'bin_err': torch.zeros(nb, device=dev), 'bin_n': torch.zeros(nb, device=dev)}
    last_window = 0.0
    t0 = time.time()
    net.train()
    for batch in dl:
        if step >= a.steps:
            break
        real = batch['image'].to(dev, non_blocking=True)
        planes = batch['onehot'].to(dev, non_blocking=True)
        dmap = batch['dmap'].to(dev, non_blocking=True)
        loss, per, sigma = step_loss(net, real, planes, dmap, a, amp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for g in opt.param_groups:
            g['lr'] = a.lr * lr_lambda(step, a.warmup)
        torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
        opt.step()
        step += 1
        ema.update(step)
        with torch.no_grad():
            bi = torch.bucketize(sigma, edges)
            acc['bin_err'].index_add_(0, bi, per.detach())
            acc['bin_n'].index_add_(0, bi, torch.ones_like(per))
        acc['loss'] += float(loss.detach())
        acc['n'] += 1
        if step % a.log_every == 0:
            n = max(1, acc['n'])
            be = (acc['bin_err'] / acc['bin_n'].clamp(min=1)).tolist()
            ips = n * a.batch_size / (time.time() - t0)
            line = f"step {step}/{a.steps}  loss {acc['loss'] / n:.4f}  lr {opt.param_groups[0]['lr']:.2e}  {ips:.1f} img/s  {(time.time() - t0) / 60:.1f} min  peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB  err/bin " + ' '.join((f'{e:.3f}' for e in be))
            print(line, flush=True)
            with open(os.path.join(a.out, 'log.jsonl'), 'a') as f:
                f.write(json.dumps({'step': step, 'loss': acc['loss'] / n, 'err_bin': be, 'bins': list(BINS), 'img_s': ips}) + '\n')
            last_window = acc['loss'] / n
            acc.update({'loss': 0.0, 'n': 0, 'bin_err': acc['bin_err'].zero_(), 'bin_n': acc['bin_n'].zero_()})
            t0 = time.time()
        if step % a.ckpt_every == 0 or step == a.steps:
            if not (np.isfinite(last_window) and abs(last_window) < 1000000.0):
                print(f'[abort] diverged at step {step}: last window loss {last_window:.3g}; latest.pt keeps the last healthy checkpoint', flush=True)
                sys.exit(3)
            tag = f'step{step:06d}'
            snap = {'model': net.state_dict(), 'ema': ema.state_dict(), 'step': step, 'args': args}
            save_atomic({**snap, 'opt': opt.state_dict()}, resume)
            if a.keep_every and step % a.keep_every == 0:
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
