import argparse
import functools
import gc
import json
import math
import os
import shutil
import time
import numpy as np
import torch
import torch.distributed as dist
from .. import config
from ..data.quadrants import load_catalogue, load_split
from ..data.streams import DiffusionCrops
from ..models import dif_dit as mdl
from ..models import flux
from .common import lr_lambda, reseed, save_atomic

def wrap_fsdp(model, local: int, mixed: bool):
    from diffusers.models.transformers.transformer_flux2 import Flux2SingleTransformerBlock, Flux2TransformerBlock
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={Flux2TransformerBlock, Flux2SingleTransformerBlock})
    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32) if mixed else None
    return FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD, auto_wrap_policy=policy, mixed_precision=mp, use_orig_params=True, device_id=local, sync_module_states=True, limit_all_gathers=True)

def save_resume(path: str, model, opt, ema_model, step: int, is_main: bool):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_state_dict
    msd, osd = get_state_dict(model, opt)
    state = {'model': msd, 'opt': osd, 'ema': get_model_state_dict(ema_model), 'step': step}
    tmp = path + '.tmp'
    if is_main and os.path.exists(tmp):
        shutil.rmtree(tmp)
    dist.barrier()
    dcp.save(state, checkpoint_id=tmp)
    dist.barrier()
    if is_main:
        if os.path.exists(path):
            shutil.rmtree(path)
        os.rename(tmp, path)
    dist.barrier()

def load_resume(path: str, model, opt, ema_model) -> int:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_state_dict, set_model_state_dict, set_state_dict
    msd, osd = get_state_dict(model, opt)
    state = {'model': msd, 'opt': osd, 'ema': get_model_state_dict(ema_model), 'step': 0}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(model, opt, model_state_dict=state['model'], optim_state_dict=state['opt'])
    set_model_state_dict(ema_model, state['ema'])
    return int(state['step'])

def save_snapshot(path: str, ema_model, step: int, a, text_cache, is_main: bool):
    from torch.distributed.fsdp import FullStateDictConfig, StateDictType
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(ema_model, StateDictType.FULL_STATE_DICT, cfg):
        sd = ema_model.state_dict()
    if not is_main:
        return
    dt = {'bf16': torch.bfloat16, 'fp32': torch.float32}[a.snapshot_dtype]
    save_atomic({'ema': {k: v.to(dt) for k, v in sd.items()}, 'step': step, 'cfg': {'repo': a.repo, 'resolution': a.resolution}, 'text': text_cache, 'args': vars(a)}, path)
    gc.collect()
    print(f'[keep] step {step} -> {path}', flush=True)

def shifted_sigma(u: torch.Tensor, mu: float) -> torch.Tensor:
    s = torch.sigmoid(u)
    e = math.exp(mu)
    return e / (e + (1.0 / s - 1.0))

def train(a):
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    if world < 2:
        raise SystemExit('dif_dit is an FSDP job: launch it with torchrun --nproc_per_node>=2')
    if a.batch_size * world * a.accum != a.global_batch:
        raise SystemExit(f'batch_size {a.batch_size} x {world} GPUs x accum {a.accum} != global_batch {a.global_batch}: adjust batch_size or accum (the recipe is the global batch)')
    dist.init_process_group(os.environ.get('DDP_BACKEND', 'nccl'))
    torch.cuda.set_device(local)
    dev = f'cuda:{local}'
    is_main = rank == 0
    if is_main:
        os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    n_side = a.resolution // flux.TOKEN_F
    n_tok = n_side * n_side
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    mu = compute_empirical_mu(image_seq_len=n_tok, num_steps=a.sample_steps)
    text = torch.load(a.text_cache, map_location='cpu', weights_only=False)
    assert text['repo'] == a.repo, f"{a.text_cache} was built for {text['repo']}"
    emb_all = text['embeds'].to(dev, torch.bfloat16)
    cap_row = flux.text_lookup(text)
    txt_ids = text['text_ids'].to(dev)
    img_ids = flux.latent_ids(n_side, n_side).to(dev)
    vae = flux.load_vae(a.repo, a.revision, torch.float32, dev)
    model = mdl.build(a.repo, a.revision, torch.float32, 'cpu')
    ema_model = mdl.build(a.repo, a.revision, torch.float32, 'cpu').requires_grad_(False)
    ema_model.load_state_dict(model.state_dict())
    if a.grad_ckpt:
        model.enable_gradient_checkpointing()
    model = wrap_fsdp(model, local, mixed=True)
    ema_model = wrap_fsdp(ema_model, local, mixed=False)
    model.train()
    ema_model.eval()
    is_new = lambda n: n.endswith('x_embedder.cond.weight')
    named = list(model.named_parameters())
    groups = [{'params': [q for n, q in named if not is_new(n)], 'lr': a.lr}, {'params': [q for n, q in named if is_new(n)], 'lr': a.lr_new}]
    assert groups[1]['params'], 'the new x_embedder columns are not in model.named_parameters()'
    opt = torch.optim.AdamW(groups, weight_decay=a.wd, fused=True)
    ema_live = list(model.parameters())
    ema_shadow = list(ema_model.parameters())
    assert len(ema_live) == len(ema_shadow) and all((x.shape == y.shape for x, y in zip(ema_live, ema_shadow))), 'the EMA copy is not sharded like the trained model'
    step = 0
    ckpt_dir = os.path.join(a.out, 'ckpt')
    if os.path.exists(ckpt_dir):
        step = load_resume(ckpt_dir, model, opt, ema_model)
        if is_main:
            print(f'[resume] {ckpt_dir} @ step {step}', flush=True)
    reseed(a.seed, rank, step)
    pool = load_split(a.splits, a.train_split)
    ds = DiffusionCrops(a.cache, load_catalogue(a.quadrants), pool, crop=a.resolution, seed=a.seed, rank=rank, start_step=step, p_weed=a.p_weed, p_crop=a.p_crop, jitter=a.jitter, weed_w=a.weed_w, size_w=bool(a.size_w), sem_out=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    if is_main:
        json.dump({**vars(a), 'world': world, 'tokens': n_tok, 'mu': mu, 'quadrants': len(pool)}, open(os.path.join(a.out, 'args.json'), 'w'), indent=2)
        with open(os.path.join(a.out, 'launches.jsonl'), 'a') as f:
            f.write(json.dumps({'start_step': step, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'args': vars(a)}) + '\n')
        tot = sum((p.numel() for p in model.parameters())) * world / 1000000000.0
        print(f'[dif_dit] {tot:.2f}B parameters sharded over {world} GPUs, {len(pool)} {a.train_split} quadrants @ {a.resolution} ({n_tok} tokens), global batch {a.global_batch}, mu {mu:.4f}, {a.steps * a.global_batch / 1000000.0:.2f}M samples', flush=True)
    acc = {'loss': 0.0, 'n': 0}
    t0, step0 = (time.time(), step)
    micro = 0
    it = iter(dl)
    while step < a.steps:
        batch = next(it)
        b = batch['sem'].shape[0]
        with torch.no_grad():
            img = batch['image'].to(dev, non_blocking=True)
            x0 = flux.encode_tokens(vae, img.float(), sample=True)
            cond = flux.cond_tokens(vae, batch['sem'], device=dev)
            w = flux.token_weights(batch['wmap'].to(dev, non_blocking=True))
            caps = list(batch['caption'])
            if a.caption_dropout > 0:
                caps = ['' if float(torch.rand(())) < a.caption_dropout else c for c in caps]
            emb = emb_all[torch.tensor([cap_row[c] for c in caps], device=dev)]
            keep = (torch.rand(b, 1, 1, device=dev) >= a.mask_dropout).float()
            sigma = shifted_sigma(torch.randn(b, device=dev), mu)
            noise = torch.randn_like(x0)
            s = sigma[:, None, None]
            noisy = (1.0 - s) * x0 + s * noise
            target = noise - x0
        pred = model(noisy.to(torch.bfloat16), cond.to(torch.bfloat16), sigma.to(torch.bfloat16), emb, img_ids, txt_ids, keep)
        err = (pred.float() - target).pow(2).mean(-1)
        loss = ((w * err).sum(1) / w.sum(1)).mean()
        (loss / a.accum).backward()
        acc['loss'] += float(loss.detach())
        acc['n'] += 1
        micro += 1
        if micro < a.accum:
            continue
        micro = 0
        for g, base in zip(opt.param_groups, (a.lr, a.lr_new)):
            g['lr'] = base * lr_lambda(step, a.warmup)
        model.clip_grad_norm_(a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            torch._foreach_lerp_(ema_shadow, ema_live, 1 - d)
        if is_main and step % a.log_every == 0:
            line = f"step {step}/{a.steps}  loss {acc['loss'] / acc['n']:.4f}  lr {opt.param_groups[0]['lr']:.2e}  weed {100 * float(batch['weed'].mean()):.2f}%  {(time.time() - t0) / 60:.1f} min  {(time.time() - t0) / max(1, step - step0):.2f} s/step  {step * a.global_batch / 1000.0:.0f}k samples  peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB"
            print(line, flush=True)
            with open(os.path.join(a.out, 'log.jsonl'), 'a') as stream:
                stream.write(json.dumps({'step': step, 'loss': acc['loss'] / acc['n'], 'lr': opt.param_groups[0]['lr']}) + '\n')
            acc = {'loss': 0.0, 'n': 0}
        if step % a.ckpt_every == 0 or step == a.steps:
            save_resume(ckpt_dir, model, opt, ema_model, step, is_main)
            if is_main:
                print(f'[ckpt] step {step} -> {ckpt_dir}', flush=True)
        if a.keep_every and (step % a.keep_every == 0 or step == a.steps):
            save_snapshot(os.path.join(a.out, f'step{step:06d}.pt'), ema_model, step, a, text, is_main)
    if is_main:
        print('done', flush=True)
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
