import os
import numpy as np
from PIL import Image
from ..data.index import index_path, mask_path
from ..data.quadrants import quad_seed
from .diffusion import to_uint8

def build_renderer(arm: str, cfg: dict, ckpt: str, weights: str='', device: str='cuda', cfg_mask=None, cfg_text=None):
    s, m = (cfg['sample'], cfg['model'])
    if cfg['family'] == 'gan':
        from .gan import GanSampler
        if weights not in ('raw', 'ema'):
            raise ValueError(f"{arm}: GAN weights must be 'raw' or 'ema', not {weights!r}")
        smp = GanSampler(ckpt, device, weights, m.get('vae_revision'), s['rederive_sn'])
        return (lambda name, sem, la, seed: to_uint8(smp.render(name, sem, seed)), smp.settings)
    cfg_mask = s['cfg_mask'] if cfg_mask is None else float(cfg_mask)
    if arm == 'dif_pix':
        from .pixel import PixSampler
        smp = PixSampler(ckpt, device, s['render_amp'], True, s['render_steps'], s['rho'], s['sigma_max'], s['sigma_min'])
        return (lambda name, sem, la, seed: to_uint8(smp.render(name, sem, seed, cfg_mask)), {**smp.settings, 'cfg_mask': cfg_mask})
    cfg_text = s['cfg_text'] if cfg_text is None else float(cfg_text)
    settings = {'weights': 'ema', 'steps': s['render_steps'], 'cfg_text': cfg_text, 'cfg_mask': cfg_mask, 'amp': s['render_amp']}
    knobs = (s['render_steps'], cfg_text, cfg_mask)
    if arm == 'dif_unet':
        from .diffusion import UnetSampler
        smp = UnetSampler(ckpt, m['repo'], m['revision'], device, s['render_amp'])
        return (lambda name, sem, la, seed: smp.render(name, sem, la, seed, *knobs), settings)
    from .diffusion import DitSampler
    smp = DitSampler(ckpt, m['revision'], device, s['render_amp'])
    return (lambda name, sem, la, seed: smp.render(name, sem, seed, *knobs), settings)

def render_quadrants(render, cache: str, names, out: str, seed: int, write_masks: bool=True, log_every: int=50):
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    if write_masks:
        os.makedirs(os.path.join(out, 'semantics'), exist_ok=True)
    todo = [n for n in names if not os.path.exists(os.path.join(out, 'images', n))]
    for i, n in enumerate(todo):
        sem = np.array(Image.open(mask_path(cache, n)))
        la = np.load(index_path(cache, n))['logarea']
        img = render(n, sem, la, quad_seed(n, seed))
        if write_masks:
            Image.fromarray(sem).save(os.path.join(out, 'semantics', n + '.tmp'), format='PNG')
            os.replace(os.path.join(out, 'semantics', n + '.tmp'), os.path.join(out, 'semantics', n))
        Image.fromarray(img).save(os.path.join(out, 'images', n + '.tmp'), format='PNG')
        os.replace(os.path.join(out, 'images', n + '.tmp'), os.path.join(out, 'images', n))
        if (i + 1) % log_every == 0 or i + 1 == len(todo):
            print(f'  {i + 1}/{len(todo)} quadrants -> {out}', flush=True)
