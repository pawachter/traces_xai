import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
ROOT = Path(os.environ.get('TRACES_OUTPUT', 'outputs/evaluation/s0')).resolve()
from genai_models.config import REPO as PACKAGE_ROOT
REPO = Path(os.environ.get('TRACES_REPO', PACKAGE_ROOT))
HW = 512
ARMS = {'dif_unet': ('diffusion', 'sd15_vae'), 'dif_dit': ('diffusion', 'flux2_vae'), 'dif_pix': ('diffusion', 'pixels'), 'gan_spadeg': ('gan', 'pixels'), 'gan_unet': ('gan', 'pixels'), 'gan_gat': ('gan', 'flux2_vae')}
DATASETS = ('real',) + tuple(ARMS)
S2 = '_s2'
ARMS_S2 = {a + S2: v for a, v in ARMS.items()}

def is_s2(arm):
    return arm.endswith(S2)

def base_arm(arm):
    return arm[:-len(S2)] if is_s2(arm) else arm

CLASSES = ('soil', 'crop', 'weed')
CLASS_WEIGHTS = (1.0, 2.7932, 12.9339)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_out_root = ROOT

def out_root():
    return _out_root

def tagged(name, tag):
    return name + (f'_{tag}' if tag else '')

def seg_dir(ds, seed, tag=''):
    return _out_root / ds / 'segmenters' / tagged(f's{seed}', tag)

def det_id(scheme, seed, region='whole'):
    return f'{scheme}_{region}_s{seed}'

def disc_dir(arm, scheme, region, seed, tag=''):
    return _out_root / arm / 'discriminators' / tagged(det_id(scheme, seed, region), tag)

def subset(entries, limit, seed=0):
    if not limit:
        return entries
    idx = np.random.default_rng(seed).permutation(len(entries))[:limit]
    return [entries[i] for i in sorted(idx)]

def confusion(pred, target):
    import torch
    return torch.bincount(target.reshape(-1).long() * 3 + pred.reshape(-1).long(), minlength=9).reshape(3, 3)

def ious(conf):
    conf = np.asarray(conf, dtype=np.float64)
    tp = np.diag(conf)
    denom = conf.sum(0) + conf.sum(1) - tp
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), 0.0) * 100
    return (iou, float(iou.mean()))

def run_dir(d, skip_done):
    d = Path(d)
    if (d / 'DONE.json').exists() and skip_done:
        return None
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f'{d} contains an unfinished run; use a new output root')
    d.mkdir(parents=True, exist_ok=True)
    return d

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def write_done(d, args, t0, **extra):
    import torch
    json.dump({'argv': sys.argv, 'args': vars(args), 'minutes': (time.time() - t0) / 60, 'script_sha256': sha256(__file__), 'common_sha256': sha256(__file__), 'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None, **extra}, open(Path(d) / 'DONE.json', 'w'), indent=1, default=str)

def schedule(total, warm):
    import math

    def f(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
    return f

def loader(ds, batch, workers, gen, worker_init):
    import torch
    w = workers > 0
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True, num_workers=workers, generator=gen, worker_init_fn=worker_init, pin_memory=w, persistent_workers=w, prefetch_factor=4 if w else None)

def worker_rng(_wid):
    import torch
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed)
