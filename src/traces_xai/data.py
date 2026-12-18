import functools
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from traces_xai import common as C
CACHE = Path(os.environ.get('TRACES_DATA', C.REPO / 'data')) / 'cache' / 'quadrants'
SPLITS = C.REPO / 'data' / 'splits'
FINAL = Path(os.environ.get('TRACES_OUTPUT_BASE', C.REPO / 'outputs')) / 'renders' / 'seed_0'
FINAL_S2 = Path(os.environ.get('TRACES_OUTPUT_BASE', C.REPO / 'outputs')) / 'renders' / 'seed_2'
GENAI_SPLITS = ('train_1', 'train_2', 'val_1', 'val_2')
ROLES = {'train': ('train_1', 'train_2'), 'val': ('val_2',), 'test': ('val_1',)}

def final_dir(arm):
    return FINAL_S2 / C.base_arm(arm) if C.is_s2(arm) else FINAL / arm

@functools.cache
def catalogue():
    return json.loads((SPLITS / 'quadrants.json').read_text())['quadrants']

@functools.cache
def splits():
    s = json.loads((SPLITS / 'splits.json').read_text())
    return {k: list(s[k]) for k in GENAI_SPLITS}

@functools.cache
def split_of():
    return {n: k for k, v in splits().items() for n in v}

def names(role):
    return sorted((n for k in ROLES[role] for n in splits()[k]))

def field(name):
    return name.split('_')[2]

def provenance(arm=None):
    out = {'catalogue_sha256': C.sha256(SPLITS / 'quadrants.json')}
    if arm and arm != 'real':
        out['arm'] = arm
        paths = {s: final_dir(arm) / s / 'manifest.json' for s in GENAI_SPLITS}
        man = {s: json.loads(p.read_text()) for s, p in paths.items()}
        ckpt = {m['checkpoint_sha256'] for m in man.values()}
        if len(ckpt) != 1:
            raise SystemExit(f'{arm}: the four splits were rendered by {len(ckpt)} checkpoints')
        out['checkpoint_sha256'] = ckpt.pop()
        out['sampler'] = {s: man[s]['sampler'] for s in GENAI_SPLITS}
        out['manifest_sha256'] = {s: C.sha256(p) for s, p in paths.items()}
    return out

def real_path(name):
    return CACHE / 'images' / name

def mask_path(name):
    return CACHE / 'semantics' / name

def render_path(arm, name):
    return final_dir(arm) / split_of()[name] / 'images' / name

def _load(p, kind):
    a = np.asarray(Image.open(p).convert('RGB') if kind == 'rgb' else Image.open(p), dtype=np.uint8)
    return a

def preload(paths, kind, threads=16):
    arr = np.empty((len(paths),) + ((C.HW, C.HW, 3) if kind == 'rgb' else (C.HW, C.HW)), np.uint8)

    def put(i):
        arr[i] = _load(paths[i], kind)
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(put, range(len(paths))))
    return arr

def load_real(names):
    return preload([real_path(n) for n in names], 'rgb')

def load_mask(names):
    return preload([mask_path(n) for n in names], 'mask')

def load_render(arm, names):
    return preload([render_path(arm, n) for n in names], 'rgb')

def require_cache():
    if not CACHE.is_dir():
        raise FileNotFoundError(f'{CACHE}: run prepare first')

def require_renders(arm):
    if not final_dir(arm).is_dir():
        raise FileNotFoundError(f'{final_dir(arm)}: run generate first')
