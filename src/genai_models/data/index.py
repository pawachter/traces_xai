import collections
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from PIL import Image
from . import phenobench as pb
from .conditioning import AREA_LOG_MAX
from .quadrants import POS, R

def quad_dir(cache: str) -> str:
    return os.path.join(cache, 'quadrants')

def image_path(cache: str, name: str) -> str:
    return os.path.join(quad_dir(cache), 'images', name)

def mask_path(cache: str, name: str) -> str:
    return os.path.join(quad_dir(cache), 'semantics', name)

def index_path(cache: str, name: str) -> str:
    return os.path.join(quad_dir(cache), 'index', name.replace('.png', '.npz'))

def components(mask: np.ndarray, device: str='cuda', max_iter: int=1 << 16) -> np.ndarray:
    m = torch.from_numpy(np.ascontiguousarray(mask)).to(device).double()[None, None]
    lab = torch.arange(1, m.numel() + 1, device=device, dtype=torch.float64).view_as(m) * m
    for i in range(max_iter):
        new = torch.nn.functional.max_pool2d(lab, 3, 1, 1) * m
        if i % 16 == 15 and torch.equal(new, lab):
            return lab[0, 0].cpu().numpy().astype(np.int64)
        lab = new
    raise RuntimeError(f'connected components did not converge in {max_iter} steps')

def index_image(sem: np.ndarray, device: str='cuda'):
    logarea = np.zeros(sem.shape, np.uint8)
    rows = []
    for cls in (1, 2):
        lab = components(sem == cls, device)
        ys, xs = np.nonzero(lab)
        if len(ys) == 0:
            continue
        _, ids = np.unique(lab[ys, xs], return_inverse=True)
        area = np.bincount(ids)
        cy, cx = (np.bincount(ids, ys) / area, np.bincount(ids, xs) / area)
        first = np.lexsort(((ys - cy[ids]) ** 2 + (xs - cx[ids]) ** 2, ids))
        first = first[np.r_[0, np.flatnonzero(np.diff(ids[first])) + 1]]
        rows.append(np.stack([np.full(len(area), cls), ys[first], xs[first], area], 1))
        q = np.clip(np.log1p(area) / AREA_LOG_MAX * 255.0, 0, 255).astype(np.uint8)
        logarea[ys, xs] = np.maximum(logarea[ys, xs], q[ids])
    comps = np.concatenate(rows) if rows else np.zeros((0, 4), np.int64)
    return (logarea, comps.astype(np.int64))

def _write_tile(job):
    img_path, sem_path, quads, cache = job
    img, sem = pb.load_pair(img_path, sem_path)
    img = np.asarray(img)
    for q, name in quads:
        r, c = POS[q]
        box = np.s_[r * R:(r + 1) * R, c * R:(c + 1) * R]
        Image.fromarray(np.ascontiguousarray(img[box])).save(image_path(cache, name))
        Image.fromarray(np.ascontiguousarray(sem[box])).save(mask_path(cache, name))

def write_quadrants(root: str, cache: str, cat: dict, workers: int=8):
    for sub in ('images', 'semantics'):
        os.makedirs(os.path.join(quad_dir(cache), sub), exist_ok=True)
    by_tile = collections.defaultdict(list)
    for name, e in cat.items():
        if not (os.path.exists(image_path(cache, name)) and os.path.exists(mask_path(cache, name))):
            tile, q = e['copies'][0]
            by_tile[e['source'], tile].append((q, name))
    jobs = [(os.path.join(root, src, 'images', t), os.path.join(root, src, 'semantics', t), quads, cache) for (src, t), quads in sorted(by_tile.items())]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_write_tile, jobs, chunksize=4))
    print(f'[quadrants] {sum((len(j[2]) for j in jobs))} written, {len(cat)} in {quad_dir(cache)}', flush=True)

def build_index(cache: str, cat: dict, splits: dict, device: str='cuda'):
    os.makedirs(os.path.join(quad_dir(cache), 'index'), exist_ok=True)
    grids = collections.defaultdict(list)
    for split, names in splits.items():
        for n in names:
            grids[cat[n]['subset'], split].append(n)
    for i, ((subset, split), names) in enumerate(sorted(grids.items())):
        if all((os.path.exists(index_path(cache, n)) for n in names)):
            continue
        rows, cols = ([cat[n]['row'] for n in names], [cat[n]['col'] for n in names])
        sem = np.zeros(((max(rows) + 1) * R, (max(cols) + 1) * R), np.uint8)
        for n, r, c in zip(names, rows, cols):
            sem[r * R:(r + 1) * R, c * R:(c + 1) * R] = np.array(Image.open(mask_path(cache, n)))
        logarea, comps = index_image(sem, device)
        cell_r, cell_c = (comps[:, 1] // R, comps[:, 2] // R)
        for n, r, c in zip(names, rows, cols):
            mine = comps[(cell_r == r) & (cell_c == c)]
            mine[:, 1:3] -= (r * R, c * R)
            box = np.s_[r * R:(r + 1) * R, c * R:(c + 1) * R]
            np.savez_compressed(index_path(cache, n), comps=mine, logarea=np.ascontiguousarray(logarea[box]))
        print(f'[index] {i + 1}/{len(grids)} {subset} {split}: {len(names)} quadrants, {len(comps)} components', flush=True)
