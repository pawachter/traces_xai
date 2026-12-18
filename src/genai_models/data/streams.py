import collections
import numpy as np
import torch
from PIL import Image
from . import phenobench as pb
from .conditioning import build_cond, loss_weight_map, size_tangle_map
from .index import image_path, index_path, mask_path
from .quadrants import R

class Windows:

    def __init__(self, cache, cat, names, crop=512, p_weed=0.5, p_crop=0.3, jitter=128):
        if crop != R:
            raise SystemExit(f'crops are {R} x {R}, one quadrant (got {crop})')
        self.cache, self.p_weed, self.p_crop, self.jitter = (cache, p_weed, p_crop, jitter)
        self.names = sorted(names)
        try:
            self.comps = {n: np.load(index_path(cache, n))['comps'] for n in self.names}
        except FileNotFoundError as e:
            raise SystemExit(f'{e.filename} missing; run: python scripts/prepare_data.py')
        self.cell = {n: (cat[n]['subset'], cat[n]['row'], cat[n]['col']) for n in self.names}
        self.grid = collections.defaultdict(dict)
        for n, (s, r, c) in self.cell.items():
            self.grid[s][r, c] = n
        self.rects = {s: self._rects(g) for s, g in self.grid.items()}
        self.holding = {cls: [n for n in self.names if (self.comps[n][:, 0] == cls).any()] for cls in (1, 2)}

    @staticmethod
    def _rects(cells) -> np.ndarray:
        out = []
        for r, c in cells:
            right, down = ((r, c + 1) in cells, (r + 1, c) in cells)
            out.append((r * R, r * R, c * R, c * R))
            if right:
                out.append((r * R, r * R, c * R, (c + 1) * R))
            if down:
                out.append((r * R, (r + 1) * R, c * R, c * R))
            if right and down and ((r + 1, c + 1) in cells):
                out.append((r * R, (r + 1) * R, c * R, (c + 1) * R))
        return np.array(out, np.int64)

    def _nearest(self, subset, py, px, ty, tx):
        k = self.rects[subset]
        y0, y1 = (np.maximum(k[:, 0], py - R + 1), np.minimum(k[:, 1], py))
        x0, x1 = (np.maximum(k[:, 2], px - R + 1), np.minimum(k[:, 3], px))
        ok = (y0 <= y1) & (x0 <= x1)
        y, x = (np.clip(ty, y0[ok], y1[ok]), np.clip(tx, x0[ok], x1[ok]))
        i = int(np.argmin((y - ty) ** 2 + (x - tx) ** 2))
        return (int(y[i]), int(x[i]))

    def window(self, rng):
        u = rng.random()
        cls = 2 if u < self.p_weed else 1 if u < self.p_weed + self.p_crop else 0
        pool = self.holding.get(cls) or self.names
        name = pool[int(rng.integers(len(pool)))]
        subset, r, c = self.cell[name]
        if cls and pool is not self.names:
            comps = self.comps[name]
            comps = comps[comps[:, 0] == cls]
            y, x = (int(v) for v in comps[int(rng.integers(len(comps)))][1:3])
            dy, dx = (int(v) for v in rng.integers(-self.jitter, self.jitter + 1, size=2))
        else:
            y, x = (int(v) for v in rng.integers(0, R, size=2))
            dy = dx = 0
        py, px = (r * R + y, c * R + x)
        return (name, subset, (py, px), self._nearest(subset, py, px, py + dy - R // 2, px + dx - R // 2))

    def read(self, subset, top, left):
        r0, c0 = (top // R, left // R)
        img = np.zeros((2 * R, 2 * R, 3), np.uint8)
        sem = np.zeros((2 * R, 2 * R), np.uint8)
        logarea = np.zeros((2 * R, 2 * R), np.uint8)
        for rr in range(r0, (top + R - 1) // R + 1):
            for cc in range(c0, (left + R - 1) // R + 1):
                n = self.grid[subset][rr, cc]
                box = np.s_[(rr - r0) * R:(rr - r0 + 1) * R, (cc - c0) * R:(cc - c0 + 1) * R]
                img[box] = np.asarray(Image.open(image_path(self.cache, n)).convert('RGB'))
                sem[box] = np.asarray(Image.open(mask_path(self.cache, n)))
                logarea[box] = np.load(index_path(self.cache, n))['logarea']
        box = np.s_[top - r0 * R:top - r0 * R + R, left - c0 * R:left - c0 * R + R]
        return (img[box], sem[box], logarea[box])

    def draw(self, rng):
        name, subset, _, (top, left) = self.window(rng)
        arrs = list(self.read(subset, top, left))
        if rng.random() < 0.5:
            arrs = [a[:, ::-1] for a in arrs]
        if rng.random() < 0.5:
            arrs = [a[::-1] for a in arrs]
        k = int(rng.integers(0, 4))
        if k:
            arrs = [np.rot90(a, k) for a in arrs]
        return (name, *(np.ascontiguousarray(a) for a in arrs))

class GanCrops(torch.utils.data.IterableDataset):

    def __init__(self, cache, cat, names, crop=512, p_weed=0.5, p_crop=0.3, jitter=128, size_w=True, seed=0, limit=0, start_iter=0, diffusion_wmap=False, weed_w=8.0):
        if limit:
            names = sorted(names)[::max(1, len(names) // limit)][:limit]
        self.win = Windows(cache, cat, names, crop, p_weed, p_crop, jitter)
        self.names, self.size_w, self.seed = (self.win.names, size_w, seed)
        self.start_iter = start_iter
        self.diffusion_wmap, self.weed_w = (diffusion_wmap, weed_w)

    def sample(self, rng):
        name, img, sem, logarea = self.win.draw(rng)
        y = torch.from_numpy(sem.astype(np.int64))
        onehot = torch.nn.functional.one_hot(y, pb.NUM_CLASSES).permute(2, 0, 1).float()
        planes = torch.zeros(3, *sem.shape)
        planes[pb.STAGES.index(pb.stage_of(name))] = 1.0
        onehot = torch.cat([onehot, planes], 0)
        wmap = size_tangle_map(sem, logarea) if self.size_w else np.ones(sem.shape, np.float32)
        out = {'image': torch.from_numpy(img).permute(2, 0, 1).float().div(127.5).sub(1.0), 'label': y, 'onehot': onehot, 'wmap': torch.from_numpy(wmap), 'name': name}
        if self.diffusion_wmap:
            out['dmap'] = torch.from_numpy(loss_weight_map(sem, logarea, weed_w=self.weed_w))
        return out

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        key = [self.seed, info.id if info else 0] + ([self.start_iter] if self.start_iter else [])
        rng = np.random.default_rng(key)
        while True:
            yield self.sample(rng)

class DiffusionCrops(torch.utils.data.IterableDataset):

    def __init__(self, cache, cat, names, crop=512, seed=0, rank=0, start_step=0, p_weed=0.5, p_crop=0.3, jitter=128, weed_w=8.0, size_w=True, sem_out=False):
        self.win = Windows(cache, cat, names, crop, p_weed, p_crop, jitter)
        self.names, self.seed, self.rank, self.start_step = (self.win.names, seed, rank, start_step)
        self.weed_w, self.size_w, self.sem_out = (weed_w, size_w, sem_out)

    def sample(self, rng):
        name, img, sem, logarea = self.win.draw(rng)
        out = {'cond': torch.from_numpy(build_cond(sem, logarea)), 'wmap': torch.from_numpy(loss_weight_map(sem, logarea if self.size_w else None, weed_w=self.weed_w)), 'weed': float((sem == 2).mean()), 'name': name, 'caption': pb.caption_for(name)}
        if self.sem_out:
            out['sem'] = torch.from_numpy(sem)
        out['image'] = torch.from_numpy(img).permute(2, 0, 1).float().div(127.5).sub(1.0)
        return out

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, self.rank, info.id if info else 0, self.start_step])
        while True:
            yield self.sample(rng)
