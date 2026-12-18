import numpy as np
from . import phenobench as pb
LATENT_F = 8
DIST_CLIP = 16.0
AREA_LOG_MAX = 12.0
COND_CH = 5

def dilate(b: np.ndarray) -> np.ndarray:
    out = b.copy()
    out[:, 1:] |= b[:, :-1]
    out[:, :-1] |= b[:, 1:]
    t = out.copy()
    out[1:] |= t[:-1]
    out[:-1] |= t[1:]
    return out

def erode(b: np.ndarray) -> np.ndarray:
    return ~dilate(~b)

def chessboard_sdt(weed: np.ndarray, clip: float=DIST_CLIP) -> np.ndarray:
    k = int(clip)
    d = np.full(weed.shape, -clip, np.float32)
    d[weed] = clip
    reached = weed.copy()
    for i in range(1, k + 1):
        grown = dilate(reached)
        d[grown & ~reached] = -i
        reached = grown
        if reached.all():
            break
    inner = weed.copy()
    for i in range(1, k + 1):
        shrunk = erode(inner)
        d[inner & ~shrunk] = i
        inner = shrunk
        if not inner.any():
            break
    return d

def area_down(x: np.ndarray, f: int) -> np.ndarray:
    h, w = x.shape[-2:]
    return x.reshape(*x.shape[:-2], h // f, f, w // f, f).mean(axis=(-3, -1))

def build_cond(sem: np.ndarray, logarea: np.ndarray, f: int=LATENT_F) -> np.ndarray:
    onehot = np.stack([sem == c for c in range(pb.NUM_CLASSES)]).astype(np.float32)
    frac = area_down(onehot, f)
    weed_l = frac[2] > 0.1
    dist = chessboard_sdt(weed_l) / DIST_CLIP
    area = area_down(logarea.astype(np.float32) / 255.0, f)
    return np.concatenate([frac, dist[None], area[None]], 0).astype(np.float32)

def loss_weight_map(sem: np.ndarray, logarea: np.ndarray=None, f: int=LATENT_F, weed_w: float=8.0, dilate_px: int=2, size_ref: float=1000.0, size_max: float=4.0, tangle_w: float=2.0) -> np.ndarray:
    frac_w = area_down((sem == 2).astype(np.float32), f)
    weed = frac_w > 0.1
    wd = weed.copy()
    for _ in range(dilate_px):
        wd = dilate(wd)
    if logarea is None:
        return np.where(wd, weed_w, 1.0).astype(np.float32)
    wmap = np.ones(weed.shape, np.float32)
    wmap[wd] = weed_w
    la = area_down(logarea.astype(np.float32), f)
    area = np.expm1(la / 255.0 * AREA_LOG_MAX)
    size = np.clip(np.sqrt(size_ref / np.maximum(area, 1.0)), 1.0, size_max)
    wmap[weed] = weed_w * size[weed]
    crop_l = area_down((sem == 1).astype(np.float32), f) > 0.1
    cd, wdd = (crop_l.copy(), weed.copy())
    for _ in range(2):
        cd = dilate(cd)
        wdd = dilate(wdd)
    wmap[cd & wdd] *= tangle_w
    return wmap.astype(np.float32)

def size_tangle_map(sem, logarea, size_ref=1000.0, size_max=4.0, tangle_w=2.0, r=8):
    w = np.ones(sem.shape, np.float32)
    weed = sem == 2
    if weed.any():
        area = np.expm1(logarea.astype(np.float32) / 255.0 * AREA_LOG_MAX)
        w[weed] = np.clip(np.sqrt(size_ref / np.maximum(area, 1.0)), 1.0, size_max)[weed]
        wd, cd = (weed.copy(), sem == 1)
        for _ in range(r):
            wd = dilate(wd)
            cd = dilate(cd)
        w[wd & cd] *= tangle_w
    return w
