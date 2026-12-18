import os
import numpy as np
import torch
from PIL import Image
from ..data import phenobench as pb
DATES = tuple(pb.STAGE)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DIM = 2048

def by_date(names):
    return {d: [i for i, n in enumerate(names) if pb.date_of(n) == d] for d in DATES}

def inception(device='cuda'):
    import torchvision
    net = torchvision.models.inception_v3(weights='IMAGENET1K_V1', init_weights=False)
    net.fc = torch.nn.Identity()
    return net.to(device).eval()

class _Resized(torch.utils.data.Dataset):

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert('RGB').resize((299, 299), Image.BILINEAR)
        return torch.from_numpy((np.asarray(im, np.float32) / 255.0 - MEAN) / STD).permute(2, 0, 1)

@torch.no_grad()
def features(paths, net, device='cuda', batch_size=32, workers=8) -> np.ndarray:
    dl = torch.utils.data.DataLoader(_Resized(paths), batch_size=batch_size, num_workers=workers, pin_memory=True)
    return np.concatenate([net(x.to(device, non_blocking=True)).float().cpu().numpy() for x in dl])

def _k(a, b):
    return (a @ b.T / DIM + 1.0) ** 3

def mmd2_unbiased(x, y) -> float:
    m, n = (len(x), len(y))
    kxx, kyy, kxy = (_k(x, x), _k(y, y), _k(x, y))
    sxx = (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
    syy = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
    return float(sxx + syy - 2 * kxy.mean())

def kid(fx, fy, subsets=100, subset_size=100, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    s = min(subset_size, len(fx), len(fy))
    v = np.array([mmd2_unbiased(fx[rng.choice(len(fx), s, replace=False)], fy[rng.choice(len(fy), s, replace=False)]) for _ in range(subsets)])
    return {'kid': float(v.mean()), 'std': float(v.std()), 'n_x': len(fx), 'n_y': len(fy)}

def lpips_net(device='cuda'):
    import lpips
    return lpips.LPIPS(net='alex', verbose=False).to(device).eval()

def _as_lpips(path, device):
    x = np.asarray(Image.open(path).convert('RGB'), np.float32) / 127.5 - 1.0
    return torch.from_numpy(x).permute(2, 0, 1)[None].to(device)

@torch.no_grad()
def lpips_pairs(net, pairs, device='cuda') -> list:
    return [float(net(_as_lpips(a, device), _as_lpips(b, device))) for a, b in pairs]

def saturation(img_dir, mask_dir, names, min_px=50) -> dict:
    acc = {}
    for n in names:
        im = np.asarray(Image.open(os.path.join(img_dir, n)).convert('RGB'), np.float32) / 255.0
        sem = np.array(Image.open(os.path.join(mask_dir, n)))
        mx, mn = (im.max(2), im.min(2))
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-06), 0.0)
        for c, cn in enumerate(pb.CLASS_NAMES):
            m = sem == c
            if m.sum() >= min_px:
                acc.setdefault(pb.date_of(n), {}).setdefault(cn, []).append(float(sat[m].mean()))
    return {d: {c: float(np.mean(v)) for c, v in cs.items()} for d, cs in acc.items()}

def iou_by_date(critic, img_dir, mask_dir, names) -> dict:
    conf = {d: np.zeros((pb.NUM_CLASSES, pb.NUM_CLASSES), np.int64) for d in (*DATES, 'all')}
    for n in names:
        img = np.asarray(Image.open(os.path.join(img_dir, n)).convert('RGB'))
        sem = np.array(Image.open(os.path.join(mask_dir, n)))
        pred = critic.predict(img)
        c = np.bincount(sem.ravel().astype(np.int64) * pb.NUM_CLASSES + pred.ravel(), minlength=pb.NUM_CLASSES ** 2).reshape(pb.NUM_CLASSES, pb.NUM_CLASSES)
        conf[pb.date_of(n)] += c
        conf['all'] += c
    out = {}
    for d, c in conf.items():
        tp = np.diag(c).astype(np.float64)
        iou = tp / np.maximum(c.sum(0) + c.sum(1) - tp, 1)
        out[d] = {cn: float(iou[i]) for i, cn in enumerate(pb.CLASS_NAMES)}
    return out

def quadrant_stats(im, sem, min_px=50) -> dict:
    g = im.mean(2)
    lp = np.abs(-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    sem_in = sem[1:-1, 1:-1]
    out = {'colour': {}, 'lap': {'all': float(lp.mean())}}
    for c, cn in enumerate(pb.CLASS_NAMES):
        m = sem == c
        if m.sum() >= min_px:
            x = im[m]
            out['colour'][cn] = [x.mean(0).tolist(), x.std(0).tolist()]
            out['lap'][cn] = float(lp[sem_in == c].mean())
    return out

def aggregate(rows) -> dict:

    def avg(vs):
        return np.mean(vs, 0)
    cl = {cn: [r['colour'][cn] for r in rows if cn in r['colour']] for cn in pb.CLASS_NAMES}
    lp = {k: [r['lap'][k] for r in rows if k in r['lap']] for k in ('all', *pb.CLASS_NAMES)}
    return {'colour': {cn: {'mean': avg([v[0] for v in vs]).tolist(), 'std': avg([v[1] for v in vs]).tolist()} for cn, vs in cl.items() if vs}, 'lap': {k: float(avg(vs)) for k, vs in lp.items() if vs}}

def read_quadrant(img_dir, mask_dir, n):
    return (np.asarray(Image.open(os.path.join(img_dir, n)).convert('RGB'), np.float32) / 255.0, np.array(Image.open(os.path.join(mask_dir, n))))

def gate_stats(img_dir, mask_dir, names) -> dict:
    rows = {}
    for n in names:
        rows.setdefault(pb.date_of(n), []).append(quadrant_stats(*read_quadrant(img_dir, mask_dir, n)))
    return {d: aggregate(r) for d, r in rows.items()}
