import csv
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from traces_xai import common as C
from traces_xai import data as D
LR, WD, BATCH, EVAL_BATCH, CLIP = (0.0001, 0.0001, 8, 16, 5.0)
WARMUP_EPOCHS = 2
SCALE = (1.0, 1.5)

class ASPP(nn.Module):

    def __init__(self, cin, cout=256, rates=(6, 12, 18)):
        super().__init__()

        def block(k, d):
            return nn.Sequential(nn.Conv2d(cin, cout, k, padding=0 if k == 1 else d, dilation=d, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.branches = nn.ModuleList([block(1, 1)] + [block(3, r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.project = nn.Sequential(nn.Conv2d(cout * (len(rates) + 2), cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.Dropout(0.5))

    def forward(self, x):
        ys = [b(x) for b in self.branches]
        ys.append(F.interpolate(self.pool(x), size=x.shape[-2:], mode='bilinear', align_corners=False))
        return self.project(torch.cat(ys, 1))

class DeepLabV3Plus(nn.Module):

    def __init__(self, num_classes=3, weights='IMAGENET1K_V2'):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet50(weights=weights, replace_stride_with_dilation=[False, False, True])
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = (r.layer1, r.layer2, r.layer3, r.layer4)
        self.aspp = ASPP(2048, 256)
        self.low = nn.Sequential(nn.Conv2d(256, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.classifier = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        hw = x.shape[-2:]
        c1 = self.layer1(self.stem(x))
        y = self.layer4(self.layer3(self.layer2(c1)))
        y = F.interpolate(self.aspp(y), size=c1.shape[-2:], mode='bilinear', align_corners=False)
        y = self.classifier(self.decoder(torch.cat([y, self.low(c1)], 1)))
        return F.interpolate(y, size=hw, mode='bilinear', align_corners=False)

class TrainSet(torch.utils.data.Dataset):

    def __init__(self, imgs, masks, seed):
        self.imgs, self.masks = (imgs, masks)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img, sem, rng = (self.imgs[i], self.masks[i], self.rng)
        s = float(rng.uniform(*SCALE))
        if abs(s - 1.0) > 0.001:
            h = int(round(C.HW * s))
            img = np.asarray(Image.fromarray(img).resize((h, h), Image.BILINEAR))
            sem = np.asarray(Image.fromarray(sem).resize((h, h), Image.NEAREST))
        y = int(rng.integers(0, img.shape[0] - C.HW + 1))
        x = int(rng.integers(0, img.shape[1] - C.HW + 1))
        img, sem = (img[y:y + C.HW, x:x + C.HW], sem[y:y + C.HW, x:x + C.HW])
        if rng.random() < 0.5:
            img, sem = (img[:, ::-1], sem[:, ::-1])
        if rng.random() < 0.5:
            img, sem = (img[::-1], sem[::-1])
        k = int(rng.integers(0, 4))
        if k:
            img, sem = (np.rot90(img, k), np.rot90(sem, k))
        return (torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(sem)))

class Net:

    def __init__(self, dev):
        self.dev = dev
        self.model = DeepLabV3Plus(3).to(dev).to(memory_format=torch.channels_last)
        self.mean = torch.tensor(C.IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(C.IMAGENET_STD, device=dev).view(1, 3, 1, 1)

    def input(self, x):
        x = x.to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float()
        x = (x / 255.0 - self.mean) / self.std
        return x.contiguous(memory_format=torch.channels_last)

    def __call__(self, x):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model(self.input(x)).float()

def evaluate(net, imgs, masks, w):
    net.model.eval()
    conf = torch.zeros(3, 3, dtype=torch.long, device=net.dev)
    num = torch.zeros((), dtype=torch.float64, device=net.dev)
    den = torch.zeros((), dtype=torch.float64, device=net.dev)
    with torch.no_grad():
        for i in range(0, len(imgs), EVAL_BATCH):
            out = net(torch.from_numpy(imgs[i:i + EVAL_BATCH]))
            y = torch.from_numpy(masks[i:i + EVAL_BATCH]).to(net.dev).long()
            num += F.cross_entropy(out, y, weight=w, reduction='sum').double()
            den += w[y].sum().double()
            conf += C.confusion(out.argmax(1), y)
    iou, miou = C.ious(conf.cpu().numpy())
    net.model.train()
    return {'loss': (num / den).item(), 'miou': miou, **dict(zip(C.CLASSES, iou.tolist()))}

class Trainer:

    def __init__(self, a, X, Y, dev):
        self.dev = dev
        self.net = Net(dev)
        self.w = torch.tensor(C.CLASS_WEIGHTS, device=dev)
        self.opt = torch.optim.AdamW(self.net.model.parameters(), lr=a.lr, weight_decay=WD, fused=True)
        self.spe = len(X) // BATCH
        if self.spe == 0:
            raise SystemExit(f'{len(X)} training images make no batch of {BATCH}')
        total = a.epochs * self.spe
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, C.schedule(total, WARMUP_EPOCHS * self.spe))
        gen = torch.Generator().manual_seed(a.seed)
        self.dl = C.loader(TrainSet(X, Y, a.seed), BATCH, a.workers, gen, C.worker_rng)

    def step(self, x, y):
        out = self.net(x)
        loss = F.cross_entropy(out, y.to(self.dev, non_blocking=True).long(), weight=self.w)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.model.parameters(), CLIP)
        self.opt.step()
        self.sched.step()
        return loss.detach()

    def epoch(self):
        t0, wait, losses = (time.time(), 0.0, [])
        it = iter(self.dl)
        while True:
            tw = time.time()
            try:
                x, y = next(it)
            except StopIteration:
                break
            wait += time.time() - tw
            losses.append(self.step(x, y))
        loss = float(torch.stack(losses).mean())
        torch.cuda.synchronize()
        return (loss, time.time() - t0, wait)

def train(a):
    dev = 'cuda'
    tr, va, te = (C.subset(D.names(r), a.limit) for r in ('train', 'val', 'test'))
    arm = a.train != 'real'
    D.require_cache()
    if arm:
        D.require_renders(a.train)
    out = C.run_dir(C.seg_dir(a.train, a.seed, a.tag), a.skip_done)
    if out is None:
        return
    t0 = time.time()
    images = (lambda n: D.load_render(a.train, n)) if arm else D.load_real
    X, Y = (images(tr), D.load_mask(tr))
    Yv = D.load_mask(va)
    ev_sets = {'train': (X, Y), 'val_real': (D.load_real(va), Yv)}
    test = (D.load_real(te), D.load_mask(te))
    print(f'[eval1] {a.train} seed {a.seed}: {len(X)} train, {len(va)} val, {len(te)} test, {a.epochs} epochs, workers {a.workers} -> {out}', flush=True)
    T = Trainer(a, X, Y, dev)
    keys = [('best_val_real', 'val_real')]
    best = {k: (-1.0, 0) for k, _ in keys}
    keys_loss = []
    best_loss = {k: (float('inf'), 0) for k, _ in keys_loss}
    cols = ['epoch', 'lr', 'train_loss_run'] + [f'{s}_{m}' for s in ('train', 'val_real') for m in ('loss', 'miou') + C.CLASSES] + ['t_train_s', 't_wait_s', 't_eval_s', 't_ckpt_s', 'img_per_s', 'peak_mem_gb']
    with open(out / 'log.csv', 'w', newline='') as f:
        log = csv.DictWriter(f, cols, restval='')
        log.writeheader()
        for ep in range(1, a.epochs + 1):
            torch.cuda.reset_peak_memory_stats()
            loss_run, t_train, t_wait = T.epoch()
            te0 = time.time()
            ev = {k: evaluate(T.net, *v, T.w) for k, v in ev_sets.items()}
            t_eval = time.time() - te0
            tc0 = time.time()
            for k, split in keys:
                if ev[split]['miou'] > best[k][0]:
                    best[k] = (ev[split]['miou'], ep)
                    torch.save(T.net.model.state_dict(), out / f'{k}.pt')
            for k, split in keys_loss:
                if ev[split]['loss'] < best_loss[k][0]:
                    best_loss[k] = (ev[split]['loss'], ep)
                    torch.save(T.net.model.state_dict(), out / f'{k}.pt')
            t_ckpt = time.time() - tc0
            row = {'epoch': ep, 'lr': T.sched.get_last_lr()[0], 'train_loss_run': loss_run, 't_train_s': t_train, 't_wait_s': t_wait, 't_eval_s': t_eval, 't_ckpt_s': t_ckpt, 'img_per_s': T.spe * BATCH / t_train, 'peak_mem_gb': torch.cuda.max_memory_allocated() / 2 ** 30}
            row.update({f'{s}_{m}': v for s, r in ev.items() for m, v in r.items()})
            log.writerow(row)
            f.flush()
            print(f"ep {ep:3d}  loss {loss_run:.4f}  train {ev['train']['miou']:.2f}  val_real {ev['val_real']['miou']:.2f}"  + f'  {t_train:.0f}+{t_eval:.0f}+{t_ckpt:.1f} s  wait {t_wait:.1f} s', flush=True)
    torch.save(T.net.model.state_dict(), out / 'last.pt')
    res = {}
    for k, ep in [(k, best[k][1]) for k, _ in keys]:
        T.net.model.load_state_dict(torch.load(out / f'{k}.pt', map_location=dev))
        res[k] = {'epoch': ep, **evaluate(T.net, *test, T.w)}
        print(f"test {k:15s} (epoch {ep:3d})  mIoU {res[k]['miou']:.2f}  weed {res[k]['weed']:.2f}")
    json.dump(res, open(out / 'test.json', 'w'), indent=1)
    C.write_done(out, a, t0, epochs=a.epochs, n_train=len(X), n_val=len(va), n_test=len(te), **D.provenance(a.train))
