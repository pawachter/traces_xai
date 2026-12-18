import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from ..data import phenobench as pb
from ..train.common import save_atomic
from ..data.index import mask_path
from ..data.streams import Windows
STEPS, BATCH, LR, WARMUP, WD, CLIP = (7000, 8, 0.0001, 500, 0.0001, 5.0)
SCALE = 2
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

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

    def __init__(self, num_classes: int=pb.NUM_CLASSES, weights='IMAGENET1K_V2'):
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

def segment(net, x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1:
        return net(x)
    y = net(F.interpolate(x, scale_factor=scale, mode='bilinear', align_corners=False))
    return F.interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False)

def normalise(x_uint8: torch.Tensor) -> torch.Tensor:
    return (x_uint8.float() / 255.0 - MEAN.to(x_uint8.device)) / STD.to(x_uint8.device)

def class_weights(cache: str, names) -> list:
    counts = np.zeros(pb.NUM_CLASSES)
    for n in names:
        counts += np.bincount(np.array(Image.open(mask_path(cache, n))).ravel(), minlength=pb.NUM_CLASSES)
    w = (counts / counts.sum()) ** (-0.5)
    return [float(v) for v in w / w[0]]

class CriticCrops(torch.utils.data.IterableDataset):

    def __init__(self, cache, cat, names, seed=0):
        self.win = Windows(cache, cat, names, p_weed=0.0, p_crop=0.0)
        self.seed = seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            _, img, sem, _ = self.win.draw(rng)
            yield (torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(sem.astype(np.int64)))

def lr_at(step: int) -> float:
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    t = (step - WARMUP) / max(1, STEPS - WARMUP)
    return LR * 0.5 * (1 + np.cos(np.pi * min(1.0, t)))

def train(cache: str, cat: dict, names, out: str, device='cuda', workers=8, seed=0):
    from torchvision.transforms import v2
    os.makedirs(out, exist_ok=True)
    final = os.path.join(out, 'critic.pt')
    if os.path.exists(final):
        print(f'[critic] {final} exists')
        return final
    torch.manual_seed(seed)
    net = DeepLabV3Plus().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    weights = class_weights(cache, names)
    w = torch.tensor(weights, device=device)
    jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
    step, last = (0, os.path.join(out, 'last.pt'))
    if os.path.exists(last):
        ck = torch.load(last, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step = ck['step']
        print(f'[resume] {last} @ step {step}', flush=True)
    dl = torch.utils.data.DataLoader(CriticCrops(cache, cat, names, seed + step), batch_size=BATCH, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    print(f'[critic] DeepLabV3+ R50 on {len(names)} quadrants, {STEPS} steps x {BATCH}, class weights {np.round(weights, 3).tolist()}', flush=True)
    net.train()
    it, t0, acc = (iter(dl), time.time(), 0.0)
    while step < STEPS:
        x, y = next(it)
        x, y = (x.to(device, non_blocking=True), y.to(device, non_blocking=True))
        x = normalise(torch.stack([jitter(xi) for xi in x]))
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = F.cross_entropy(segment(net, x, SCALE).float(), y, weight=w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()
        step += 1
        acc += float(loss.detach())
        with open(os.path.join(out, 'log.jsonl'), 'a') as stream:
            stream.write(json.dumps({'step': step, 'loss': float(loss.detach()), 'lr': lr_at(step)}) + '\n')
        if step % 100 == 0:
            print(f'  step {step}/{STEPS} loss {acc / 100:.4f} lr {lr_at(step):.2e} {(time.time() - t0) / 100 * 1000:.0f} ms/step', flush=True)
            acc, t0 = (0.0, time.time())
        if step % 1000 == 0 and step < STEPS:
            save_atomic({'model': net.state_dict(), 'opt': opt.state_dict(), 'step': step}, last)
    meta = {'arch': 'deeplabv3plus_r50', 'scale': SCALE, 'steps': STEPS, 'batch': BATCH, 'lr': LR, 'class_weights': weights, 'quadrants': len(names), 'seed': seed}
    save_atomic({'model': net.state_dict(), 'meta': meta}, final)
    json.dump(meta, open(os.path.join(out, 'critic.json'), 'w'), indent=1)
    if os.path.exists(last):
        os.remove(last)
    print(f'[critic] -> {final}', flush=True)
    return final

class Critic:

    def __init__(self, ckpt: str, device='cuda'):
        if not os.path.exists(ckpt):
            raise SystemExit(f'{ckpt} missing; train it once: python scripts/train_critic.py')
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.net = DeepLabV3Plus(weights=None)
        self.net.load_state_dict(ck['model'])
        self.net = self.net.to(device).eval()
        self.device, self.meta = (device, ck['meta'])

    @torch.no_grad()
    def predict(self, img: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].to(self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = segment(self.net, normalise(x), self.meta['scale'])
        return logits.argmax(1)[0].byte().cpu().numpy()
