import csv
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from traces_xai import common as C
from traces_xai import data as D
LR, WD, BATCH, EVAL_BATCH = (0.001, 0.05, 32, 64)
WARMUP_EPOCHS = 2
PRECISE_BN = 640
SCHEMES = {'A': ('train', 'val', 'test')}

def role_data(arm, region, names):
    real, synth = (D.load_real(names), D.load_render(arm, names))
    X = np.concatenate([real, synth])
    y = np.repeat([0.0, 1.0], len(names)).astype(np.float32)
    return (X, y, names)

class TrainSet(torch.utils.data.Dataset):

    def __init__(self, X, y, seed):
        self.X, self.y = (X, y)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img = np.rot90(self.X[i], int(self.rng.integers(0, 4)))
        if self.rng.random() < 0.5:
            img = img[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(img)), torch.tensor(self.y[i]))

class Net:

    def __init__(self, dev):
        self.dev = dev
        self.model = torchvision.models.resnet18(weights=None, num_classes=1).to(dev).to(memory_format=torch.channels_last)

    def __call__(self, x):
        x = x.to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float()
        x = (x / 255.0 - 0.5) / 0.5
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model(x).float().squeeze(1)

@torch.no_grad()
def precise_bn(net, X, n):
    bns = [m for m in net.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    net.model.train()
    idx = np.random.default_rng(0).permutation(len(X))[:n]
    for i in range(0, len(idx), EVAL_BATCH):
        net(torch.as_tensor(X[idx[i:i + EVAL_BATCH]]))
    for m in bns:
        m.momentum = 0.1

def evaluate(net, X, y):
    net.model.eval()
    loss = torch.zeros((), dtype=torch.float64, device=net.dev)
    hit = torch.zeros((), dtype=torch.long, device=net.dev)
    with torch.no_grad():
        for i in range(0, len(X), EVAL_BATCH):
            z = net(torch.as_tensor(X[i:i + EVAL_BATCH]))
            t = torch.as_tensor(y[i:i + EVAL_BATCH]).to(net.dev)
            loss += F.binary_cross_entropy_with_logits(z, t, reduction='sum').double()
            hit += ((z >= 0).float() == t).sum()
    net.model.train()
    return {'loss': loss.item() / len(X), 'acc': 100.0 * hit.item() / len(X)}

class Trainer:

    def __init__(self, a, X, y, dev):
        self.dev = dev
        self.net = Net(dev)
        self.opt = torch.optim.AdamW(self.net.model.parameters(), lr=a.lr, weight_decay=WD, fused=True)
        self.spe = len(X) // BATCH
        if self.spe == 0:
            raise SystemExit(f'{len(X)} training images make no batch of {BATCH}')
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, C.schedule(a.epochs * self.spe, WARMUP_EPOCHS * self.spe))
        gen = torch.Generator().manual_seed(a.seed)
        self.dl = C.loader(TrainSet(X, y, a.seed), BATCH, a.workers, gen, C.worker_rng)

    def step(self, x, t):
        loss = F.binary_cross_entropy_with_logits(self.net(x), t.to(self.dev, non_blocking=True))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.sched.step()
        return loss.detach()

    def epoch(self):
        t0, wait, losses = (time.time(), 0.0, [])
        it = iter(self.dl)
        while True:
            tw = time.time()
            try:
                x, t = next(it)
            except StopIteration:
                break
            wait += time.time() - tw
            losses.append(self.step(x, t))
        loss = float(torch.stack(losses).mean())
        torch.cuda.synchronize()
        return (loss, time.time() - t0, wait)

def train(a):
    dev = 'cuda'
    roles = [C.subset(D.names(r), a.limit) for r in SCHEMES[a.scheme]]
    D.require_cache()
    D.require_renders(a.arm)
    out = C.run_dir(C.disc_dir(a.arm, a.scheme, a.region, a.seed, a.tag), a.skip_done)
    if out is None:
        return
    t0 = time.time()
    fit = role_data(a.arm, a.region, roles[0])
    sel = role_data(a.arm, a.region, roles[1])
    evl = role_data(a.arm, a.region, roles[2])
    print(f'[eval3] {a.arm} {a.scheme} {a.region} seed {a.seed}: pairs {len(fit[2])} / {len(sel[2])} / {len(evl[2])}, {a.epochs} epochs, workers {a.workers} -> {out}', flush=True)
    T = Trainer(a, *fit[:2], dev)
    best_loss = (float('inf'), 0)
    cols = ['epoch', 'lr', 'fit_loss_run', 'fit_loss', 'fit_acc', 'select_loss', 'select_acc', 't_train_s', 't_wait_s', 't_eval_s', 't_ckpt_s', 'img_per_s', 'peak_mem_gb']
    with open(out / 'log.csv', 'w', newline='') as f:
        log = csv.DictWriter(f, cols)
        log.writeheader()
        for ep in range(1, a.epochs + 1):
            torch.cuda.reset_peak_memory_stats()
            loss_run, t_train, t_wait = T.epoch()
            te0 = time.time()
            if a.precise_bn:
                precise_bn(T.net, fit[0], a.precise_bn)
            ef, es = (evaluate(T.net, *fit[:2]), evaluate(T.net, *sel[:2]))
            t_eval = time.time() - te0
            tc0 = time.time()
            if es['loss'] < best_loss[0]:
                best_loss = (es['loss'], ep)
                torch.save(T.net.model.state_dict(), out / 'lowest_val_loss.pt')
            t_ckpt = time.time() - tc0
            log.writerow({'epoch': ep, 'lr': T.sched.get_last_lr()[0], 'fit_loss_run': loss_run, 'fit_loss': ef['loss'], 'fit_acc': ef['acc'], 'select_loss': es['loss'], 'select_acc': es['acc'], 't_train_s': t_train, 't_wait_s': t_wait, 't_eval_s': t_eval, 't_ckpt_s': t_ckpt, 'img_per_s': T.spe * BATCH / t_train, 'peak_mem_gb': torch.cuda.max_memory_allocated() / 2 ** 30})
            f.flush()
            print(f"ep {ep:3d}  loss {loss_run:.4f}  fit {ef['acc']:.2f} %  select {es['acc']:.2f} % ({es['loss']:.4f})  {t_train:.0f}+{t_eval:.0f}+{t_ckpt:.1f} s  wait {t_wait:.1f} s", flush=True)
    torch.save(T.net.model.state_dict(), out / 'last.pt')
    res = {}
    for k, ep in (('lowest_val_loss', best_loss[1]),):
        T.net.model.load_state_dict(torch.load(out / f'{k}.pt', map_location=dev))
        res[k] = {'epoch': ep, **evaluate(T.net, *evl[:2])}
        print(f"test {k:16s} (epoch {ep:3d})  acc {res[k]['acc']:.2f} %  loss {res[k]['loss']:.4f}")
    json.dump(res, open(out / 'test.json', 'w'), indent=1)
    C.write_done(out, a, t0, epochs=a.epochs, pairs=[len(fit[2]), len(sel[2]), len(evl[2])], **D.provenance(a.arm))
