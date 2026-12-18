import csv
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from traces_xai import common as C
from traces_xai import data as D
from traces_xai import eval3_disc as E3
SOURCES = C.DATASETS
ROLES = E3.SCHEMES['A']

def role_data(names):
    n = len(names)
    X = np.empty((len(SOURCES) * n, C.HW, C.HW, 3), np.uint8)
    X[:n] = D.load_real(names)
    for k, arm in enumerate(SOURCES[1:], 1):
        X[k * n:(k + 1) * n] = D.load_render(arm, names)
    return (X, np.repeat(np.arange(len(SOURCES)), n))

class Net(E3.Net):

    def __init__(self, dev):
        self.dev = dev
        self.model = torchvision.models.resnet18(weights=None, num_classes=len(SOURCES)).to(dev).to(memory_format=torch.channels_last)

@torch.no_grad()
def logits(net, X):
    net.model.eval()
    out = []
    for i in range(0, len(X), E3.EVAL_BATCH):
        x = torch.as_tensor(X[i:i + E3.EVAL_BATCH])
        out.append(net(x))
    net.model.train()
    return torch.cat(out)

def evaluate(net, X, y):
    z = logits(net, X)
    t = torch.as_tensor(y).to(net.dev)
    return {'loss': F.cross_entropy(z.double(), t).item(), 'acc': 100.0 * (z.argmax(1) == t).double().mean().item()}

class Trainer(E3.Trainer):

    def __init__(self, a, X, y, dev):
        self.dev = dev
        self.net = Net(dev)
        self.opt = torch.optim.AdamW(self.net.model.parameters(), lr=a.lr, weight_decay=E3.WD, fused=True)
        self.spe = len(X) // E3.BATCH
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, C.schedule(a.epochs * self.spe, E3.WARMUP_EPOCHS * self.spe))
        gen = torch.Generator().manual_seed(a.seed)
        self.dl = C.loader(E3.TrainSet(X, y, a.seed), E3.BATCH, a.workers, gen, C.worker_rng)

    def step(self, x, t):
        loss = F.cross_entropy(self.net(x), t.to(self.dev, non_blocking=True))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.sched.step()
        return loss.detach()

def train(a):
    dev = 'cuda'
    roles = [C.subset(D.names(r), a.limit) for r in ROLES]
    D.require_cache()
    for arm in SOURCES[1:]:
        D.require_renders(arm)
    out = C.run_dir(a.out / C.tagged(C.det_id('A', a.seed), a.tag), a.skip_done)
    if out is None:
        return
    t0 = time.time()
    fit, sel, evl = (role_data(r) for r in roles)
    print(f'[joint] seed {a.seed}: quadrants {len(roles[0])} / {len(roles[1])} / {len(roles[2])} x {len(SOURCES)} sources, {a.epochs} epochs, workers {a.workers} -> {out}', flush=True)
    T = Trainer(a, *fit, dev)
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
                E3.precise_bn(T.net, fit[0], a.precise_bn)
            ef, es = (evaluate(T.net, *fit), evaluate(T.net, *sel))
            t_eval = time.time() - te0
            tc0 = time.time()
            if es['loss'] < best_loss[0]:
                best_loss = (es['loss'], ep)
                torch.save(T.net.model.state_dict(), out / 'lowest_val_loss.pt')
            t_ckpt = time.time() - tc0
            log.writerow({'epoch': ep, 'lr': T.sched.get_last_lr()[0], 'fit_loss_run': loss_run, 'fit_loss': ef['loss'], 'fit_acc': ef['acc'], 'select_loss': es['loss'], 'select_acc': es['acc'], 't_train_s': t_train, 't_wait_s': t_wait, 't_eval_s': t_eval, 't_ckpt_s': t_ckpt, 'img_per_s': T.spe * E3.BATCH / t_train, 'peak_mem_gb': torch.cuda.max_memory_allocated() / 2 ** 30})
            f.flush()
            print(f"ep {ep:3d}  loss {loss_run:.4f}  fit {ef['acc']:.2f} %  select {es['acc']:.2f} % ({es['loss']:.4f})  {t_train:.0f}+{t_eval:.0f}+{t_ckpt:.1f} s  wait {t_wait:.1f} s", flush=True)
    torch.save(T.net.model.state_dict(), out / 'last.pt')
    res = {}
    for k, ep in (('lowest_val_loss', best_loss[1]),):
        T.net.model.load_state_dict(torch.load(out / f'{k}.pt', map_location=dev))
        res[k] = {'epoch': ep, **evaluate(T.net, *evl)}
        print(f"test {k:16s} (epoch {ep:3d})  acc {res[k]['acc']:.2f} %  loss {res[k]['loss']:.4f}")
    z16 = logits(T.net, evl[0]).cpu().numpy()
    np.savez(out / 'test_logits.npz', names=np.array(roles[2]), sources=np.array(SOURCES), labels=evl[1], logits_bf16=z16)
    json.dump(res, open(out / 'test.json', 'w'), indent=1)
    C.write_done(out, a, t0, epochs=a.epochs, quadrants=[len(r) for r in roles], sources=SOURCES, instance=a.instance, provenance={arm: D.provenance(arm) for arm in SOURCES[1:]})
