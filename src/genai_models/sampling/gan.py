import numpy as np
import torch
import torch.nn.functional as F
from ..data import phenobench as pb
SN_ITERS = 500

@torch.no_grad()
def rederive_sn(sd: dict, iters: int=SN_ITERS) -> None:
    for k in [k for k in sd if k.endswith('weight_orig')]:
        b = k[:-len('weight_orig')]
        W = sd[k].flatten(1).double()
        u = F.normalize(sd[b + 'weight_u'].double(), dim=0)
        for _ in range(iters):
            v = F.normalize(W.t() @ u, dim=0)
            u = F.normalize(W @ v, dim=0)
        sd[b + 'weight_u'].copy_(u)
        sd[b + 'weight_v'].copy_(v)

def build_from_ckpt(ck: dict, vae_revision=None):
    ca = ck['args']
    kind = ca.get('gen', 'spade')
    if not ca.get('stage_cond', 0) or ca.get('g_norm', 'batch') != 'group':
        raise SystemExit('not a checkpoint of a published arm (stage planes + GroupNorm expected)')
    nc = pb.NUM_CLASSES + 3
    if kind == 'spade':
        from ..models.gan_spadeg import SPADEGenerator
        gen = SPADEGenerator(nc, ca['z_dim'], ca['ch_g'], ck['num_up'])
    elif kind == 'unet':
        from ..models.gan_unet import UNetGenerator
        gen = UNetGenerator(nc, ca['z_dim'], ca.get('ch_g', 64))
    elif kind == 'gat':
        from ..models import flux
        from ..models.gan_gat import LatentGAN
        gen = LatentGAN(ca['z_dim'], ca.get('vae_repo', flux.FLUX2), ca.get('vae_revision') or vae_revision)
    else:
        raise SystemExit(f'unknown generator kind {kind!r}')
    gen.load_state_dict({k: v.float() for k, v in ck['gen'].items()})
    return gen

class GanSampler:

    def __init__(self, ckpt: str, device: str='cuda', weights: str='raw', vae_revision=None, rederive: bool=True):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.kind = ck['args'].get('gen', 'spade')
        self.gen = build_from_ckpt(ck, vae_revision)
        sd = self.gen.state_dict()
        if weights == 'ema':
            if not ck.get('ema'):
                raise SystemExit(f'{ckpt} carries no EMA')
            for k, v in ck['ema'].items():
                sd[k].copy_(v.to(sd[k].dtype))
        self.rederive = rederive and weights == 'ema' and any((k.endswith('weight_orig') for k in sd))
        if self.rederive:
            rederive_sn(sd)
        self.gen = self.gen.to(device).eval()
        self.device = device
        self.settings = {'weights': weights, 'z_dim': self.gen.z_dim}
        if self.rederive:
            self.settings['sn_uv'] = f'power iteration x{SN_ITERS} on the EMA weights'

    def onehot(self, sems, names):
        lab = torch.from_numpy(np.stack(sems)).long().to(self.device)
        oh = F.one_hot(lab, pb.NUM_CLASSES).permute(0, 3, 1, 2).float()
        planes = torch.zeros(oh.shape[0], 3, *oh.shape[2:], device=self.device)
        for i, nm in enumerate(names):
            planes[i, pb.STAGES.index(pb.stage_of(nm))] = 1.0
        return torch.cat([oh, planes], 1)

    @torch.no_grad()
    def render(self, name: str, sem: np.ndarray, seed: int) -> torch.Tensor:
        onehot = self.onehot([sem], [name])
        g = torch.Generator(device=self.device).manual_seed(seed)
        if getattr(self.gen, 'own_noise', False):
            return self.gen(onehot, generator=g)[0]
        z = torch.randn(1, self.gen.z_dim, *sem.shape, generator=g, device=self.device)
        return self.gen(onehot, z=z)[0]
