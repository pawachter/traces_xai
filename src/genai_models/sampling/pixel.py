import numpy as np
import torch
from ..data import phenobench as pb
from ..models import dif_pix as mdl
from .gan import rederive_sn

def sigma_grid(steps: int=32, rho: float=7.0, s_max: float=640.0, s_min: float=0.002):
    i = torch.arange(steps, dtype=torch.float64)
    t = (s_max ** (1 / rho) + i / (steps - 1) * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho
    return torch.cat([t, t.new_zeros(1)])

@torch.no_grad()
def heun(denoise, eps: torch.Tensor, steps: int=32, rho: float=7.0, s_max: float=640.0, s_min: float=0.002) -> torch.Tensor:
    t = sigma_grid(steps, rho, s_max, s_min).tolist()
    x = eps.float() * t[0]
    for i in range(steps):
        d0 = (x - denoise(x, t[i])) / t[i]
        xn = x + (t[i + 1] - t[i]) * d0
        if t[i + 1] > 0:
            d1 = (xn - denoise(xn, t[i + 1])) / t[i + 1]
            xn = x + (t[i + 1] - t[i]) * 0.5 * (d0 + d1)
        x = xn
    return x

def planes_of(sems, names, device):
    lab = torch.from_numpy(np.stack(sems)).long().to(device)
    oh = torch.nn.functional.one_hot(lab, pb.NUM_CLASSES).permute(0, 3, 1, 2).float()
    st = torch.zeros(oh.shape[0], 3, *oh.shape[2:], device=device)
    for i, nm in enumerate(names):
        st[i, pb.STAGES.index(pb.stage_of(nm))] = 1.0
    return torch.cat([oh, st], 1)

def guided(model, amp, cfg_mask: float):

    def denoise(x, se, planes):
        b = x.shape[0]
        s = se / (1.0 + se)
        xs = x / (1.0 + se)
        if cfg_mask == 1.0:
            xs_in, pl, sg = (xs, planes, x.new_full((b,), s))
        else:
            null = planes.clone()
            null[:, :pb.NUM_CLASSES] = 0
            xs_in, pl, sg = (xs.repeat(2, 1, 1, 1), torch.cat([planes, null]), x.new_full((2 * b,), s))
        with torch.autocast('cuda', dtype=amp, enabled=amp is not None):
            out = model(xs_in, pl, sg)
        return out if cfg_mask == 1.0 else out[b:] + cfg_mask * (out[:b] - out[b:])
    return denoise

class PixSampler:

    def __init__(self, ckpt: str, device: str='cuda', amp: str='bf16', rederive: bool=True, steps: int=32, rho: float=7.0, s_max: float=640.0, s_min: float=0.002):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.model = mdl.build(ck['args'])
        sd = self.model.state_dict()
        if not ck.get('ema'):
            raise SystemExit(f'{ckpt} carries no EMA')
        for k, v in ck['ema'].items():
            sd[k].copy_(v.to(sd[k].dtype))
        sn = any((k.endswith('weight_orig') for k in sd))
        if sn and rederive:
            rederive_sn(sd)
        self.model = self.model.to(device).eval().requires_grad_(False)
        self.device, self.knobs = (device, (steps, rho, s_max, s_min))
        self.amp = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'off': None}[amp]
        self.settings = {'weights': 'ema', 'steps': steps, 'rho': rho, 'sigma_max': s_max, 'sigma_min': s_min, 'amp': amp, 'precond': self.model.precond, **({'sn_uv': 'power iteration x500 on the EMA weights'} if sn and rederive else {})}

    @torch.no_grad()
    def render(self, name: str, sem: np.ndarray, seed: int, cfg_mask: float=1.0) -> torch.Tensor:
        planes = planes_of([sem], [name], self.device)
        g = torch.Generator(device=self.device).manual_seed(seed)
        eps = torch.randn(1, 3, *sem.shape, generator=g, device=self.device)
        den = guided(self.model, self.amp, float(cfg_mask))
        return heun(lambda x, se: den(x, se, planes), eps, *self.knobs)[0]
