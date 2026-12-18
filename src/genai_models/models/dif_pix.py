import torch
from .gan_unet import UNetGenerator
SIGMA_CLAMP = (0.0001, 1.0 - 0.0001)
N_FOURIER, MAX_POSITIONS = (64, 10000.0)

def fourier(c: torch.Tensor, dim: int=N_FOURIER, max_positions: float=MAX_POSITIONS):
    half = dim // 2
    freqs = (1.0 / max_positions) ** (torch.arange(half, device=c.device, dtype=torch.float32) / half)
    x = c.float()[:, None] * freqs[None]
    return torch.cat([x.cos(), x.sin()], 1)

def noise_level(sigma: torch.Tensor) -> torch.Tensor:
    return sigma / (1.0 - sigma)

class PixDenoiser(UNetGenerator):

    def __init__(self, ch: int=64, w_dim: int=512, precond: bool=False, sigma_data: float=0.5, hires_blocks: bool=False, attn_res=(), dropout: float=0.1):
        super().__init__(9, N_FOURIER, ch, w_dim, hires_blocks=hires_blocks, attn_res=attn_res, noise=False, sn=not precond, dropout=dropout, zero_last=precond, lr_mult=1.0 if precond else 0.01, draw_all_skips=True)
        self.precond, self.sigma_data = (precond, float(sigma_data))

    def forward(self, x_s, planes, sigma):
        s = sigma.float().clamp(*SIGMA_CLAMP)
        se = noise_level(s)
        w = self.mapping(fourier(0.25 * se.log()))
        if not self.precond:
            return torch.tanh(self.trunk(torch.cat([x_s, planes.to(x_s.dtype)], 1), w)).float()
        sd = self.sigma_data
        k = lambda v: v[:, None, None, None]
        xt = x_s.float() * k(1.0 + se)
        c_in = (se ** 2 + sd ** 2).rsqrt()
        c_skip, c_out = (sd ** 2 * c_in ** 2, se * sd * c_in)
        f = self.trunk(torch.cat([(xt * k(c_in)).to(x_s.dtype), planes.to(x_s.dtype)], 1), w)
        return k(c_skip) * xt + k(c_out) * f.float()

def build(a) -> PixDenoiser:
    g = (lambda k, d=None: a.get(k, d)) if isinstance(a, dict) else lambda k, d=None: getattr(a, k, d)
    return PixDenoiser(g('ch_g', 64), g('w_dim', 512), bool(g('precond', False)), float(g('sigma_data') or 0.5), bool(g('hires_blocks', False)), tuple(g('attn_res', None) or ()), float(g('dropout', 0.1)))

def sigma_of(u: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * u / (1.0 + (shift - 1.0) * u)

def count(model) -> float:
    return sum((p.numel() for p in model.parameters())) / 1000000.0
