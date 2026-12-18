import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from .layers import BlurDown, EqualLinear, normalize_2nd_moment, up2
MULT = (1, 2, 4, 8, 8, 8, 8)

def _conv3(cin: int, cout: int, sn: bool=True):
    conv = nn.Conv2d(cin, cout, 3, padding=1, padding_mode='reflect')
    return spectral_norm(conv) if sn else conv

class AdaGN(nn.Module):

    def __init__(self, c: int, w_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(math.gcd(32, c), c, affine=False)
        self.affine = nn.Linear(w_dim, 2 * c)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x, w):
        g, b = self.affine(w)[:, :, None, None].chunk(2, 1)
        return self.norm(x) * (1 + g) + b

class ResBlock(nn.Module):

    def __init__(self, cin: int, cout: int, w_dim: int, noise: bool=False, sn: bool=True, dropout: float=0.0, zero_last: bool=False, draw_all_skips: bool=False):
        super().__init__()
        self.n0, self.c0 = (AdaGN(cin, w_dim), _conv3(cin, cout, sn))
        self.n1, self.c1 = (AdaGN(cout, w_dim), _conv3(cout, cout, sn))
        self.skip = None
        if cin != cout or draw_all_skips:
            skip = nn.Conv2d(cin, cout, 1, bias=False)
            if cin != cout:
                self.skip = spectral_norm(skip) if sn else skip
        self.noise_strength = nn.Parameter(torch.zeros(cout)) if noise else None
        self.dropout = dropout
        if zero_last:
            assert not sn, 'a zero weight under spectral norm has no direction to normalise'
            nn.init.zeros_(self.c1.weight)
            nn.init.zeros_(self.c1.bias)

    def forward(self, x, w, noise=None):
        h = self.c0(F.silu(self.n0(x, w)))
        if self.noise_strength is not None:
            h = h + noise.to(h.dtype) * self.noise_strength.to(h.dtype)[None, :, None, None]
        h = F.silu(self.n1(h, w))
        if self.dropout and self.training:
            h = F.dropout(h, self.dropout)
        h = self.c1(h)
        return (x if self.skip is None else self.skip(x)) + h

class AttnBlock(nn.Module):

    def __init__(self, c: int):
        super().__init__()
        self.norm = nn.GroupNorm(math.gcd(32, c), c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        self.heads = max(1, c // 64)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        o = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(o)

class UNetGenerator(nn.Module):
    own_noise = True

    def __init__(self, num_classes: int=6, z_dim: int=64, ch: int=64, w_dim: int=512, *, hires_blocks: bool=False, attn_res=(), noise: bool=True, sn: bool=True, dropout: float=0.0, zero_last: bool=False, lr_mult: float=0.01, draw_all_skips: bool=False):
        super().__init__()
        self.z_dim, self.noise = (z_dim, noise)
        c = [ch * m for m in MULT]
        blk = lambda cin, cout, px, noisy=False: ResBlock(cin, cout, w_dim, noise=noisy and noise, sn=sn, dropout=dropout if px <= 16 else 0.0, zero_last=zero_last, draw_all_skips=draw_all_skips)
        self.mapping = nn.Sequential(EqualLinear(z_dim, w_dim, lr_mult), nn.SiLU(), EqualLinear(w_dim, w_dim, lr_mult))
        self.stem = _conv3(num_classes, c[0], sn)
        self.blur = BlurDown()
        self.enc = nn.ModuleList([blk(c[i - 1], c[i], 512 >> i) for i in range(1, 6)])
        self.mid = nn.ModuleList([blk(c[5], c[6], 8, True), blk(c[6], c[6], 8, True)])
        self.dec = nn.ModuleList([blk(c[i + 1] + c[i], c[i], 512 >> i, True) for i in range(5, -1, -1)])
        self.out_norm = nn.GroupNorm(math.gcd(32, c[0]), c[0])
        self.out = _conv3(c[0], 3, sn)
        if zero_last:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.hires = nn.ModuleDict({'256': blk(c[1], c[1], 256), '512': blk(c[0], c[0], 512)}) if hires_blocks else None
        attn_res = tuple(attn_res)
        width = {32: c[3], 16: c[4], 8: c[6]}
        self.attn = nn.ModuleDict({f'{where}{px}': AttnBlock(width[px]) for px in attn_res for where in ('enc', 'dec', 'mid') if (where == 'mid') == (px == 8)}) if attn_res else None

    def _attn(self, x, key):
        return self.attn[key](x) if self.attn is not None and key in self.attn else x

    def trunk(self, x, w, rnd=None):
        b, _, h, w_ = x.shape
        if h % 64 or w_ % 64:
            raise ValueError(f'gan_unet downsamples 6 times; {h}x{w_} is not a multiple of 64')
        x = F.silu(self.stem(x))
        skips = [x]
        for j, blk in enumerate(self.enc):
            x = self._attn(blk(self.blur(x), w), f'enc{256 >> j}')
            skips.append(x)
        x = self.blur(x)
        for j, blk in enumerate(self.mid):
            x = blk(x, w, rnd(b, 1, *x.shape[-2:]) if rnd else None)
            if j == 0:
                x = self._attn(x, 'mid8')
        for j, (blk, s) in enumerate(zip(self.dec, reversed(skips))):
            x = blk(torch.cat([up2(x), s], 1), w, rnd(b, 1, *s.shape[-2:]) if rnd else None)
            px = 16 << j
            x = self._attn(x, f'dec{px}')
            if self.hires is not None and str(px) in self.hires:
                x = self.hires[str(px)](x, w)
        return self.out(F.silu(self.out_norm(x)))

    def forward(self, onehot, generator=None):
        b, _, h, w_ = onehot.shape
        if h % 64 or w_ % 64:
            raise ValueError(f'gan_unet downsamples 6 times; {h}x{w_} is not a multiple of 64')
        dev = onehot.device
        rnd = lambda *s: torch.randn(*s, generator=generator, device=dev)
        w = self.mapping(normalize_2nd_moment(rnd(b, self.z_dim).float()))
        return torch.tanh(self.trunk(onehot, w, rnd if self.noise else None))
