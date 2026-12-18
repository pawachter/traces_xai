import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from .layers import up2
MULT = [16, 16, 16, 16, 8, 4, 2, 1]

class SPADE(nn.Module):

    def __init__(self, norm_nc: int, cond_nc: int, hidden: int=128, ks: int=3):
        super().__init__()
        self.norm = nn.GroupNorm(math.gcd(32, norm_nc), norm_nc, affine=False)
        pw = ks // 2
        self.shared = nn.Sequential(nn.Conv2d(cond_nc, hidden, ks, padding=pw), nn.ReLU(inplace=True))
        self.gamma = nn.Conv2d(hidden, norm_nc, ks, padding=pw)
        self.beta = nn.Conv2d(hidden, norm_nc, ks, padding=pw)

    def forward(self, x, cond):
        cond = F.interpolate(cond, size=x.shape[-2:], mode='nearest')
        h = self.shared(cond)
        return self.norm(x) * (1 + self.gamma(h)) + self.beta(h)

class SPADEResBlk(nn.Module):

    def __init__(self, fin: int, fout: int, cond_nc: int):
        super().__init__()
        fmid = min(fin, fout)
        self.learned_shortcut = fin != fout
        self.conv_0 = spectral_norm(nn.Conv2d(fin, fmid, 3, padding=1))
        self.conv_1 = spectral_norm(nn.Conv2d(fmid, fout, 3, padding=1))
        self.norm_0 = SPADE(fin, cond_nc)
        self.norm_1 = SPADE(fmid, cond_nc)
        if self.learned_shortcut:
            self.conv_s = spectral_norm(nn.Conv2d(fin, fout, 1, bias=False))
            self.norm_s = SPADE(fin, cond_nc)

    def forward(self, x, cond):
        xs = self.conv_s(F.leaky_relu(self.norm_s(x, cond), 0.2)) if self.learned_shortcut else x
        dx = self.conv_0(F.leaky_relu(self.norm_0(x, cond), 0.2))
        dx = self.conv_1(F.leaky_relu(self.norm_1(dx, cond), 0.2))
        return xs + dx

class SPADEGenerator(nn.Module):

    def __init__(self, num_classes: int=6, z_dim: int=64, ch: int=64, num_up: int=7):
        super().__init__()
        if num_up != 7:
            raise ValueError('gan_spadeg was trained with 7 up-stages (4 -> 512 px)')
        self.z_dim, self.num_up = (z_dim, num_up)
        cond_nc = num_classes + z_dim
        self.ch = [ch * m for m in MULT]
        self.fc = nn.Conv2d(cond_nc, self.ch[0], 3, padding=1)
        self.blocks = nn.ModuleList([SPADEResBlk(self.ch[i], self.ch[i + 1], cond_nc) for i in range(num_up)])
        self.out = nn.Conv2d(self.ch[-1], 3, 3, padding=1)

    def forward(self, onehot, z=None):
        b, _, h, w = onehot.shape
        if z is None:
            z = torch.randn(b, self.z_dim, h, w, device=onehot.device, dtype=onehot.dtype)
        cond = torch.cat([onehot, z], dim=1)
        x = F.interpolate(cond, size=(h // 2 ** self.num_up, w // 2 ** self.num_up), mode='nearest')
        x = self.fc(x)
        for blk in self.blocks:
            x = up2(blk(x, cond))
        return torch.tanh(self.out(F.leaky_relu(x, 0.2)))
