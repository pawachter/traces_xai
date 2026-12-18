import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

def sn_conv(i, o, k, s, p):
    return spectral_norm(nn.Conv2d(i, o, k, s, p))

def up2(x):
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

class BlurDown(nn.Module):

    def __init__(self):
        super().__init__()
        k = torch.tensor([1.0, 3.0, 3.0, 1.0])
        self.register_buffer('k', (k[:, None] * k[None, :] / 64.0)[None, None], persistent=False)

    def forward(self, x):
        c = x.shape[1]
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), self.k.to(x.dtype).expand(c, 1, 4, 4), stride=2, groups=c)

def normalize_2nd_moment(x, dim=1, eps=1e-08):
    return x * (x.square().mean(dim=dim, keepdim=True) + eps).rsqrt()

class EqualLinear(nn.Module):

    def __init__(self, in_dim, out_dim, lr_mult=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.lr_mult = lr_mult
        nn.init.xavier_uniform_(self.weight, gain=1 / lr_mult)

    def forward(self, x):
        return F.linear(x, self.weight * self.lr_mult, self.bias * self.lr_mult)
