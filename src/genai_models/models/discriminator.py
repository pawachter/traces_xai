import torch
import torch.nn as nn
import torch.nn.functional as F
from . import flux
from .layers import sn_conv, up2

class _Down(nn.Module):

    def __init__(self, i, o):
        super().__init__()
        self.body = nn.Sequential(sn_conv(i, o, 3, 1, 1), nn.LeakyReLU(0.2, True), sn_conv(o, o, 3, 1, 1), nn.LeakyReLU(0.2, True))

    def forward(self, x):
        return F.avg_pool2d(self.body(x), 2)

class _Up(nn.Module):

    def __init__(self, i, o):
        super().__init__()
        self.body = nn.Sequential(sn_conv(i, o, 3, 1, 1), nn.LeakyReLU(0.2, True), sn_conv(o, o, 3, 1, 1), nn.LeakyReLU(0.2, True))

    def forward(self, x, skip):
        return self.body(torch.cat([up2(x), skip], dim=1))

class OASISDiscriminator(nn.Module):

    def __init__(self, num_classes: int=3, ch: int=64):
        super().__init__()
        enc = [ch, ch * 2, ch * 4, ch * 8, ch * 8, ch * 8]
        n = len(enc) - 1
        self.stem = nn.Sequential(sn_conv(3, enc[0], 3, 1, 1), nn.LeakyReLU(0.2, True))
        self.downs = nn.ModuleList([_Down(enc[i], enc[i + 1]) for i in range(n)])
        self.dec_out = [enc[n - 1 - i] for i in range(n)]
        dec_in = [(enc[n] if i == 0 else self.dec_out[i - 1]) + enc[n - 1 - i] for i in range(n)]
        self.ups = nn.ModuleList([_Up(dec_in[i], self.dec_out[i]) for i in range(n)])
        self.head = nn.Conv2d(self.dec_out[-1], num_classes + 1, 1)

    def forward(self, x):
        h = self.stem(x)
        skips = []
        for d in self.downs:
            skips.append(h)
            h = d(h)
        for i, u in enumerate(self.ups):
            h = u(h, skips[len(skips) - 1 - i])
        return self.head(h)

class LatentD(nn.Module):

    def __init__(self, cond_nc: int, ch: int=256):
        super().__init__()
        lrelu = lambda: nn.LeakyReLU(0.2, True)
        self.body = nn.Sequential(sn_conv(flux.LATENT_CH + cond_nc, ch, 3, 1, 1), lrelu(), sn_conv(ch, ch, 3, 1, 1), lrelu(), sn_conv(ch, 2 * ch, 4, 2, 1), lrelu(), sn_conv(2 * ch, 2 * ch, 3, 1, 1), lrelu(), nn.Conv2d(2 * ch, 1, 3, 1, 1))

    def forward(self, lat, cond):
        return self.body(torch.cat([lat, cond.to(lat.dtype)], 1))
