import torch
import torch.nn as nn
import torch.nn.functional as F
from ..data.conditioning import COND_CH
SD15 = 'stable-diffusion-v1-5/stable-diffusion-v1-5'

class CondBus(nn.Module):

    def __init__(self, cond_ch: int=COND_CH, hidden: int=64):
        super().__init__()
        self.cond_ch, self.hidden = (cond_ch, hidden)
        self.trunk = nn.Sequential(nn.Conv2d(cond_ch, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU())
        self.null = nn.Parameter(torch.zeros(1, cond_ch, 1, 1))
        self._cond, self._cache = (None, {})

    def set(self, cond: torch.Tensor):
        self._cond, self._cache = (cond, {})

    def drop(self, cond: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        return torch.lerp(self.null.to(cond.dtype).expand_as(cond), cond, keep.to(cond.dtype))

    def prime(self, size, levels: int=4):
        h, w = (int(size[0]), int(size[1]))
        for _ in range(levels):
            self.features((h, w))
            h, w = ((h + 1) // 2, (w + 1) // 2)

    def features(self, size) -> torch.Tensor:
        key = tuple((int(s) for s in size))
        if key not in self._cache:
            c = self._cond
            if tuple(c.shape[-2:]) != key:
                mode = 'area' if c.shape[-1] >= key[1] else 'bilinear'
                c = F.interpolate(c, size=key, mode=mode)
            self._cache[key] = self.trunk(c)
        return self._cache[key]

class SPADEGroupNorm(nn.Module):

    def __init__(self, gn: nn.GroupNorm, bus: CondBus):
        super().__init__()
        self.gn = gn
        ch = gn.num_channels
        self.gamma = nn.Conv2d(bus.hidden, ch, 1)
        self.beta = nn.Conv2d(bus.hidden, ch, 1)
        for m in (self.gamma, self.beta):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self._bus = [bus]

    def forward(self, x):
        h = self._bus[0].features(x.shape[-2:]).to(x.dtype)
        return self.gn(x) * (1 + self.gamma(h)) + self.beta(h)

class CondUNet(nn.Module):

    def __init__(self, unet, cond_ch: int=COND_CH, hidden: int=64):
        super().__init__()
        self.unet = unet
        self.cond_ch = cond_ch
        self.bus = CondBus(cond_ch, hidden)
        self._widen_conv_in(cond_ch)
        self.n_spade = self._install_spade(unet)

    def _widen_conv_in(self, cond_ch):
        old = self.unet.conv_in
        new = nn.Conv2d(4 + cond_ch, old.out_channels, old.kernel_size, old.stride, old.padding, dtype=old.weight.dtype, device=old.weight.device)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :4] = old.weight
            new.bias.copy_(old.bias)
        self.unet.conv_in = new
        self.unet.config.in_channels = 4 + cond_ch

    def _install_spade(self, root) -> int:
        targets = [(mod, name, child) for mod in root.modules() for name, child in mod.named_children() if isinstance(child, nn.GroupNorm)]
        for mod, name, child in targets:
            setattr(mod, name, SPADEGroupNorm(child, self.bus))
        return len(targets)

    def new_parameters(self):
        out = list(self.bus.parameters())
        for m in self.modules():
            if isinstance(m, SPADEGroupNorm):
                out += list(m.gamma.parameters()) + list(m.beta.parameters())
        return out

    def forward(self, noisy, t, encoder_hidden_states, cond, keep=None):
        if keep is not None:
            cond = self.bus.drop(cond, keep)
        self.bus.set(cond)
        self.bus.prime(cond.shape[-2:])
        x = torch.cat([noisy, cond.to(noisy.dtype)], dim=1)
        return self.unet(x, t, encoder_hidden_states=encoder_hidden_states).sample

def load_base_unet(repo: str=SD15, revision=None, dtype=torch.float32, device='cuda'):
    from diffusers import UNet2DConditionModel
    return UNet2DConditionModel.from_pretrained(repo, subfolder='unet', revision=revision, torch_dtype=dtype, local_files_only=True).to(device)

def build(repo: str=SD15, revision=None, cond_ch: int=COND_CH, hidden: int=64, dtype=torch.float32, device='cuda') -> CondUNet:
    return CondUNet(load_base_unet(repo, revision, dtype, device), cond_ch, hidden).to(device)
