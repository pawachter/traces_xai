# Adapted from hse1032/GAT (models/generator.py, custom_layers.py, pos_embed.py, swiglu_ffn.py),
# "Scalable GANs with Transformers", ICML 2026. MIT License, Copyright (c) 2024 Sihyun Yu.
# The rotary embedding follows EVA-02 (MIT, BAAI) as GAT's pos_embed.py does; SwiGLU follows
# DINOv2 (Apache-2.0) as GAT's swiglu_ffn.py does.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..data import phenobench as pb
from . import flux
from .layers import EqualLinear, normalize_2nd_moment

def _rotate_half(x):
    x = x.unflatten(-1, (-1, 2))
    x1, x2 = x.unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)

class Rope2D(nn.Module):

    def __init__(self, dim: int, grid: int, theta: float=10000.0):
        super().__init__()
        freqs = 1.0 / theta ** (torch.arange(0, dim, 2)[:dim // 2].float() / dim)
        f = torch.einsum('i,f->if', torch.arange(grid).float(), freqs).repeat_interleave(2, -1)
        f = torch.cat([f[:, None, :].expand(grid, grid, -1), f[None, :, :].expand(grid, grid, -1)], -1)
        self.register_buffer('cos', f.cos().reshape(grid * grid, -1), persistent=False)
        self.register_buffer('sin', f.sin().reshape(grid * grid, -1), persistent=False)

    def forward(self, t):
        return t * self.cos.to(t.dtype) + _rotate_half(t) * self.sin.to(t.dtype)

class Attention(nn.Module):

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = (heads, dim // heads)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-06)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-06)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = (rope(self.q_norm(q)), rope(self.k_norm(k)))
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))

class SwiGLU(nn.Module):

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)

class GATBlock(nn.Module):

    def __init__(self, dim: int, w_dim: int, heads: int, mlp_ratio: float=4.0):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, elementwise_affine=False, eps=1e-06)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.RMSNorm(dim, elementwise_affine=False, eps=1e-06)
        self.mlp = SwiGLU(dim, int(2 / 3 * mlp_ratio * dim))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(w_dim, 4 * dim))
        self.spatial = nn.Linear(dim, 4 * dim)
        self.noise_strength = nn.Parameter(torch.zeros(dim))

    def forward(self, x, w, m, noise, rope):
        s_msa, g_msa, s_mlp, g_mlp = self.adaLN_modulation(w).unsqueeze(1).chunk(4, dim=-1)
        ss1, sb1, ss2, sb2 = self.spatial(m).chunk(4, dim=-1)
        x = x + noise * self.noise_strength
        x = x + g_msa * self.attn(self.norm1(x) * (1 + s_msa + ss1) + sb1, rope)
        return x + g_mlp * self.mlp(self.norm2(x) * (1 + s_mlp + ss2) + sb2)

class FinalLayer(nn.Module):

    def __init__(self, dim: int, w_dim: int, out_ch: int):
        super().__init__()
        self.norm_final = nn.RMSNorm(dim, elementwise_affine=False, eps=1e-06)
        self.linear = nn.Linear(dim, out_ch)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(w_dim, dim))

    def forward(self, x, w):
        return self.linear(self.norm_final(x) * (1 + self.adaLN_modulation(w).unsqueeze(1)))

def _sincos_2d(dim: int, grid: int) -> torch.Tensor:

    def one(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum('m,d->md', pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    gw, gh = np.meshgrid(np.arange(grid, dtype=np.float32), np.arange(grid, dtype=np.float32))
    return torch.from_numpy(np.concatenate([one(dim // 2, gw), one(dim // 2, gh)], 1)).float()

class GATGenerator(nn.Module):

    def __init__(self, n_stage: int=3, z_dim: int=64, dim: int=768, depth: int=12, heads: int=12, grid: int=32, tok_ch: int=128, noise_ch: int=64):
        super().__init__()
        self.z_dim, self.noise_ch, self.depth, self.grid = (z_dim, noise_ch, depth, grid)
        w_dim = dim
        self.register_buffer('pos_embed', _sincos_2d(dim, grid)[None], persistent=False)
        self.rope = Rope2D(dim // heads // 2, grid)
        self.mask_embed = nn.Linear(tok_ch, dim)
        self.noise_embed = nn.Linear(noise_ch, dim)
        self.stage_embed = nn.Embedding(n_stage, z_dim)
        self.mapping = nn.Sequential(EqualLinear(2 * z_dim, w_dim, lr_mult=0.01), nn.SiLU(), EqualLinear(w_dim, w_dim, lr_mult=0.01))
        self.blocks = nn.ModuleList([GATBlock(dim, w_dim, heads) for _ in range(depth)])
        every = depth // 4
        self.head_after = [(i + 1) * every - 1 for i in range(depth // every)]
        self.final_layers = nn.ModuleList([FinalLayer(dim, w_dim, tok_ch) for _ in self.head_after])
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.stage_embed.weight, std=0.02)
        for mod in [*self.blocks, *self.final_layers]:
            nn.init.xavier_uniform_(mod.adaLN_modulation[-1].weight, gain=0.1)
            nn.init.zeros_(mod.adaLN_modulation[-1].bias)
        for blk in self.blocks:
            nn.init.zeros_(blk.spatial.weight)
            nn.init.zeros_(blk.spatial.bias)

    def forward(self, mask_tok, stage, z, noise_in, noise_blocks):
        w = self.mapping(torch.cat([normalize_2nd_moment(self.stage_embed(stage)), normalize_2nd_moment(z)], dim=1))
        m = self.mask_embed(mask_tok)
        x = self.pos_embed.to(m.dtype) + m + self.noise_embed(noise_in)
        m = F.silu(m)
        out, heads = (0, iter(self.final_layers))
        for i, blk in enumerate(self.blocks):
            x = blk(x, w, m, noise_blocks[i], self.rope)
            if i in self.head_after:
                out = out + next(heads)(x, w)
        return out

class LatentGAN(nn.Module):
    latent = True
    own_noise = True

    def __init__(self, z_dim: int=64, vae_repo: str=flux.FLUX2, vae_revision=None):
        super().__init__()
        self.z_dim, self.vae_repo, self.vae_revision = (z_dim, vae_repo, vae_revision)
        self.net = GATGenerator(n_stage=3, z_dim=z_dim)
        self.head = nn.Conv2d(flux.LATENT_CH, flux.LATENT_CH, 3, padding=1)
        self._vae = [None]
        self.register_buffer('palette', torch.from_numpy(pb.PALETTE).float(), persistent=False)

    def set_vae(self, vae):
        self._vae[0] = vae

    @property
    def vae(self):
        if self._vae[0] is None:
            self._vae[0] = flux.load_vae(self.vae_repo, self.vae_revision, torch.float32, self.palette.device)
        return self._vae[0]

    def stage_index(self, onehot):
        return onehot[:, pb.NUM_CLASSES:pb.NUM_CLASSES + 3].amax((2, 3)).argmax(1)

    @torch.no_grad()
    def mask_tokens(self, onehot):
        sem = onehot[:, :pb.NUM_CLASSES].argmax(1)
        x = self.palette[sem].permute(0, 3, 1, 2).div(127.5).sub(1.0)
        with torch.autocast(onehot.device.type, enabled=False):
            return flux.encode_tokens(self.vae, x.float(), sample=False)

    def cond_latent(self, onehot):
        lab = F.pixel_unshuffle(onehot[:, :pb.NUM_CLASSES], flux.LATENT_F)
        planes = onehot[:, pb.NUM_CLASSES:]
        return torch.cat([lab, F.interpolate(planes, size=lab.shape[-2:], mode='nearest')], 1)

    @property
    def cond_latent_nc(self) -> int:
        return pb.NUM_CLASSES * flux.LATENT_F ** 2 + 3

    def tokens(self, onehot, generator=None):
        b, _, h, w = onehot.shape
        dev = onehot.device
        rnd = lambda *s: torch.randn(*s, generator=generator, device=dev)
        gh, gw = (h // flux.TOKEN_F, w // flux.TOKEN_F)
        mt = self.mask_tokens(onehot)
        z, n_in, n_blk = (rnd(b, self.z_dim), rnd(b, gh * gw, self.net.noise_ch), rnd(self.net.depth, b, gh * gw, 1))
        tok = self.net(mt, self.stage_index(onehot), z, n_in, n_blk)
        return flux.tokens_of(self.head(flux.latent_of(tok, gh, gw)))

    def decode(self, tokens, h: int, w: int):
        return flux.decode_tokens(self.vae, tokens, h // flux.TOKEN_F, w // flux.TOKEN_F)

    def forward(self, onehot, generator=None):
        return self.decode(self.tokens(onehot, generator), *onehot.shape[-2:])

    @torch.no_grad()
    def ae_pair(self, real):
        h, w = real.shape[-2:]
        tok = flux.encode_tokens(self.vae, real, sample=False)
        return (tok, self.decode(tok, h, w))
