import torch
import torch.nn as nn
from . import flux

class CondEmbedder(nn.Module):

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.cond = nn.Linear(base.in_features, base.out_features, bias=False, dtype=base.weight.dtype, device=base.weight.device)
        nn.init.zeros_(self.cond.weight)
        self._cond = None

    def set(self, cond):
        self._cond = cond

    def forward(self, x):
        c = self._cond
        if c is None:
            return self.base(x)
        return self.base(x) + self.cond(c.to(x.dtype))

class CondFlux2(nn.Module):

    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer
        embed = CondEmbedder(transformer.x_embedder)
        transformer.x_embedder = embed
        self._embed = [embed]

    def new_parameters(self):
        return list(self._embed[0].cond.parameters())

    def enable_gradient_checkpointing(self):
        self.transformer.enable_gradient_checkpointing()

    def forward(self, hidden_states, cond, timestep, encoder_hidden_states, img_ids, txt_ids, keep=None):
        self._embed[0].set(cond if keep is None else cond * keep.to(cond.dtype))
        try:
            return self.transformer(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, timestep=timestep, img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False)[0]
        finally:
            self._embed[0].set(None)

def build(repo: str=flux.FLUX2, revision=None, dtype=torch.float32, device='cpu') -> CondFlux2:
    return CondFlux2(flux.load_transformer(repo, revision, dtype, device))

def build_from_ckpt(path: str, device: str='cuda', dtype=torch.bfloat16, ema: bool=True, revision=None):
    from diffusers import Flux2Transformer2DModel
    ck = torch.load(path, map_location='cpu', weights_only=False)
    repo = ck.get('cfg', {}).get('repo', flux.FLUX2)
    cfg = Flux2Transformer2DModel.load_config(repo, subfolder='transformer', revision=revision, local_files_only=True)
    model = CondFlux2(Flux2Transformer2DModel.from_config(cfg).to(dtype))
    sd = ck['ema'] if ema and ck.get('ema') else ck['model']
    model.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True)
    return (model.to(device).eval().requires_grad_(False), ck)
