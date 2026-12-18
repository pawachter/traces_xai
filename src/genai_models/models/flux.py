import numpy as np
import torch
from ..data import phenobench as pb
FLUX2 = 'black-forest-labs/FLUX.2-klein-base-4B'
LATENT_F = 8
PATCH = 2
TOKEN_F = LATENT_F * PATCH
LATENT_CH = 32
TOKEN_CH = LATENT_CH * PATCH * PATCH
TEXT_LEN = 512
TEXT_LAYERS = (9, 18, 27)
CAPTIONS = tuple(sorted({pb.caption_for(f'{d}_x.png') for d in pb.STAGE})) + ('',)

def _pipe():
    from diffusers import Flux2KleinPipeline
    return Flux2KleinPipeline

def bn_stats(vae, device, dtype):
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    return (mean, std.to(device, dtype))

def encode_tokens(vae, x: torch.Tensor, sample: bool, generator=None) -> torch.Tensor:
    P = _pipe()
    post = vae.encode(x).latent_dist
    lat = post.sample(generator) if sample else post.mode()
    lat = P._patchify_latents(lat)
    mean, std = bn_stats(vae, lat.device, lat.dtype)
    return P._pack_latents((lat - mean) / std)

def decode_tokens(vae, tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    P = _pipe()
    b, n, c = tokens.shape
    assert n == h * w, f'{n} tokens is not {h}x{w}'
    lat = tokens.permute(0, 2, 1).reshape(b, c, h, w)
    mean, std = bn_stats(vae, lat.device, lat.dtype)
    lat = P._unpatchify_latents(lat * std + mean)
    return vae.decode(lat, return_dict=False)[0]

def latent_of(tokens, gh: int, gw: int):
    b, n, c = tokens.shape
    return _pipe()._unpatchify_latents(tokens.permute(0, 2, 1).reshape(b, c, gh, gw))

def tokens_of(lat):
    P = _pipe()
    return P._pack_latents(P._patchify_latents(lat))

def latent_ids(h: int, w: int) -> torch.Tensor:
    return _pipe()._prepare_latent_ids(torch.empty(1, 1, h, w))[0]

def text_ids(length: int=TEXT_LEN) -> torch.Tensor:
    return _pipe()._prepare_text_ids(torch.empty(1, length, 1))[0]

def colorize_batch(sem: np.ndarray) -> torch.Tensor:
    rgb = pb.PALETTE[np.asarray(sem)]
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)

@torch.no_grad()
def cond_tokens(vae, sem, device=None, dtype=None) -> torch.Tensor:
    if torch.is_tensor(sem):
        sem = sem.cpu().numpy()
    x = colorize_batch(sem)
    p = next(vae.parameters())
    x = x.to(device or p.device, dtype or p.dtype)
    return encode_tokens(vae, x, sample=False)

def token_weights(wmap: torch.Tensor) -> torch.Tensor:
    b, h, w = wmap.shape
    return wmap.view(b, h // PATCH, PATCH, w // PATCH, PATCH).mean((2, 4)).reshape(b, -1)

def load_vae(repo: str=FLUX2, revision=None, dtype=torch.float32, device='cuda'):
    from diffusers import AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_pretrained(repo, subfolder='vae', revision=revision, torch_dtype=dtype, local_files_only=True).to(device)
    return vae.eval().requires_grad_(False)

def load_transformer(repo: str=FLUX2, revision=None, dtype=torch.float32, device='cpu'):
    from diffusers import Flux2Transformer2DModel
    return Flux2Transformer2DModel.from_pretrained(repo, subfolder='transformer', revision=revision, torch_dtype=dtype, local_files_only=True).to(device)

def load_scheduler(repo: str=FLUX2, revision=None):
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler.from_pretrained(repo, subfolder='scheduler', revision=revision, local_files_only=True)

@torch.no_grad()
def encode_captions(repo: str=FLUX2, revision=None, captions=CAPTIONS, device: str='cuda'):
    from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM
    L = {'local_files_only': True, 'revision': revision}
    tok = Qwen2TokenizerFast.from_pretrained(repo, subfolder='tokenizer', **L)
    te = Qwen3ForCausalLM.from_pretrained(repo, subfolder='text_encoder', torch_dtype=torch.bfloat16, **L).to(device).eval()
    emb = _pipe()._get_qwen3_prompt_embeds(text_encoder=te, tokenizer=tok, prompt=list(captions), device=device, max_sequence_length=TEXT_LEN, hidden_states_layers=list(TEXT_LAYERS))
    del te
    torch.cuda.empty_cache()
    return {'captions': list(captions), 'embeds': emb.to(torch.bfloat16).cpu(), 'text_ids': text_ids(emb.shape[1]).cpu(), 'repo': repo, 'layers': list(TEXT_LAYERS), 'max_len': TEXT_LEN}

def text_lookup(cache):
    return {c: i for i, c in enumerate(cache['captions'])}
