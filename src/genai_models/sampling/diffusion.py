import numpy as np
import torch
from ..data import phenobench as pb
from ..data.conditioning import COND_CH, build_cond
from ..models import dif_dit as dit
from ..models import dif_unet as unet
from ..models import flux

def _branches(emb, emb_null, s_text, s_mask, ones, zeros):
    if s_text == 1.0 and s_mask == 1.0:
        return [(emb, ones)]
    if s_text == 1.0:
        return [(emb, zeros), (emb, ones)]
    return [(emb_null, zeros), (emb, zeros), (emb, ones)]

def _guide(out, s_text, s_mask):
    if len(out) == 1:
        return out[0]
    if len(out) == 2:
        return out[0] + s_mask * (out[1] - out[0])
    return out[0] + s_text * (out[1] - out[0]) + s_mask * (out[2] - out[1])

class UnetSampler:

    def __init__(self, ckpt: str, repo: str=unet.SD15, revision=None, device: str='cuda', amp: str='fp16', ema: bool=True):
        from diffusers import AutoencoderKL, DPMSolverMultistepScheduler
        from transformers import CLIPTextModel, CLIPTokenizer
        dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'off': torch.float32}[amp]
        L = {'local_files_only': True, 'revision': revision}
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        cfg = ck.get('cfg', {})
        model = unet.build(repo, revision, cond_ch=cfg.get('cond_ch', COND_CH), hidden=cfg.get('hidden', 64), dtype=torch.float32, device='cpu')
        sd = ck['ema'] if ema and ck.get('ema') else ck['model']
        model.load_state_dict(sd, strict=True)
        self.model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.vae = AutoencoderKL.from_pretrained(repo, subfolder='vae', torch_dtype=dtype, **L).to(device).eval()
        tok = CLIPTokenizer.from_pretrained(repo, subfolder='tokenizer', **L)
        te = CLIPTextModel.from_pretrained(repo, subfolder='text_encoder', torch_dtype=dtype, **L).to(device).eval()
        self.sched = DPMSolverMultistepScheduler.from_pretrained(repo, subfolder='scheduler', algorithm_type='dpmsolver++', **L)

        @torch.no_grad()
        def encode(captions):
            ids = tok(captions, padding='max_length', max_length=tok.model_max_length, truncation=True, return_tensors='pt').input_ids.to(device)
            return te(ids)[0].to(dtype)
        self.encode, self.device = (encode, device)

    def _eps(self, lat, t, emb, emb_null, cond, s_text, s_mask):
        b = lat.shape[0]
        ones = torch.ones(b, 1, 1, 1, device=lat.device, dtype=lat.dtype)
        br = _branches(emb, emb_null, s_text, s_mask, ones, torch.zeros_like(ones))
        n = len(br)
        tt = t.repeat(n) if torch.is_tensor(t) and t.ndim else t
        out = self.model(lat.repeat(n, 1, 1, 1), tt, encoder_hidden_states=torch.cat([q[0] for q in br]), cond=cond.repeat(n, 1, 1, 1), keep=torch.cat([q[1] for q in br])).chunk(n)
        return _guide(out, s_text, s_mask)

    @torch.no_grad()
    def render(self, name: str, sem: np.ndarray, logarea: np.ndarray, seed: int, steps: int=40, s_text: float=6.0, s_mask: float=2.5) -> np.ndarray:
        dtype = next(self.model.parameters()).dtype
        cond = torch.from_numpy(build_cond(sem, logarea))[None].to(self.device, dtype)
        b, _, h, w = cond.shape
        emb = self.encode([pb.caption_for(name)])
        emb_null = self.encode([''] * b)
        g = torch.Generator(device=self.device).manual_seed(seed)
        lat = torch.randn(b, 4, h, w, generator=g, device=self.device, dtype=dtype)
        self.sched.set_timesteps(steps, device=self.device)
        lat = lat * self.sched.init_noise_sigma
        for t in self.sched.timesteps:
            inp = self.sched.scale_model_input(lat, t)
            lat = self.sched.step(self._eps(inp, t, emb, emb_null, cond, s_text, s_mask), t, lat).prev_sample
        vdt = next(self.vae.parameters()).dtype
        img = self.vae.decode((lat / self.vae.config.scaling_factor).to(vdt)).sample
        return to_uint8(img)[0]

class DitSampler:

    def __init__(self, ckpt: str, revision=None, device: str='cuda', amp: str='bf16', ema: bool=True):
        dtype = {'bf16': torch.bfloat16, 'off': torch.float32}[amp]
        self.model, ck = dit.build_from_ckpt(ckpt, device=device, dtype=dtype, ema=ema, revision=revision)
        repo = ck.get('cfg', {}).get('repo', flux.FLUX2)
        self.vae = flux.load_vae(repo, revision, torch.float32, device)
        self.sched = flux.load_scheduler(repo, revision)
        self.text, self.device = (ck['text'], device)

    def _velocity(self, lat, cond, sigma, emb, emb_null, img_ids, txt_ids, s_text, s_mask):
        b = lat.shape[0]
        ones = torch.ones(b, 1, 1, device=lat.device, dtype=lat.dtype)
        br = _branches(emb, emb_null, s_text, s_mask, ones, torch.zeros_like(ones))
        n = len(br)
        out = self.model(lat.repeat(n, 1, 1), cond.repeat(n, 1, 1), sigma.repeat(n), torch.cat([q[0] for q in br]), img_ids, txt_ids, torch.cat([q[1] for q in br])).chunk(n)
        return _guide(out, s_text, s_mask)

    @torch.no_grad()
    def render(self, name: str, sem: np.ndarray, seed: int, steps: int=40, s_text: float=4.0, s_mask: float=2.5) -> np.ndarray:
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
        dtype = next(self.model.parameters()).dtype
        sems = np.asarray(sem)[None]
        b, h, w = sems.shape
        gh, gw = (h // flux.TOKEN_F, w // flux.TOKEN_F)
        cond = flux.cond_tokens(self.vae, sems, device=self.device).to(dtype)
        row = flux.text_lookup(self.text)
        emb_all = self.text['embeds'].to(self.device, dtype)
        emb = emb_all[torch.tensor([row[pb.caption_for(name)]], device=self.device)]
        emb_null = emb_all[row['']][None].expand(b, -1, -1)
        img_ids = flux.latent_ids(gh, gw).to(self.device)
        txt_ids = self.text['text_ids'].to(self.device)
        g = torch.Generator(device=self.device).manual_seed(seed)
        lat = torch.randn(b, gh * gw, flux.TOKEN_CH, generator=g, device=self.device, dtype=dtype)
        mu = compute_empirical_mu(image_seq_len=gh * gw, num_steps=steps)
        self.sched.set_timesteps(steps, device=self.device, mu=mu)
        self.sched.set_begin_index(0)
        for t in self.sched.timesteps:
            sigma = (t / 1000).to(dtype).expand(b)
            v = self._velocity(lat, cond, sigma, emb, emb_null, img_ids, txt_ids, s_text, s_mask)
            lat = self.sched.step(v.float(), t, lat.float(), return_dict=False)[0].to(dtype)
        img = flux.decode_tokens(self.vae, lat.float(), gh, gw)
        return to_uint8(img)[0]

def to_uint8(x: torch.Tensor) -> np.ndarray:
    y = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
    return y.transpose(1, 2, 0) if y.ndim == 3 else y.transpose(0, 2, 3, 1)
