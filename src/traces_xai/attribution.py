import itertools
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torchvision

from traces_xai import common as C, data as D, games as G, scale_game as S
from traces_xai.artifacts import bind, digest
from traces_xai.workers import base_identity, subset

CHUNK = 256


def frequency_masks(size=512):
    f = np.fft.fftfreq(size)
    radius = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    edges = (0, 1 / 64, 1 / 48, 1 / 32, 1 / 24, 1 / 16,
             1 / 12, 1 / 8, 1 / 6, 1 / 4, 1 / 2, np.inf)
    masks = [(radius >= lo) & (radius < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    masks[0][0, 0] = False
    return np.stack(masks)


def input_tensor(image, device):
    return torch.as_tensor(image, device=device).permute(2, 0, 1).float() / 255


def score(model, x, device, labels=None):
    values = []
    with torch.no_grad():
        for j in range(0, len(x), CHUNK):
            context = torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()
            with context:
                z = model(((x[j:j + CHUNK] - .5) / .5).contiguous(memory_format=torch.channels_last)).float()
            values.append(z[:, 0] if labels is None else z[:, labels[0]] - z[:, labels[1]])
    return torch.cat(values).cpu().numpy()


def class_values(model, r, ref, mask, device, labels):
    coal = torch.as_tensor(G.coalitions(3), device=device)
    reg = mask[None] == torch.arange(3, device=device)[:, None, None]
    selected = (coal[:, :, None, None] & reg[None]).any(1)
    x = torch.where(selected[:, None], r[None], ref[None])
    v = score(model, x, device, labels)
    return v, G.shapley(v[None])[0], float(v[-1] - v[0])


def scale_values(model, r, ref, device, labels, coal):
    band = torch.as_tensor(frequency_masks(), device=device)
    delta = r - ref
    spectrum = torch.fft.fft2(delta)
    parts = torch.cat([delta.mean((1, 2), keepdim=True).expand_as(delta)[None],
                       torch.fft.ifft2(spectrum[None] * band[:, None]).real])
    membership = torch.as_tensor((coal[:, None] >> np.arange(12)) & 1, device=device, dtype=torch.float32)
    values = []
    for start in range(0, len(coal), CHUNK):
        x = ref[None] + torch.einsum("sk,kchw->schw", membership[start:start + CHUNK], parts)
        x = (x.clamp(0, 1) * 255).round() / 255
        values.append(score(model, x, device, labels))
    v = np.concatenate(values)
    return v, S.owen(v[None], coal)[0], float(v[127] - v[0])


def patch_values(model, r, ref, device, game):
    masks, plus, minus = game
    values = []
    for start in range(0, len(masks), CHUNK):
        m = torch.as_tensor(masks[start:start + CHUNK], device=device).repeat_interleave(32, 1).repeat_interleave(32, 2)
        x = torch.where(m[:, None], r[None], ref[None])
        values.append(score(model, x, device))
    v = np.concatenate(values)
    return v, G.patch_owen(v[None], plus, minus)[0], float(v[1] - v[0])


def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    names = subset(D.names("test"), a.limit)
    evaluation = Path(a.output_root) / "evaluation" / a.run
    joint = a.kind == "joint"
    detector = (evaluation / "joint" / C.det_id("A", a.seed) / "lowest_val_loss.pt" if joint else
                C.disc_dir(a.model if a.run == "s0" else a.model + "_s2", "A", "whole", a.seed) / "lowest_val_loss.pt")
    net = torchvision.models.resnet18(weights=None, num_classes=7 if joint else 1).to(a.device).eval().requires_grad_(False)
    net.to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(detector, map_location=a.device, weights_only=True))
    detector_sha = digest(detector)
    models = list(a.models) if joint else [a.model]
    cells = [(model, "real") for model in models]
    if joint:
        cells += list(itertools.combinations(models, 2))
    coal = S.owen_coalitions() if "scale" in a.games else None
    patch = G.patch_game() if "patch" in a.games else None
    for model, foil in cells:
        arm = model if a.run == "s0" else model + "_s2"
        ref_arm = foil if a.run == "s0" or foil == "real" else foil + "_s2"
        labels = ((1 + list(C.ARMS).index(model), 0 if foil == "real" else 1 + list(C.ARMS).index(foil))
                  if joint else None)
        out = Path(a.output_root) / "attribution" / a.run / a.kind / model / foil / f"s{a.seed}"
        # Each game writes its own files, so the games may be computed in separate calls.
        bind(out, base_identity(a, detector=detector_sha, source=D.provenance(arm),
                               reference=D.provenance(ref_arm), names=names))
        for name in names:
            files = {game: out / game / name.replace(".png", ".npz") for game in a.games}
            if all(file.exists() for file in files.values()):
                continue
            r = input_tensor(D.load_render(arm, [name])[0], a.device)
            ref = input_tensor((D.load_real([name]) if foil == "real" else D.load_render(ref_arm, [name]))[0], a.device)
            mask = torch.as_tensor(D.load_mask([name])[0], device=a.device)
            for game, file in files.items():
                if file.exists():
                    continue
                if game == "class":
                    v, phi, span = class_values(net, r, ref, mask, a.device, labels)
                elif game == "scale":
                    v, phi, span = scale_values(net, r, ref, a.device, labels, coal)
                else:
                    v, phi, span = patch_values(net, r, ref, a.device, patch)
                file.parent.mkdir(parents=True, exist_ok=True)
                tmp = file.with_suffix(".tmp.npz")
                np.savez(tmp, name=name, v=v, phi=phi, span=span,
                         area=np.bincount(mask.cpu().numpy().reshape(-1), minlength=3),
                         **({"coal": coal} if game == "scale" else {}))
                tmp.replace(file)
