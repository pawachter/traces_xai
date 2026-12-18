from pathlib import Path

import numpy as np
import torch

from traces_xai import data as D, kid_math as M
from traces_xai.artifacts import bind, digest, write_json
from traces_xai.workers import base_identity, subset


@torch.no_grad()
def features(names, source, net, device, batch=16):
    values = []
    for start in range(0, len(names), batch):
        selected = names[start:start + batch]
        imgs = D.load_real(selected) if source == "real" else D.load_render(source, selected)
        x = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2).contiguous()
        tiles = torch.stack([x[:, :, y:y + 256, col:col + 256]
                             for y in (0, 256) for col in (0, 256)], 1).flatten(0, 1)
        values.append(net(tiles)[0].cpu().numpy())
    return np.concatenate(values).astype(np.float32)


def run(a):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    path = Path(a.data_root) / "torch_cache/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth"
    net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"],
            feature_extractor_weights_path=str(path)).to(a.device).eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    names = [n for role in ("val", "test") for n in subset(D.names(role), a.limit)]
    train = subset(D.names("train"), a.limit)
    fields = [D.field(n) for n in names]
    units = np.repeat(np.arange(len(names)), 4)
    train_units = np.repeat(np.arange(len(train)), 4)
    weights = M.draws(np.array(fields), seed=0)
    out = Path(a.output_root) / "evaluation" / a.run / "heldout_kid"
    sources = [model if a.run == "s0" else model + "_s2" for model in a.models]
    bind(out, base_identity(a, sources={s: D.provenance(s) for s in sources},
                            features=digest(path), names=names, train=train, bootstrap=2000, seed=0))

    def cached(source, split, ns):
        file = out / f"{source}_{split}.npy"
        if not file.exists():
            np.save(file, features(ns, source, net, a.device))
        return np.load(file)

    real, real_train = cached("real", "heldout", names), cached("real", "train", train)
    reference = {"between_splits": 1000 * M.kid(real_train, real, train_units, units, paired=False),
                 "within_heldout": 1000 * M.split_reference(real, units, fields)[0]}
    rows, boot = [], {}
    for model, source in zip(a.models, sources):
        fake = cached(source, "heldout", names)
        draws = 1000 * M.kid(real, fake, units, units, paired=True, W=weights)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({"model": model, "run": a.run,
                     "kid": 1000 * M.kid(real, fake, units, units, paired=True),
                     "lo": float(lo), "hi": float(hi)})
        boot[model] = draws
    write_json(out / "metrics.json", {"reference": reference, "rows": rows})
    np.savez(out / "bootstrap.npz", **boot)
