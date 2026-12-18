import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from traces_xai.artifacts import bind, digest, input_identity, write_json

# The supplied checkpoints are named after the paper's generators.
PAPER_NAMES = {"dif_unet": "Diff-SD", "dif_dit": "Diff-FLUX", "dif_pix": "Diff-Pix",
               "gan_spadeg": "GAN-SPADE", "gan_unet": "GAN-UNet", "gan_gat": "GAN-FLUX"}


def subset(names, limit):
    names = sorted(names)
    if not limit or len(names) <= limit:
        return names
    dates = sorted({n[:5] for n in names})
    groups = [[n for n in names if n.startswith(d)] for d in dates]
    return sorted(
        [n for row in itertools.zip_longest(*groups) for n in row if n is not None][:limit])


def model_config(a):
    from genai_models import config
    cfg = config.load(a.model, a.overrides)
    if cfg["data"]["train_split"] != "train_1":
        raise ValueError("generator training and its critic are restricted to train_1")
    data, out = Path(a.data_root), Path(a.output_root)
    cfg["paths"].update(root=str(data / "PhenoBench"), cache=str(data / "cache"),
                        runs=str(out / "runs"),
                        critic=str(out / "runs/critic/critic.pt"),
                        splits=str(Path(os.environ["TRACES_REPO"]) / "data/splits/splits.json"),
                        quadrants=str(Path(os.environ["TRACES_REPO"]) / "data/splits/quadrants.json"))
    if "text_cache" in cfg["paths"]:
        cfg["paths"]["text_cache"] = str(data / "cache/flux2_text.pt")
    cfg["train"]["seed"] = int(a.run[1:])
    if a.limit:
        manifest = json.loads(Path(cfg["paths"]["splits"]).read_text())
        for split in ("train_1", "train_2", "val_1", "val_2"):
            manifest[split] = subset(manifest[split], a.limit)
        path = out / "inputs" / f"splits_limit{a.limit}.json"
        write_json(path, manifest)
        cfg["paths"]["splits"] = str(path)
        if "limit" in cfg["data"]:
            cfg["data"]["limit"] = 0
    return cfg


def run_name(a):
    return a.model if a.run == "s0" else a.model + "_s2"


def base_identity(a, **extra):
    return {**input_identity(os.environ["TRACES_REPO"], a.data_root), **extra}


def train(a):
    from genai_models import config
    cfg = model_config(a)
    directory = Path(a.output_root) / "runs" / run_name(a)
    identity = base_identity(a, configuration=cfg, schedule=a.schedule, gpus=a.gpus)
    bind(directory, identity)
    marker = directory / "completed.json"
    if marker.exists():
        return
    key = "iters" if cfg["family"] == "gan" else "steps"
    count = a.gpus or cfg["gpus"]
    if cfg["trainer"] in ("gan", "dif_pix") and count != 1:
        raise ValueError("this trainer uses one GPU")
    for budget in a.schedule:
        cfg["train"][key] = budget
        config.save(cfg, str(directory / "config.yaml"))
        cmd = [sys.executable]
        if count > 1:
            cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={count}"]
        cmd += ["-m", f"genai_models.train.{cfg['trainer']}", "--config", str(directory / "config.yaml"),
                "--out", str(directory)]
        subprocess.run(cmd, check=True, env={**os.environ, **cfg.get("env", {})})
    write_json(marker, {"schedule": a.schedule})


def critic(a):
    from genai_models.data.quadrants import load_catalogue, load_split
    from genai_models.eval import critic as module
    root = Path(os.environ["TRACES_REPO"])
    names = subset(load_split(str(root / "data/splits/splits.json"), "train_1"), a.limit)
    cat = load_catalogue(str(root / "data/splits/quadrants.json"))
    directory = Path(a.output_root) / "runs/critic"
    bind(directory, base_identity(a, steps=a.critic_steps, names=names))
    module.STEPS = a.critic_steps
    module.train(str(Path(a.data_root) / "cache"), cat, names, str(directory), a.device, a.workers)


def guidance(a, cfg):
    result = {k: v for k, v in cfg["sample"].items() if k in ("cfg_text", "cfg_mask")}
    if a.run == "s2":
        s0 = Path(a.output_root) / "runs" / a.model / "select/select.json"
        if s0.exists():
            final = json.loads(s0.read_text()).get("final")
            if final:
                result.update({k: v for k, v in final.items() if k in result})
    return result


def supplied(a, cfg):
    stem = Path(a.checkpoints) / a.run / PAPER_NAMES[a.model]
    ckpt = stem.with_name(stem.name + ".pt")
    if not ckpt.is_file():
        raise FileNotFoundError(f"{ckpt}: supplied checkpoint missing")
    settings = {key: value for key, value in cfg["sample"].items() if key in ("cfg_text", "cfg_mask")}
    if cfg["family"] == "gan":
        path = stem.with_name(stem.name + ".json")
        weights = json.loads(path.read_text()).get("weights") if path.exists() else None
        if weights not in ("raw", "ema"):
            raise RuntimeError(f'{path}: a supplied GAN checkpoint needs {{"weights": "raw"}} or {{"weights": "ema"}}')
        settings["weights"] = weights
    return ckpt, settings


def selected(a, cfg):
    if a.checkpoints:
        return supplied(a, cfg)
    directory = Path(a.output_root) / "runs" / run_name(a)
    result = json.loads((directory / "select/select.json").read_text())
    final = result.get("final")
    if final is None:
        raise RuntimeError(f"{directory}: no checkpoint passed selection")
    return directory / final["ckpt"], {k: v for k, v in final.items() if k in ("weights", "cfg_text", "cfg_mask")}


def write_candidates(path, rows):
    with open(path, "w", newline="") as stream:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                          for key, value in row.items()} for row in rows)


def select(a):
    import numpy as np
    from genai_models import archive
    from traces_xai import selection as module
    cfg = model_config(a)
    directory = Path(a.output_root) / "runs" / run_name(a)
    out = directory / "select"
    if a.checkpoints:
        ckpt, knobs = supplied(a, cfg)
        bind(out, base_identity(a, configuration=cfg, supplied=digest(ckpt), sampler=knobs))
        write_json(out / "select.json", {"model": a.model, "mode": "supplied", "checkpoint": str(ckpt),
                                         "final": {"ckpt": ckpt.name, **knobs}})
        return
    snapshots = archive.snapshots(str(directory), "it*.pt" if cfg["family"] == "gan" else "step*.pt")
    if not snapshots:
        raise FileNotFoundError(f"{directory}: train first or supply --checkpoints")
    bind(out, base_identity(a, configuration=cfg, snapshots={Path(p).name: digest(p) for p in snapshots},
                            critic=digest(cfg["paths"]["critic"]),
                            inherited_guidance=guidance(a, cfg), limit=a.limit))
    if (out / "select.json").exists():
        return
    kind = module.kind_of(cfg)
    fixed = guidance(a, cfg)
    if kind == "weights":
        scale = None
    elif kind == "m":
        scale = fixed["cfg_mask"] if a.run == "s2" else cfg["sample"]["cand_mask"]
    else:
        scale = (fixed["cfg_text"], fixed["cfg_mask"]) if a.run == "s2" else (module.LEGACY_TEXT[a.model], module.SCALE_MASK)
    by_name = {Path(p).name: p for p in snapshots}
    passes = []
    # s0 latent diffusion has two passes; s2 never sweeps guidance.
    max_passes = 2 if kind != "weights" and a.run == "s0" else 1
    for index in range(max_passes):
        pass_dir = out / f"pass_{index + 1}"
        pass_dir.mkdir(exist_ok=True)
        ns = SimpleNamespace(**{**vars(a), "set": a.overrides, "out": str(pass_dir),
                                "run": str(directory), "gpus": 1})
        engine = module.Selection(ns, cfg)
        candidates = [engine.evaluate(path, knob) for path in snapshots
                      for knob in (("ema", "raw") if kind == "weights" else (scale,))]
        passing = [c for c in candidates if c["ok"]]
        if not passing:
            write_json(pass_dir / "candidates.json", candidates)
            write_json(out / "select.json", {"model": a.model, "candidates": candidates,
                                             "final": None, "reason": "no candidate passed all gates"})
            write_candidates(out / "candidates.csv", [dict(pass_index=index + 1, **c) for c in candidates])
            return
        leader = min(passing, key=lambda c: c["kid_mean"])
        other = engine.evaluate(by_name[leader["ckpt"]], module.knob_of(leader), seed=1, gates=False)
        delta = float(np.mean([abs(leader["kid"][date] - other["kid"][date]) for date in module.DATES]))
        tied = [c for c in passing if c["kid_mean"] - leader["kid_mean"] <= delta]
        pick = min(tied, key=lambda c: (c["step"], c["kid_mean"]))
        final, grid = pick, []
        if kind != "weights" and a.run == "s0":
            knobs = (sorted({(t, m) for t in module.TEXT_GRID for m in module.MASK_GRID} | {scale})
                     if kind == "tm" else sorted(set(cfg["sample"]["mask_grid"]) | {scale}))
            grid = [pick if knob == scale else engine.evaluate(by_name[pick["ckpt"]], knob) for knob in knobs]
            good = [c for c in grid if c["ok"]]
            best = min(c["kid_mean"] for c in good)
            within = [c for c in good if c["kid_mean"] - best <= delta]
            final = (max(within, key=lambda c: c["iou"]["all"]["weed"]) if kind == "tm"
                     else min(within, key=lambda c: c["cfg_mask"]))
        result = {"model": a.model, "candidates": candidates, "grid": grid, "delta": delta,
                  "leader": leader, "snapshot_pick": pick, "final": final}
        write_json(pass_dir / "selection.json", result)
        passes.append(result)
        # A second pass only when the grid moved the guidance: at the same guidance it would repeat the first.
        unchanged = kind == "weights" or module.knob_of(final) == scale
        if not unchanged:
            scale = module.knob_of(final)
        del engine
        if unchanged:
            break
    write_json(out / "select.json", {**passes[-1], "passes": len(passes)})
    rows = [dict(pass_index=i + 1, **c) for i, result in enumerate(passes) for c in result["candidates"] + result["grid"]]
    write_candidates(out / "candidates.csv", rows)


def generate(a):
    from genai_models.data.quadrants import load_catalogue, load_split, quad_seed
    from genai_models.sampling.render import build_renderer, render_quadrants
    cfg = model_config(a)
    ckpt, knobs = selected(a, cfg)
    cat = load_catalogue(cfg["paths"]["quadrants"])
    render, sampler = build_renderer(a.model, cfg, str(ckpt), knobs.get("weights", ""), a.device,
                                     knobs.get("cfg_mask"), knobs.get("cfg_text"))
    sha = digest(ckpt)
    for split in ("train_1", "train_2", "val_1", "val_2"):
        names = subset(load_split(cfg["paths"]["splits"], split), a.limit)
        out = Path(a.output_root) / "renders" / f"seed_{a.run[1:]}" / a.model / split
        bind(out, base_identity(a, checkpoint=sha, sampler=sampler, names=names, seed=a.sample_seed))
        render_quadrants(render, cfg["paths"]["cache"], names, str(out), a.sample_seed)
        write_json(out / "sampler.json", sampler)
        write_json(out / "manifest.json", {"model": a.model, "ckpt": str(ckpt), "checkpoint_sha256": sha,
                   "sampler": sampler, "split": split, "seed": a.sample_seed,
                   "samples": [{"file": n, "subset": cat[n]["subset"], "seed": quad_seed(n, a.sample_seed)} for n in names]})


def evaluate(a):
    import numpy as np
    import torch
    from traces_xai import common as C, data as D
    if a.kind == "kid":
        from traces_xai.heldout_kid import run
        return run(a)
    arm = a.model if a.run == "s0" or a.model == "real" else a.model + "_s2"
    if a.kind == "segmenter":
        from traces_xai import eval1_seg as module
        if a.limit:
            module.BATCH = min(module.BATCH, max(2, a.limit))
        target = C.seg_dir(arm, a.seed)
        ns = SimpleNamespace(train=arm, seed=a.seed, epochs=a.epochs, limit=a.limit, lr=module.LR,
                             tag="", skip_done=False, workers=a.workers)
    elif a.kind == "binary":
        from traces_xai import eval3_disc as module
        if a.limit:
            module.BATCH = min(module.BATCH, max(2, 2 * a.limit))
        target = C.disc_dir(arm, "A", "whole", a.seed)
        ns = SimpleNamespace(arm=arm, scheme="A", region="whole", seed=a.seed, epochs=a.epochs,
                             limit=a.limit, lr=module.LR, tag="", skip_done=False,
                             workers=a.workers, precise_bn=module.PRECISE_BN)
    else:
        from traces_xai import joint_disc as module
        if a.limit:
            module.E3.BATCH = min(module.E3.BATCH, max(2, 2 * a.limit))
        module.SOURCES = ("real",) + tuple(C.ARMS_S2 if a.run == "s2" else C.ARMS)
        target = C.out_root() / "joint" / C.det_id("A", a.seed)
        ns = SimpleNamespace(instance=a.run, seed=a.seed, epochs=a.epochs, lr=module.E3.LR,
                             limit=a.limit, out=C.out_root() / "joint", tag="", skip_done=False,
                             workers=a.workers, precise_bn=module.E3.PRECISE_BN)
    # A separate state directory protects partially written training directories as well.
    identity = base_identity(a, training=vars(ns), sources={source: D.provenance(source) for source in
                              (module.SOURCES if a.kind == "joint" else (arm,))})
    state = Path(a.output_root) / "state" / a.run / a.kind / arm / str(a.seed)
    bind(state, identity)
    if (state / "completed.json").exists():
        if not (target / "DONE.json").exists():
            raise RuntimeError(f"{target}: completed artifacts missing")
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    module.train(ns)
    write_json(state / "completed.json", {"target": str(target)})


def main():
    a = SimpleNamespace(**json.loads(sys.argv[1]))
    os.environ["TRACES_OUTPUT"] = str(Path(a.output_root) / "evaluation" / getattr(a, "run", "s0"))
    if a.stage != "download":
        from traces_xai.acquisition import WEIGHTS
        assets = Path(a.data_root) / "assets.json"
        paths = [Path(a.data_root) / "torch_cache/hub/checkpoints" / name for name in WEIGHTS]
        if not assets.exists() or any(not path.exists() for path in paths):
            raise FileNotFoundError("pretrained assets are incomplete; run the download stage first")
    if a.stage not in ("download", "prepare"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        if a.stage in ("evaluate", "attribute", "summarize"):
            from traces_xai import common as C
            C.subset = lambda entries, limit, seed=0: subset(entries, limit)
    if a.stage in ("download", "prepare"):
        from traces_xai import acquisition
        getattr(acquisition, a.stage)(a)
    elif a.stage == "attribute":
        from traces_xai.attribution import run
        run(a)
    elif a.stage == "summarize":
        from traces_xai.summarize import run
        run(a)
    else:
        globals()[a.stage](a)


if __name__ == "__main__":
    main()
