import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

MODELS = ("dif_unet", "dif_dit", "dif_pix", "gan_spadeg", "gan_unet", "gan_gat")
STAGES = ("download", "prepare", "critic", "train", "select", "generate", "evaluate", "attribute", "summarize")
SCHEDULES = {
    "dif_unet": {"s0": (90000, 120000), "s2": (100000,)},
    "dif_dit": {"s0": (60000,), "s2": (20000,)},
    "dif_pix": {"s0": (200000,), "s2": (200000,)},
    "gan_spadeg": {"s0": (150000,), "s2": (85000,)},
    "gan_unet": {"s0": (150000, 200000), "s2": (165000,)},
    "gan_gat": {"s0": (150000,), "s2": (125000,)},
}


def parser():
    p = argparse.ArgumentParser(description="Ordered traces_xai workflow; see readme.md.")
    p.add_argument("stage", choices=(*STAGES, "all"))
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--runs", nargs="+", choices=("s0", "s2"), default=["s0", "s2"])
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument("--checkpoints", type=Path,
                   help="extracted supplied-checkpoint archive: s0|s2/<paper name>.pt (see readme.md)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpus", type=int, default=0,
                   help="override generator GPU count; adapt batch_size/accum using --set")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0,
                   help="development execution only: quadrants per split, stratified by date")
    p.add_argument("--train-steps", type=int, default=0,
                   help="development execution only: replace each generator schedule by this budget")
    p.add_argument("--epochs", type=int, default=100,
                   help="detector and segmenter training budget")
    p.add_argument("--critic-steps", type=int, default=7000)
    p.add_argument("--games", nargs="+", choices=("class", "scale", "patch"), default=["class", "scale", "patch"])
    p.add_argument("--detector-seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    return p


def tasks(a):
    stages = STAGES if a.stage == "all" else (a.stage,)
    for stage in stages:
        common = {"stage": stage, "data_root": str(a.data_root), "output_root": str(a.output_root),
                  "device": a.device, "workers": a.workers, "limit": a.limit,
                  "overrides": a.set, "sample_seed": a.sample_seed,
                  "checkpoints": str(a.checkpoints) if a.checkpoints else None}
        if stage in ("download", "prepare", "critic", "summarize"):
            yield {**common, "models": a.models, "runs": a.runs,
                   "critic_steps": a.critic_steps, "games": a.games,
                   "detector_seeds": a.detector_seeds}
        elif stage == "train":
            if a.checkpoints:
                continue
            for run in a.runs:
                for model in a.models:
                    yield {**common, "model": model, "run": run, "gpus": a.gpus,
                           "schedule": (a.train_steps,) if a.train_steps else SCHEDULES[model][run]}
        elif stage in ("select", "generate"):
            for run in a.runs:
                for model in a.models:
                    yield {**common, "model": model, "run": run}
        elif stage == "evaluate":
            for seed in a.detector_seeds:
                yield {**common, "kind": "segmenter", "model": "real", "run": "s0",
                       "seed": seed, "epochs": a.epochs}
            for run in a.runs:
                for model in a.models:
                    for seed in a.detector_seeds:
                        for kind in ("segmenter", "binary"):
                            yield {**common, "model": model, "run": run, "kind": kind,
                                   "seed": seed, "epochs": a.epochs}
                for seed in a.detector_seeds:
                    yield {**common, "model": "joint", "run": run, "kind": "joint",
                           "models": list(MODELS), "seed": seed, "epochs": a.epochs}
                yield {**common, "run": run, "kind": "kid", "models": a.models}
        elif stage == "attribute":
            for run in a.runs:
                for seed in a.detector_seeds:
                    for model in a.models:
                        yield {**common, "model": model, "run": run, "seed": seed,
                               "games": a.games, "kind": "binary"}
                    yield {**common, "model": "joint", "run": run, "seed": seed,
                           "models": a.models, "games": [g for g in a.games if g != "patch"], "kind": "joint"}


def main(argv=None):
    a = parser().parse_args(argv)
    checkout = Path(__file__).resolve().parents[2]
    fallback = checkout if (checkout / "configs").is_dir() else Path(sys.prefix) / "share/traces_xai"
    repo = Path(os.environ.get("TRACES_REPO", fallback)).resolve()
    for key in ("data_root", "output_root", "checkpoints"):
        value = getattr(a, key)
        if value is not None:
            setattr(a, key, (repo / value).resolve() if not value.is_absolute() else value.resolve())
    if a.limit < 0 or min(a.epochs, a.critic_steps, a.workers + 1) < 1:
        raise SystemExit("invalid execution budget")
    if a.limit == 1 and a.stage in ("evaluate", "all"):
        raise SystemExit("limited evaluation training needs at least two quadrants per role")
    env = {**os.environ, "TRACES_REPO": str(repo), "TRACES_DATA": str(a.data_root),
           "TRACES_OUTPUT_BASE": str(a.output_root),
           "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HOME": str(a.data_root / "hf_cache"), "TORCH_HOME": str(a.data_root / "torch_cache"),
           "PYTHONPATH": str(repo / "src")}
    for task in tasks(a):
        cmd = [sys.executable, "-m", "traces_xai.workers", json.dumps(task, sort_keys=True)]
        print(json.dumps(task, sort_keys=True), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, cwd=repo, env=env, check=True)


if __name__ == "__main__":
    main()
