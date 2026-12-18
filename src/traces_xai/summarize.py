import itertools
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from traces_xai import games as G, scale_game as SG, stats as S
from traces_xai.artifacts import digest, write_json
from traces_xai.runner import MODELS
from traces_xai.workers import base_identity

CLASS = ("soil", "crop", "weed")
COARSE = (2, 3, 4, 5)
PIXEL = ("dif_pix", "gan_spadeg", "gan_unet")
FLUX = ("dif_dit", "gan_gat")
# Generator runs whose game failed parameter randomisation (appendix §1.2), per (detector kind, game).
# Their cue and outcome leave the correlations; the mean analysis keeps the generator's valid run.
FAILED_RANDOMISATION = {("binary", "scale"): {("s2", "gan_gat")}}


def pool(phis, spans):
    phis, spans = np.asarray(phis, np.float64), np.asarray(spans, np.float64)
    eligible = spans > G.SPAN_MIN
    counts = eligible.sum(0)
    weight = eligible / np.maximum(counts, 1)
    return ((phis * weight.reshape((*weight.shape,) + (1,) * (phis.ndim - 2))).sum(0),
            (spans * weight).sum(0), counts > 0, eligible)


def load_cell(directory, seeds, game):
    files = [sorted((directory / f"s{s}" / game).glob("*.npz")) for s in seeds]
    if not files or not files[0]:
        raise FileNotFoundError(f"{directory}: run attribute for {game} first")
    names = [[file.name for file in fs] for fs in files]
    if any(ns != names[0] for ns in names[1:]):
        raise RuntimeError(f"{directory}: detector seeds cover different inputs")
    phis, spans, areas = [], [], None
    for fs in files:
        z = [np.load(f) for f in fs]
        phis.append(np.stack([q["phi"] for q in z]))
        spans.append(np.array([q["span"].item() for q in z]))
        if areas is None:
            areas = np.stack([q["area"] for q in z])
        for q in z:
            q.close()
    names = [name.replace(".npz", ".png") for name in names[0]]
    phi, span, keep, eligible = pool(phis, spans)
    return {"names": names, "phi": phi, "span": span, "keep": keep,
            "raw_phi": np.asarray(phis), "raw_span": np.asarray(spans),
            "eligible": eligible, "area": areas}


def evidence(value, lo, hi, seeds, reference=0):
    direction = np.sign(value - reference)
    return bool((lo > reference or hi < reference) and len(seeds) == 3 and
                np.all(np.sign(np.asarray(seeds) - reference) == direction))


def share_rows(cell, info, game, seeds):
    keep = cell["keep"]
    phi, span = cell["phi"][keep], cell["span"][keep]
    fid = S.field_ids(cell["names"])[keep]
    players = CLASS if game == "class" else SG.PLAYERS
    groups = [(name, [i]) for i, name in enumerate(players)]
    if game == "scale":
        groups += [("16-64px", list(COARSE)), ("8-16px", [6, 7]), ("4-8px", [8, 9]), ("<4px", [10, 11])]
    rows = []
    for name, idx in groups:
        if not keep.any():
            rows.append({**info, "game": game, "player": name, "pairs": 0,
                         "share": np.nan, "lo": np.nan, "hi": np.nan, "evidence": False,
                         **({"enrichment": np.nan, "enrich_lo": np.nan, "enrich_hi": np.nan,
                             "enrichment_evidence": False} if game == "class" else {})})
            continue
        num = phi[:, idx].sum(1)
        share = float(num.sum() / span.sum())
        lo, hi = G.ratio_ci(num, span, fid)
        per_seed = []
        for s in range(len(seeds)):
            kp = cell["eligible"][s]
            den = cell["raw_span"][s, kp].sum()
            per_seed.append(float(cell["raw_phi"][s, kp][:, idx].sum() / den) if den > 0 else np.nan)
        row = {**info, "game": game, "player": name, "pairs": int(keep.sum()),
               "share": share, "lo": float(lo), "hi": float(hi),
               "evidence": evidence(share, lo, hi, per_seed),
               **{f"share_s{s}": value for s, value in zip(seeds, per_seed)}}
        if game == "class":
            area = cell["area"][keep][:, idx].sum(1)
            pixels = cell["area"][keep].sum(1)
            fraction = area.sum() / pixels.sum()
            enrichment = share / fraction if fraction > 0 else np.nan
            elo, ehi = G.enrich_ci(num, span, area, pixels, fid)
            enriched = []
            for s, value in enumerate(per_seed):
                kp = cell["eligible"][s]
                af = cell["area"][kp][:, idx].sum() / cell["area"][kp].sum()
                enriched.append(value / af if af > 0 else np.nan)
            row.update(area_fraction=float(fraction), enrichment=float(enrichment),
                       enrich_lo=float(elo), enrich_hi=float(ehi),
                       enrichment_evidence=evidence(enrichment, elo, ehi, enriched, 1),
                       **{f"enrichment_s{s}": value for s, value in zip(seeds, enriched)})
        rows.append(row)
    return rows


def entropy(flat):
    pos = np.clip(flat, 0, None)
    den = pos.sum(1, keepdims=True)
    p = pos / np.maximum(den, 1e-300)
    return -np.sum(p * np.log(np.where(p > 0, p, 1)), 1) / np.log(flat.shape[1])


def patch_statistics(cell, info, seeds):
    keep = cell["keep"]
    phi, span = cell["phi"][keep], cell["span"][keep]
    if not keep.any():
        metrics = {**info, "pairs": 0, **{key: np.nan for key in (
            "entropy_mean", "entropy_median", "effective_patches_mean", "border_credit", "border_lo",
            "border_hi", "explained_variation", "half_credit_patches_median", "positive_patch_fraction",
            "detector_seed_agreement")}, "border_area": 60 / 256}
        return metrics, [{**info, "row": i // 16, "col": i % 16, "mean_share": np.nan,
                          "relative_to_even": np.nan, "lo": np.nan, "hi": np.nan,
                          "evidence_category": 0} for i in range(256)]
    flat = phi.reshape(len(phi), -1)
    shares = flat / span[:, None]
    fid = S.field_ids(cell["names"])[keep]
    # The mean map and the border credit pool like the class and scale shares: summed patch
    # credit over summed spans. Each pair's own map (its credit over its own span) enters the
    # explained variation and the entropy.
    mean = flat.sum(0) / span.sum()
    reference = 1 / 256
    variation = np.square(shares - reference).sum()
    explained = 1 - np.square(shares - mean).sum() / variation if variation > 0 else np.nan
    ring = np.zeros((16, 16), bool)
    ring[[0, -1], :] = True
    ring[:, [0, -1]] = True
    border = flat[:, ring.reshape(-1)].sum(1)
    lo, hi = G.ratio_ci(border, span, fid)
    h = entropy(flat)
    pos = np.clip(flat, 0, None)
    sorted_pos = -np.sort(-pos, axis=1)
    half = (np.cumsum(sorted_pos, 1) < .5 * pos.sum(1, keepdims=True)).sum(1) + 1
    # Detector-seed agreement: per image, the mean Spearman correlation over detector-seed pairs of
    # the positive maps (all pairs, before span filtering), then the median over images.
    raw = np.clip(cell["raw_phi"].reshape(len(seeds), len(cell["names"]), -1), 0, None)
    rhos = [S.spearman(raw[i], raw[j]) for i, j in itertools.combinations(range(len(seeds)), 2)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        agreement = float(np.nanmedian(np.nanmean(rhos, 0))) if rhos else np.nan
    metrics = {**info, "pairs": len(phi), "entropy_mean": float(h.mean()),
               "entropy_median": float(np.median(h)), "effective_patches_mean": float(np.exp(h * np.log(256)).mean()),
               "border_credit": float(border.sum() / span.sum()), "border_lo": float(lo), "border_hi": float(hi),
               "border_area": float(ring.mean()), "explained_variation": float(explained),
               "half_credit_patches_median": float(np.median(half)),
               "positive_patch_fraction": float((phi > 0).mean()),
               "detector_seed_agreement": agreement}
    # One clustered bootstrap draw (G.ratio_ci's) is shared across all 256 patch estimates.
    unique, inv = np.unique(fid, return_inverse=True)
    sums = np.stack([flat[inv == i].sum(0) for i in range(len(unique))])
    spans = np.bincount(inv, weights=span, minlength=len(unique))
    draws = np.random.default_rng(0).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=G.BOOT)
    boot = draws @ sums / (draws @ spans)[:, None]
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    per = []
    for s in range(len(seeds)):
        kp = cell["eligible"][s]
        per.append(cell["raw_phi"][s, kp].reshape(kp.sum(), -1).sum(0) / cell["raw_span"][s, kp].sum()
                   if kp.any() else np.full(256, np.nan))
    rows = []
    for i in range(256):
        carries = evidence(mean[i], low[i], high[i], np.array(per)[:, i], reference)
        category = int(np.sign(mean[i] - reference)) if carries else 0
        rows.append({**info, "row": i // 16, "col": i % 16, "mean_share": float(mean[i]),
                     "relative_to_even": float(256 * mean[i]), "lo": float(low[i]), "hi": float(high[i]),
                     "evidence_category": category,
                     **{f"share_s{s}": float(v[i]) for s, v in zip(seeds, per)}})
    return metrics, rows


def separation(rows):
    by = {(r["run"], r["kind"], r["model"], r["foil"], r["game"], r["player"]): r for r in rows}
    out = []
    for kind, game, player in sorted({(r["kind"], r["game"], r["player"]) for r in rows if r["foil"] == "real"}):
        models = sorted({r["model"] for r in rows if r["kind"] == kind and r["foil"] == "real"})
        for a, b in itertools.combinations(models, 2):
            keys = [(run, kind, model, "real", game, player) for model in (a, b) for run in ("s0", "s2")]
            if not all(key in by for key in keys):
                continue
            for metric in (("share", "enrichment") if game == "class" else ("share",)):
                x0, x2, y0, y2 = [by[key][metric] for key in keys]
                floor_a, floor_b = abs(x0 - x2), abs(y0 - y2)
                difference = x0 - y0
                out.append({"kind": kind, "game": game, "player": player, "metric": metric,
                            "a": a, "b": b, "floor_a": floor_a, "floor_b": floor_b,
                            "difference_s0": difference, "difference_s2": x2 - y2,
                            "separated": bool(abs(difference) > max(floor_a, floor_b) and
                                              np.sign(difference) == np.sign(x2 - y2))})
    return out


GROUPS = {"diffusion": ("dif_unet", "dif_dit", "dif_pix"), "gan": ("gan_spadeg", "gan_unet", "gan_gat"),
          "pixel": PIXEL, "latent": ("dif_unet", "dif_dit", "gan_gat"),
          "shared_unet": ("gan_unet", "dif_pix"), "spade_unet": ("gan_spadeg", "gan_unet"),
          "shared_flux_decoder": FLUX, "overall": MODELS}


def metric_groups(metrics):
    out = []
    keys = ("kid", "miou", "soil", "crop", "weed", "accuracy")
    for run in sorted({r["run"] for r in metrics}):
        rows = {r["model"]: r for r in metrics if r["run"] == run and r["model"] != "real"}
        for group, members in GROUPS.items():
            for side, chosen in (("members", members), ("remaining", [m for m in rows if m not in members])):
                selected = [rows[m] for m in chosen if m in rows]
                if selected:
                    out.append({"run": run, "group": group, "side": side, "models": len(selected),
                                **{k: float(np.mean([r[k] for r in selected])) for k in keys
                                   if all(k in r for r in selected)}})
    return out


def groups(rows):
    out = []
    for kind, run, game, player in sorted({(r["kind"], r["run"], r["game"], r["player"]) for r in rows}):
        for group, members in GROUPS.items():
            selected = [r for r in rows if (r["kind"], r["run"], r["game"], r["player"], r["foil"]) ==
                        (kind, run, game, player, "real") and r["model"] in members]
            if selected:
                out.append({"kind": kind, "run": run, "game": game, "player": player, "group": group,
                            "models": len(selected), "share": float(np.mean([r["share"] for r in selected]))})
    means = []
    for key in sorted({(r["kind"], r["game"], r["player"], r["group"]) for r in out}):
        selected = [r for r in out if (r["kind"], r["game"], r["player"], r["group"]) == key]
        means.append(dict(zip(("kind", "game", "player", "group"), key), run="mean",
                          models=selected[0]["models"], share=float(np.mean([r["share"] for r in selected]))))
    return out + means


def correlations(shares, metrics, spatial, agreements):
    scores = {(r["run"], r["model"]): r for r in metrics if r["model"] != "real"}
    cues = {}
    for r in shares:
        if r["foil"] != "real":
            continue
        for measure in (("share", "enrichment") if r["game"] == "class" else ("share",)):
            key = (r["kind"], r["game"], r["player"], measure)
            cues.setdefault(key, {})[(r["run"], r["model"])] = r[measure]
    for r in spatial:
        for measure in ("entropy_mean", "border_credit", "explained_variation", "detector_seed_agreement"):
            cues.setdefault(("binary", "patch", measure, "value"), {})[(r["run"], r["model"])] = r[measure]
    # One value per generator: the same in the s0, s2 and mean analyses.
    for r in agreements:
        for run in ("s0", "s2"):
            cues.setdefault(("binary", "patch", "between_run_agreement", "value"), {})[(run, r["model"])] = \
                r["between_run_agreement"]
    # KID against the TSTR scores is the only linear association; every attribution cue, also
    # against KID, is ranked.
    cues[("metric", "metric", "kid", "value")] = {key: r["kid"] for key, r in scores.items() if "kid" in r}
    out = []
    for cue, values in sorted(cues.items()):
        for run in ("s0", "s2", "mean"):
            for outcome in ("kid", "miou", "soil", "crop", "weed"):
                if cue[2] == outcome and cue[0] == "metric":
                    continue
                models = sorted({key[1] for key in values})
                failed = FAILED_RANDOMISATION.get(cue[:2], set())
                x, y, used = [], [], []
                for model in models:
                    runs = ("s0", "s2") if run == "mean" else (run,)
                    keys = [(r, model) for r in runs if (r, model) not in failed]
                    if keys and all(k in values and k in scores and outcome in scores[k] for k in keys):
                        x.append(np.mean([values[k] for k in keys]))
                        y.append(np.mean([scores[k][outcome] for k in keys]))
                        used.append(model if len(keys) == len(runs) else f"{model}:{'+'.join(r for r, _ in keys)}")
                if len(x) >= 3:
                    method = "pearson" if cue[0] == "metric" else "spearman"
                    coefficient, p = (pearsonr(x, y) if method == "pearson" else spearmanr(x, y))
                    out.append(dict(zip(("kind", "game", "cue", "measure"), cue), run=run, outcome=outcome,
                                    method=method, n=len(x), models=";".join(used), coefficient=float(coefficient), p=float(p)))
    return out


def run(a):
    root = Path(a.output_root)
    shares, patch_rows, spatial, metrics, agreements = [], [], [], [], []
    patches = {}
    inputs = {}
    for run in a.runs:
        eval_root = root / "evaluation" / run
        kid_file = eval_root / "heldout_kid/metrics.json"
        kid = json.loads(kid_file.read_text())
        inputs[str(kid_file)] = digest(kid_file)
        by_model = {row["model"]: row for row in kid["rows"]}
        for model in a.models:
            arm = model if run == "s0" else model + "_s2"
            seg, det, joint = [], [], []
            for seed in a.detector_seeds:
                for kind, path, dest, key in (
                    ("segmenter", eval_root / arm / "segmenters" / f"s{seed}/test.json", seg, "best_val_real"),
                    ("binary", eval_root / arm / "discriminators" / f"A_whole_s{seed}/test.json", det, "lowest_val_loss"),
                    ("joint", eval_root / "joint" / f"A_whole_s{seed}/test.json", joint, "lowest_val_loss")):
                    inputs[str(path)] = digest(path)
                    dest.append(json.loads(path.read_text())[key])
            row = {"run": run, "model": model, "kid": by_model[model]["kid"],
                   "kid_lo": by_model[model]["lo"], "kid_hi": by_model[model]["hi"],
                   "accuracy": float(np.mean([v["acc"] for v in det])),
                   "joint_accuracy": float(np.mean([v["acc"] for v in joint])),
                   **{key: float(np.mean([v[key] for v in seg])) for key in ("miou", "soil", "crop", "weed")}}
            metrics.append(row)
            for kind in ("binary", "joint"):
                foils = ["real"] if kind == "binary" else ["real"] + list(a.models[a.models.index(model) + 1:])
                for foil in foils:
                    directory = root / "attribution" / run / kind / model / foil
                    info = {"run": run, "model": model, "kind": kind, "foil": foil}
                    for game in a.games:
                        if game == "patch" and kind == "joint":
                            continue
                        cell = load_cell(directory, a.detector_seeds, game)
                        for file in directory.glob(f"s*/{game}/*.npz"):
                            inputs[str(file)] = digest(file)
                        if game == "patch":
                            values, maps = patch_statistics(cell, info, a.detector_seeds)
                            spatial.append(values)
                            patch_rows += maps
                            patches[(run, model)] = cell
                        else:
                            shares += share_rows(cell, info, game, a.detector_seeds)
        real = []
        for seed in a.detector_seeds:
            path = root / "evaluation/s0/real/segmenters" / f"s{seed}/test.json"
            inputs[str(path)] = digest(path)
            real.append(json.loads(path.read_text())["best_val_real"])
        metrics.append({"run": run, "model": "real", **{key: float(np.mean([v[key] for v in real]))
                        for key in ("miou", "soil", "crop", "weed")}, **kid["reference"]})
    for model in a.models:
        if all((r, model) in patches for r in ("s0", "s2")):
            c0, c2 = patches[("s0", model)], patches[("s2", model)]
            names0 = {n: i for i, n in enumerate(c0["names"])}
            names2 = {n: i for i, n in enumerate(c2["names"])}
            names = sorted(names0.keys() & names2.keys())
            # Between-run agreement compares the signed detector-seed mean maps (all pairs, before span
            # filtering) of the same image.
            x = c0["raw_phi"].mean(0)[[names0[n] for n in names]]
            y = c2["raw_phi"].mean(0)[[names2[n] for n in names]]
            rho = S.spearman(x, y)
            agreements.append({"model": model, "pairs": len(names), "between_run_agreement": float(np.nanmedian(rho))})
    for model in [*a.models, "real"]:
        per_run = [r for r in metrics if r["model"] == model]
        if len(per_run) > 1:
            keys = ("kid", "miou", "soil", "crop", "weed", "accuracy", "joint_accuracy",
                    "between_splits", "within_heldout")
            metrics.append({"run": "mean", "model": model,
                            **{key: float(np.mean([r[key] for r in per_run])) for key in keys
                               if all(key in r for r in per_run)}})
    decoder = []
    for run in a.runs:
        for player in SG.PLAYERS:
            selected = [r for r in shares if (r["run"], r["kind"], r["game"], r["player"]) == (run, "joint", "scale", player)
                        and r["foil"] != "real"]
            within = [r["share"] for r in selected if r["model"] in FLUX and r["foil"] in FLUX]
            across = [r["share"] for r in selected if (r["model"] in FLUX) != (r["foil"] in FLUX)]
            if within and across:
                decoder.append({"run": run, "player": player, "within_shared_decoder": float(np.mean(within)),
                                "exactly_one_flux_decoder": float(np.mean(across)), "comparisons": len(across)})
    distances = []
    profiles = {(r["run"], r["model"]): {} for r in shares if r["kind"] == "binary" and r["game"] == "scale" and r["foil"] == "real"}
    for r in shares:
        if r["kind"] == "binary" and r["game"] == "scale" and r["foil"] == "real" and r["player"] in SG.PLAYERS:
            profiles[(r["run"], r["model"])][r["player"]] = r["share"]
    for (ka, x), (kb, y) in itertools.combinations(profiles.items(), 2):
        distances.append({"run_a": ka[0], "model_a": ka[1], "run_b": kb[0], "model_b": kb[1],
                          "half_l1": float(sum(abs(x[p] - y[p]) for p in SG.PLAYERS) / 2)})
    # Derived tables are rewritten on every run; completed.json records what they were computed from.
    output = root / "aggregate"
    for filename, values in (("metrics", metrics), ("shares", shares), ("patch_metrics", spatial),
                             ("patch_mean", patch_rows), ("agreement", agreements), ("groups", groups(shares)),
                             ("metric_groups", metric_groups(metrics)),
                             ("shared_decoder", decoder), ("separation", separation(shares)),
                             ("scale_distances", distances),
                             ("correlations", correlations(shares, metrics, spatial, agreements))):
        S.write_csv(output / f"{filename}.csv", values)
    write_json(output / "completed.json", {**base_identity(a), "inputs": inputs, "models": a.models, "runs": a.runs,
                                           "games": a.games, "seeds": a.detector_seeds,
                                           "exploratory": True, "multiple_testing_corrected": False})
