# Appendix

This folder holds the further results of the paper *Where GANs and Diffusion Models Leave Their Traces: An XAI Comparison on Synthetic Sugar-Beet Imagery*. Each section extends one part of the paper:

| Section | Paper | Content |
|---|---|---|
| [1. Validity checks](#1-validity-checks) | §3.2 | Procedures, thresholds and outcomes of the completeness, parameter-randomisation and shifted-grid patch-deletion checks |
| [2. Full scale profiles](#2-full-scale-profiles) | Tab. 4 | All twelve scale shares, for per-generator and joint detectors |
| [3. Shared FLUX.2 decoder](#3-shared-flux2-decoder) | §4.3 | The < 2 px share in every contrast and the profile of the direct Diff-FLUX–GAN-FLUX contrast |
| [4. Group means](#4-group-means) | §4.1 | KID, TSTR scores and detection accuracy per model family, output pathway and controlled pair |

All numbers come from the experiment reported in the paper. Generator, set and band names follow the paper; [`../readme.md`](../readme.md) maps them to the code's identifiers and gives the exact frequency intervals of the bands. s0 and s2 are the two training runs of each generator. The release's `summarize` stage computes the quantities of Sections 2–4 for a new run (`outputs/aggregate/shares.csv`, `shared_decoder.csv`, `metric_groups.csv`). The validity checks of Section 1 are not part of the code release.

Notation used throughout:

- A **share** is the sum of a group's contributions divided by the sum of the score differences f(r) − f(x), over the pairs whose score difference exceeds 1 logit, after averaging the three detector seeds per pair (§3.2).
- `*` marks a group that **carries exploratory evidence** (§3.2): its 95 % bootstrap interval over the 12 test-set UAV images (2,000 draws) excludes 0, and all three detector seeds agree in direction.
- `†` marks a game that failed parameter randomisation (Section 1.2). Its values are descriptive and carry no evidence flags.

Files: `readme.md` (this page) and `scale_shares.csv` (Sections 2 and 3, with intervals and per-seed shares).

## 1. Validity checks

All checks ran on the detectors and test-set pairs that the paper explains. Per-generator detectors: 6 generators × 2 runs × 3 detector seeds = 36, each on 808 pairs. Joint detectors: 2 runs × 3 detector seeds = 6, each on 21 contrasts (6 against photographs, 15 between generators) × 808 pairs.

### 1.1 Completeness

**Requirement**, for every pair, game and detector:

- the coalition of all groups reproduces the render and the empty coalition the reference, byte for byte, so the game spans exactly f(r) − f(x);
- the contributions sum to that difference, |Σ_g φ_g − (f(r) − f(x))|, to floating-point precision (the games' self-tests use a tolerance of 10⁻⁶ logits).

**Outcome:** met in every pair.

| Game | Detectors | Pair evaluations | Byte-exact end coalitions | Largest efficiency error (logits) |
|---|---|---:|---:|---:|
| Class | per-generator | 29,088 | 100 % | 2.8 × 10⁻¹⁴ |
| Scale | per-generator | 29,088 | 100 % | 7.1 × 10⁻¹⁴ |
| Class and scale | joint | 101,808 per game | 100 % | 5.7 × 10⁻¹⁴ |
| Patch | per-generator | 29,088 | 100 % | 0 |

### 1.2 Parameter randomisation

**Class and scale games** (per-generator and joint detectors):

1. Randomise detector seed 0: re-initialise every stage (fc, layer4, layer3, layer2, layer1, stem) and re-estimate the BatchNorm statistics on 64 test-set quadrants (for the joint detector, on all seven sources of these quadrants).
2. Play the game on 64 fixed test-set pairs with the three trained detector seeds and with the randomised detector, without the span filter.
3. A detector's profile is the mean over pairs of φ_g / Σ_h |φ_h|.
4. **Pass** if ½ L1(trained seed 0, randomised) is larger than the largest ½ L1 between two trained seeds.

The scale check uses the seven-group game of the unions: colour, > 64 px and the five octaves. The twelve-group Owen game refines that game, since the two halves of an octave sum to the octave's value. The joint detector is checked in all 21 contrasts of each run.

**Patch game:** the same randomised detector on 16 test-set pairs. Maps are compared on their positive part, normalised to sum 1, by Spearman's ρ over the 256 patches. **Pass** if the median ρ(trained seed 0, randomised) is ≤ 0.5.

**Outcome:**

| Game | Detector | Passed | ½ L1, trained vs randomised | Largest ½ L1 between trained seeds |
|---|---|---:|---:|---:|
| Class | per-generator | 12 / 12 | 0.37–0.59 | 0.004–0.054 |
| Scale | per-generator | 11 / 12 | 0.30–0.51 | 0.046–0.645 |
| Class | joint | 42 / 42 | 0.12–0.75 | 0.003–0.056 |
| Scale | joint | 42 / 42 | 0.25–0.66 | 0.051–0.285 |
| Patch | per-generator | 12 / 12 | median ρ −0.04 to +0.04 | – |

The one failure is GAN-FLUX s2's per-generator scale game: its randomised profile lies 0.346 from the trained one, whereas two of its trained seeds lie 0.645 apart. Its scale values are therefore descriptive (Tab. 4, †; Section 2), and in the per-generator scale-cue correlations of Tab. 5 GAN-FLUX contributes s0 only, for both cue and outcome. Per generator run, the values are in Section 1.4.

### 1.3 Shifted-grid patch deletion

**Procedure**, for every per-generator detector and test-set pair:

- **Ranking:** the 256 patches of 32 × 32 px are ranked by the pair's patch contributions, largest first.
- **Deletion and insertion:** deletion replaces the render's patches by the photograph's in that order, 16 patches per step; insertion pastes the render's patches into the photograph in the same order.
- **Curves:** each curve has 17 points and is normalised to (f − f(x)) / (f(r) − f(x)). Pairs with f(r) − f(x) ≤ 1 logit are left out, and areas use the trapezoid rule.
- **Gain:** for deletion, the mean area of three random orders minus the ranked order's area; for insertion, the ranked area minus the random one.
- **Shifted grid:** the 32 px patches move by 16 px in x and y, wrapping around the image border. Each shifted patch is ranked by the mean contribution of the four patches it overlaps, so these patches do not coincide with the game's players. The same test also runs on the game's own grid.
- **Test**, per generator run and grid:
  - the gains are averaged over the three detector seeds per pair and then over pairs;
  - the mean is tested with an exact two-sided sign-flip test over the totals of the 12 test-set UAV images (4,096 sign patterns, smallest p = 2 / 4,096 ≈ 0.0005);
  - Benjamini–Hochberg corrects over the 24 rows (12 generator runs × 2 grids), separately for deletion and insertion.

**Pass** if the deletion and insertion gains are both > 0 with q < 0.05, on the shifted grid and on the game's own grid.

**Outcome:** passed in all 12 generator runs, every q = 0.0005. Deletion gains are 0.14–0.51 on the shifted grid and 0.22–0.95 on the game's own grid; insertion gains are 0.16–0.45 and 0.18–0.85.

The patch maps were also required to be stable across detector seeds. Per image, Spearman's ρ between two seeds' maps had to exceed ρ with another image's map, with the UAV-image bootstrap interval of the difference above 0. All 12 passed: ρ is 0.24–0.79 for the same image and −0.001 to 0.059 for another image.

### 1.4 Per generator run

Per-generator detectors. Randomisation columns give ½ L1(trained, randomised) / largest ½ L1 between trained seeds. Deletion and insertion columns give the gains.

| Generator | Run | Class randomisation | Scale randomisation | Patch randomisation, median ρ | Shifted grid, deletion | Shifted grid, insertion | Own grid, deletion | Own grid, insertion |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Diff-SD | s0 | .526 / .004 | .509 / .111 | −.007 | .195 | .161 | .220 | .176 |
| Diff-SD | s2 | .499 / .007 | .506 / .112 | −.037 | .202 | .163 | .227 | .194 |
| Diff-FLUX | s0 | .472 / .012 | .454 / .067 | −.013 | .165 | .184 | .297 | .251 |
| Diff-FLUX | s2 | .451 / .036 | .439 / .061 | +.037 | .143 | .164 | .244 | .209 |
| GAN-FLUX | s0 | .467 / .054 | .447 / .395 | −.017 | .243 | .186 | .361 | .326 |
| GAN-FLUX | s2 | .387 / .032 | **.346 / .645 (fails)** | +.019 | .304 | .295 | .516 | .548 |
| Diff-Pix | s0 | .370 / .029 | .295 / .083 | +.023 | .319 | .414 | .660 | .544 |
| Diff-Pix | s2 | .433 / .024 | .323 / .079 | −.016 | .374 | .417 | .683 | .678 |
| GAN-UNet | s0 | .452 / .005 | .421 / .046 | +.018 | .512 | .449 | .951 | .850 |
| GAN-UNet | s2 | .468 / .034 | .358 / .218 | +.031 | .309 | .346 | .669 | .498 |
| GAN-SPADE | s0 | .592 / .015 | .433 / .088 | +.017 | .208 | .245 | .252 | .323 |
| GAN-SPADE | s2 | .530 / .021 | .438 / .116 | +.004 | .171 | .198 | .223 | .217 |

## 2. Full scale profiles

These are the scale shares of all twelve groups against paired photographs. Tab. 4 of the paper shows six of these columns. The "16–64 (sum)" column adds the four bands from 48–64 px to 16–24 px. Its evidence flag comes from its own interval, which exists for the joint detector only. "Overall mean" weights runs and generators equally, as in Tab. 4; for the per-generator detectors it includes GAN-FLUX s2's descriptive values.

### 2.1 Per-generator detectors

| Generator | Run | Colour | > 64 | 48–64 | 32–48 | 24–32 | 16–24 | 12–16 | 8–12 | 6–8 | 4–6 | 2–4 | < 2 | 16–64 (sum) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Diff-SD | s0 | .357* | .088* | .002 | .003* | .000 | −.003 | .000 | .023* | .083* | .317* | .114* | .015* | .002 |
| Diff-SD | s2 | .356* | .079* | −.002 | −.002 | −.003 | −.003 | .002 | .020 | .079* | .326* | .134* | .015* | −.010 |
| Diff-FLUX | s0 | .014* | −.005 | −.002* | −.003* | −.002 | .000 | .003 | .007* | .009 | .006 | .382* | .590* | −.007 |
| Diff-FLUX | s2 | .010 | .003 | −.000 | .000 | .002* | .007* | .009* | .014* | .010* | .026* | .434* | .485* | .008 |
| GAN-FLUX | s0 | .043* | .016* | .001 | .002 | .002 | .007 | .056* | .038* | .059* | .130* | .499* | .146* | .012 |
| GAN-FLUX† | s2 | .029 | .024 | .008 | .010 | .011 | .047 | .063 | .175 | .126 | .154 | .297 | .056 | .077 |
| Diff-Pix | s0 | .343* | .116* | .014* | .042* | .040* | .062* | .051* | .077* | .066* | .027 | .142* | .021* | .157 |
| Diff-Pix | s2 | .073 | −.033 | .007* | .035* | .055* | .117* | .106* | .187* | .116* | .042* | .244* | .050* | .215 |
| GAN-UNet | s0 | .004* | .040* | .015* | .031* | .040* | .098* | .216* | .094* | .133* | .178* | .142* | .008* | .184 |
| GAN-UNet | s2 | .090* | .104* | .047* | .074* | .097* | .164* | .078* | .089* | .065* | .043* | .157* | −.008 | .382 |
| GAN-SPADE | s0 | .213* | .097 | .053* | .059* | .041* | .033* | .021* | .062* | .067* | .159* | .180* | .016* | .186 |
| GAN-SPADE | s2 | .305* | .053 | .017* | .027* | .020* | .018* | .001 | −.016 | .057* | .323* | .191* | .004* | .082 |
| Overall mean† | s0, s2 | .153 | .049 | .013 | .023 | .025 | .045 | .051 | .064 | .072 | .144 | .243 | .116 | .107 |

### 2.2 Joint detector, generator against photograph

The score is the generator's logit minus the photograph logit. The joint detector's scale game passed randomisation in all 42 contrasts (21 per run), so no row is descriptive.

| Generator | Run | Colour | > 64 | 48–64 | 32–48 | 24–32 | 16–24 | 12–16 | 8–12 | 6–8 | 4–6 | 2–4 | < 2 | 16–64 (sum) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Diff-SD | s0 | .383* | .079* | .019* | .038* | .056* | .120* | .026* | .022* | .029* | .105* | .104* | .019* | .233* |
| Diff-SD | s2 | .262* | .070* | .020* | .042* | .048* | .123* | .041* | .042* | .049* | .135* | .159* | .006 | .234* |
| Diff-FLUX | s0 | .127* | .006 | −.004* | −.000 | .013* | .060* | .026* | .061* | .050* | −.009 | .343* | .328* | .068* |
| Diff-FLUX | s2 | .071* | .012* | .003* | .010* | .018* | .070* | .028* | .062* | .069* | .053* | .251* | .354* | .101* |
| GAN-FLUX | s0 | .119* | .022* | .006* | .009 | .028* | .089* | .053* | .075* | .073* | .060* | .288* | .179* | .132* |
| GAN-FLUX | s2 | .042* | .039* | .014* | .030* | .035* | .100* | .053* | .118* | .110* | .072* | .178* | .209* | .179* |
| Diff-Pix | s0 | .214* | .119* | .032* | .077* | .084* | .153* | .051* | .051* | .047* | .059* | .105* | .009 | .346* |
| Diff-Pix | s2 | .059* | .035* | .024* | .064* | .074* | .150* | .081* | .123* | .087* | .065* | .202* | .038* | .311* |
| GAN-UNet | s0 | .039* | .049* | .018* | .038* | .054* | .113* | .214* | .088* | .118* | .127* | .134* | .009* | .223* |
| GAN-UNet | s2 | .066* | .079* | .040* | .077* | .084* | .131* | .062* | .088* | .092* | .083* | .186* | .012 | .332* |
| GAN-SPADE | s0 | .151* | .151* | .053* | .059* | .075* | .130* | .036* | .023* | .032* | .085* | .197* | .009 | .317* |
| GAN-SPADE | s2 | .297* | .095* | .035* | .053* | .064* | .159* | .053* | .048* | .036* | .037 | .192* | −.069* | .311* |
| Overall mean | s0, s2 | .152 | .063 | .022 | .041 | .053 | .117 | .060 | .067 | .066 | .073 | .195 | .092 | .232 |

### 2.3 `scale_shares.csv`

The file has one row per run, detector, contrast and group. It includes the 15 contrasts between generators of Section 3.

| Column | Content |
|---|---|
| `run` | `s0` or `s2` |
| `detector` | `per-generator` or `joint` |
| `generator`, `reference` | the contrast: a generator against `photograph` or against another generator's render of the same mask. A share between two generators does not depend on which of the two is named first. |
| `player`, `wavelength_px` | the group's identifier (see [`../readme.md`](../readme.md)) and its wavelength range in pixels. `b1+b2` (16–64 px, the sum of the four bands) has rows for the joint detector only. |
| `share`, `ci_lo`, `ci_hi` | the share and its 95 % UAV-image bootstrap interval |
| `share_seed0`, `share_seed1`, `share_seed2` | the share of each detector seed alone |
| `evidence` | `True` if the group carries exploratory evidence; empty where randomisation failed |
| `randomisation_passed` | the outcome of Section 1.2 for that game |

## 3. Shared FLUX.2 decoder

Diff-FLUX and GAN-FLUX both decode through the frozen FLUX.2 decoder. The comparison uses the joint detector's scale game. The score of a contrast between two generators is the difference of their two logits, and the reference is the other generator's render of the same mask.

### 3.1 The < 2 px share in every contrast

The table gives the share with its 95 % interval. The second column counts the FLUX.2 generators among the two images compared.

| Contrast | FLUX.2 generators | s0 | s2 |
|---|---:|---:|---:|
| Diff-FLUX vs photograph | 1 | .328 [.306, .350]* | .354 [.318, .391]* |
| GAN-FLUX vs photograph | 1 | .179 [.138, .216]* | .209 [.186, .234]* |
| **Diff-FLUX vs GAN-FLUX** | **2** | **.027 [.016, .039]*** | **.010 [.003, .019]*** |
| Diff-SD vs Diff-FLUX | 1 | .095 [.070, .125]* | .111 [.079, .155]* |
| Diff-SD vs GAN-FLUX | 1 | .040 [.024, .055]* | .061 [.041, .083]* |
| Diff-FLUX vs Diff-Pix | 1 | .312 [.304, .320]* | .342 [.308, .380]* |
| Diff-FLUX vs GAN-UNet | 1 | .235 [.223, .248]* | .166 [.136, .205]* |
| Diff-FLUX vs GAN-SPADE | 1 | .223 [.199, .243]* | .125 [.092, .165]* |
| Diff-Pix vs GAN-FLUX | 1 | .184 [.154, .212]* | .257 [.233, .289]* |
| GAN-UNet vs GAN-FLUX | 1 | .082 [.061, .102]* | .073 [.057, .096]* |
| GAN-SPADE vs GAN-FLUX | 1 | .116 [.099, .131]* | .069 [.061, .078]* |
| Diff-SD vs Diff-Pix | 0 | .042 [.028, .058] | .065 [.054, .077]* |
| Diff-SD vs GAN-UNet | 0 | −.008 [−.015, −.001] | −.017 [−.021, −.013]* |
| Diff-SD vs GAN-SPADE | 0 | .004 [−.016, .029] | −.003 [−.017, .013] |
| Diff-Pix vs GAN-UNet | 0 | .016 [.014, .017]* | .043 [.032, .055]* |
| Diff-Pix vs GAN-SPADE | 0 | −.000 [−.007, .008] | .065 [.050, .079]* |
| GAN-SPADE vs GAN-UNet | 0 | −.008 [−.013, −.003]* | .029 [.022, .035]* |

In both runs, the direct contrast of the two FLUX.2 generators has a smaller < 2 px share (.027 in s0, .010 in s2) than each of the eight contrasts that contain exactly one FLUX.2 generator (.040–.312 in s0, .061–.342 in s2; means .161 and .151). It is also smaller than either FLUX.2 generator's contrast against photographs (.179–.354). The six contrasts without a FLUX.2 generator have shares from −.017 to .065.

### 3.2 Profile of the direct contrast

The direct contrast's twelve shares, next to the mean over the eight contrasts with exactly one FLUX.2 generator. `*` applies to the direct contrast; the means have no interval.

| Band (px) | s0, direct | s0, exactly one FLUX.2 (mean of 8) | s2, direct | s2, exactly one FLUX.2 (mean of 8) |
|---|---:|---:|---:|---:|
| Colour | .047* | .074 | .036* | .073 |
| > 64 | .051* | .040 | .055* | .042 |
| 48–64 | .018* | .015 | .024* | .017 |
| 32–48 | .025* | .029 | .044* | .035 |
| 24–32 | .036* | .032 | .051* | .037 |
| 16–24 | .061* | .044 | .102* | .060 |
| 12–16 | .131* | .057 | .090* | .039 |
| 8–12 | .119* | .066 | .201* | .085 |
| 6–8 | .127* | .093 | .136* | .112 |
| 4–6 | .171* | .131 | .119* | .149 |
| 2–4 | .188* | .258 | .133* | .201 |
| < 2 | .027* | .161 | .010* | .151 |
| 16–64 (sum) | .139* | .120 | .220* | .149 |

## 4. Group means

The groups are those of §4.1: model family, output pathway, and each controlled pair against the remaining four generators.

### 4.1 Means over both runs

Each generator's value is first averaged over s0 and s2 (Tab. 3). A group's value is then the unweighted mean over its generators. KID is ×10³; IoUs and detection accuracy are percentages.

| Group | Generators | KID ×10³ ↓ | mIoU ↑ | Weed IoU ↑ | Crop IoU ↑ | Soil IoU ↑ | Detected (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GAN (GAN-SPADE, GAN-UNet, GAN-FLUX) | 3 | 15.06 | 86.41 | 64.92 | 94.97 | 99.35 | 99.92 |
| Diffusion (Diff-SD, Diff-FLUX, Diff-Pix) | 3 | 11.78 | 82.87 | 55.11 | 94.30 | 99.18 | 99.73 |
| Pixel output (Diff-Pix, GAN-UNet, GAN-SPADE) | 3 | 14.21 | 85.75 | 62.97 | 94.94 | 99.35 | 99.66 |
| Latent output (Diff-SD, Diff-FLUX, GAN-FLUX) | 3 | 12.64 | 83.53 | 57.06 | 94.34 | 99.18 | 100.00 |
| Same network: GAN-UNet, Diff-Pix | 2 | 5.99 | 85.82 | 62.89 | 95.20 | 99.36 | 99.49 |
| Remaining four | 4 | 17.13 | 84.05 | 58.58 | 94.35 | 99.22 | 100.00 |
| Different generator networks: GAN-SPADE, GAN-UNet | 2 | 18.93 | 86.82 | 66.10 | 94.98 | 99.38 | 99.89 |
| Remaining four | 4 | 10.67 | 83.55 | 56.97 | 94.47 | 99.21 | 99.80 |
| Same decoder: Diff-FLUX, GAN-FLUX | 2 | 6.18 | 85.69 | 62.81 | 94.98 | 99.28 | 100.00 |
| Remaining four | 4 | 17.04 | 84.11 | 58.62 | 94.47 | 99.26 | 99.74 |

### 4.2 Per run

Differences of group means (group minus comparison), computed separately for each run.

| Group − comparison | KID s0 | KID s2 | mIoU s0 | mIoU s2 | Weed IoU s0 | Weed IoU s2 |
|---|---:|---:|---:|---:|---:|---:|
| GAN − diffusion | +2.86 | +3.69 | +4.02 | +3.07 | +11.18 | +8.43 |
| Pixel − latent output | +2.00 | +1.14 | +2.37 | +2.08 | +6.34 | +5.46 |
| GAN-UNet, Diff-Pix − remaining four | −11.79 | −10.49 | +1.98 | +1.55 | +5.03 | +3.59 |
| GAN-SPADE, GAN-UNet − remaining four | +8.46 | +8.06 | +3.41 | +3.13 | +9.47 | +8.77 |
| Diff-FLUX, GAN-FLUX − remaining four | −11.70 | −10.03 | +1.75 | +1.41 | +4.70 | +3.68 |

Every difference has the same sign in s0 and s2.
