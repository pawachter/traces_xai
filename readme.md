# traces_xai

Code for **Where GANs and Diffusion Models Leave Their Traces: An XAI Comparison on Synthetic Sugar-Beet Imagery**, by Paul Wachter, Lukas Niehaus and Julius Schöning.

This repository provides the six mask-conditioned generators, checkpoint selection, synthetic dataset generation, held-out realism and segmentation evaluation, binary and joint provenance detectors, and contrastive attribution. The same implementations serve both generator training runs. The release contains code, recipes and split manifests. Computed artifacts are written when you run the workflow.

For convenience, the following mapping makes the work easy to understand and follow. Commands, configs and output directories use the identifiers in the second column.

| Paper name | Identifier |
|---|---|
| Diff-SD | `dif_unet` |
| Diff-FLUX | `dif_dit` |
| Diff-Pix | `dif_pix` |
| GAN-SPADE | `gan_spadeg` |
| GAN-UNet | `gan_unet` |
| GAN-FLUX | `gan_gat` |

| Paper set | Identifier | Unique 512 × 512 quadrants | Role |
|---|---|---:|---|
| Training | `train_1` | 1,455 | Generator and adherence-critic training |
| Validation | `train_2` | 364 | Generator checkpoint selection |
| Selection | `val_2` | 202 | Detector and segmenter checkpoint selection |
| Test | `val_1` | 808 | Final evaluation and attribution |

The two generator runs are `s0` and `s2`, with training seeds 0 and 2. Detector and segmenter seeds are independently 0, 1 and 2. A rendered quadrant uses sampling seed 0 by default in both generator runs.

## Install

Use Linux x86_64, Python 3.11, and an NVIDIA driver compatible with CUDA 12.4. The environment is pinned from Python 3.11.13. Run these commands from the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-deps .
.venv/bin/python scripts/reproduce.py --help
```

`genai_models` and `traces_xai` are installed together. The lock includes the complete runtime dependency closure, including SciPy, LPIPS and torch-fidelity. No plotting or report library is required. Build dependencies are pinned in `pyproject.toml`.

The default training recipes use one 80 GB GPU for each GAN and pixel diffusion model, two GPUs with distributed data parallelism for latent U-Net diffusion, and four with fully sharded data parallelism for latent transformer diffusion. Plan for at least 128 GB host RAM and roughly 1–2 TB of working storage for the complete workflow; retained candidate renders and snapshots determine the actual storage requirement. Smaller execution budgets reduce development costs. The runner launches distributed processes through `python -m torch.distributed.run`.

## Acquire data and pretrained weights

```bash
.venv/bin/python scripts/reproduce.py download
.venv/bin/python scripts/reproduce.py prepare
```

`download` fetches [PhenoBench v1.1.0](https://phenobench.org/dataset.html), verifies the archive MD5 `5168bba762053725890478432cdbdb1d`, and extracts it under `data/PhenoBench/`. Preparation reconstructs the unique quadrants from overlapping 1024-pixel tiles and requires the result and the deterministic split draw to equal the supplied manifests. Semantic labels are remapped to soil 0, crop 1 and weed 2. Component areas are computed separately for each split, so components crossing a split boundary cannot transfer information into generator training.

Pretrained assets are downloaded before computation:

| Asset | Pinned identity |
|---|---|
| Stable Diffusion 1.5 U-Net, VAE, tokenizer, scheduler and CLIP text encoder | `stable-diffusion-v1-5/stable-diffusion-v1-5`, revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |
| FLUX.2 klein 4B Base transformer, VAE, tokenizer, scheduler and Qwen3 text encoder | `black-forest-labs/FLUX.2-klein-base-4B`, revision `a3b4f4849157f664bdbc776fd7453c2783562f4d` |
| Selection Inception-v3 | `inception_v3_google-0cc3c7bd.pth` |
| LPIPS AlexNet backbone | `alexnet-owt-7be5be79.pth` |
| Adherence critic and TSTR encoder | `resnet50-11ad3fa6.pth` |
| Held-out TF-FID Inception-v3 | `weights-inception-2015-12-05-6726825d.pth` |

Complete expected SHA-256 digests are pinned in the acquisition code, verified on download and reuse, and recorded locally in `data/assets.json`. LPIPS linear heads come with the pinned LPIPS package. Caches are under `data/hf_cache/` and `data/torch_cache/`. Preparation also writes remapped quadrant images, masks, component indices and the four FLUX caption embeddings. Subsequent stages use local pretrained assets.

PhenoBench's train and validation images cover distinct crop rows. Their 21 and 12 UAV-image groups, respectively, remain distinct. Quadrant-level subdivisions of each source split follow the supplied manifests. Every generator crop is restricted to `train_1`, including every quadrant touched by a crop that crosses a quadrant boundary. Detector and TSTR training use `train_1 ∪ train_2`; held-out KID uses `val_2 ∪ val_1`.

## Run the workflow

```bash
.venv/bin/python scripts/reproduce.py critic
.venv/bin/python scripts/reproduce.py train
.venv/bin/python scripts/reproduce.py select
.venv/bin/python scripts/reproduce.py generate
.venv/bin/python scripts/reproduce.py evaluate
.venv/bin/python scripts/reproduce.py attribute
.venv/bin/python scripts/reproduce.py summarize
```

`all` performs `download`, `prepare`, `critic`, `train`, `select`, `generate`, `evaluate`, `attribute` and `summarize` in that order. Models and generator runs can be selected with `--models` and `--runs`. Keep the same selections and roots across dependent stages; a joint detector requires the renders of all six generators for its run. Attribution uses every selected generator against photographs and all unordered pairs among the selected generators.

```bash
.venv/bin/python scripts/reproduce.py all --dry-run
.venv/bin/python scripts/reproduce.py train --models gan_unet --runs s0
.venv/bin/python scripts/reproduce.py generate --models gan_unet --runs s0
.venv/bin/python scripts/reproduce.py attribute --models gan_unet --runs s0 --games class scale patch
```

Dry runs print the concrete task arguments without importing model libraries, loading checkpoints, creating caches or writing computational outputs. All stages accept `--data-root` and `--output-root`; defaults are `data/` and `outputs/` relative to this repository. Use the same options when continuing a workflow. Training overrides use existing config keys, for example `--set optim.lr_g=0.0001`. GPU-count overrides for distributed generators require matching per-GPU batch size and accumulation so the configured global batch stays correct.

For development execution only, `--limit N` chooses up to N quadrants per split, stratified by date. `--train-steps`, `--critic-steps`, `--epochs` and `--detector-seeds` can shorten computation; limited detector/segmenter runs cap their batch sizes to the available development sample count. The published budgets and all three evaluation seeds are the defaults. Such shortened runs are execution exercises and do not reproduce the experiment. Evidence flags require all three detector seeds, and insufficient score spans produce missing summary values.

### Supplied checkpoints and datasets

**Checkpoint and generated-dataset download location: TO BE ADDED BY THE AUTHORS.**

Two archives hold the selected checkpoints and the rendered datasets of both generator runs, named after the paper's generators. `traces_xai_checkpoints.zip` contains one checkpoint per generator and run. Each GAN checkpoint comes with a JSON file, `{"weights": "raw"}` or `{"weights": "ema"}`, recording the generator weights its selection chose; `SHA256SUMS` lists the checkpoint digests:

```text
traces_xai_checkpoints/
  s0/Diff-SD.pt  s0/Diff-FLUX.pt  s0/Diff-Pix.pt
  s0/GAN-SPADE.pt  s0/GAN-SPADE.json
  s0/GAN-UNet.pt   s0/GAN-UNet.json
  s0/GAN-FLUX.pt   s0/GAN-FLUX.json
  s2/...           (the same names)
  SHA256SUMS
```

Extract the archive outside the repository and pass its folder:

```bash
.venv/bin/python scripts/reproduce.py download
.venv/bin/python scripts/reproduce.py prepare
.venv/bin/python scripts/reproduce.py generate --checkpoints /path/to/traces_xai_checkpoints
.venv/bin/python scripts/reproduce.py evaluate
.venv/bin/python scripts/reproduce.py attribute
.venv/bin/python scripts/reproduce.py summarize
```

The path option also works with `select` to register supplied settings. In `all --checkpoints <folder>`, generator training is skipped. Supplied generation uses the sampler settings below; the GANs use the weights in their JSON file, the diffusion models their EMA weights.

`traces_xai_datasets.zip` contains the renders of every shared mask, one dataset per generator and run, split like PhenoBench into `train` (`train_1 ∪ train_2`, 1,819 quadrants from PhenoBench's training images) and `val` (`val_2 ∪ val_1`, 1,010 quadrants from its validation images):

```text
traces_xai_datasets/
  s0/<generator>/train/images/*.png      renders, 512 × 512 RGB
  s0/<generator>/train/semantics/*.png   conditioning masks: 0 soil, 1 crop, 2 weed
  s0/<generator>/val/images/*.png
  s0/<generator>/val/semantics/*.png
  s0/<generator>/manifest.json           checkpoint and its SHA-256, sampler settings, per-quadrant split, UAV image and sampling seed
  s2/...
```

A file name is the name of the first PhenoBench tile containing the quadrant, with the quadrant's position in that tile appended (`_q0` top left, `_q1` top right, `_q2` bottom left, `_q3` bottom right).

## Architectures, training and sampling

All generators take a soil/crop/weed mask and acquisition-date growth stage, and render native-resolution 512 × 512 RGB. `configs/` contains the numerical recipes and their inheritance. Architectures and checkpoint state names are preserved in the installed generator package.

The three GANs use a class-balanced OASIS per-pixel discriminator, size/contact loss weights, LabelMix weight 5, and translation-only adaptive augmentation with target 0.6 and maximum probability 0.6. Adam uses generator/discriminator learning rates 0.0001/0.0004, betas (0, 0.999), batch 16 and EMA 0.9999. The discriminator step reuses the generator forward pass and noise. The SPADE network uses GroupNorm, bilinear upsampling and per-pixel noise; its final modulated residual block is at 256 pixels. The pixel U-Net uses AdaGN, spectral normalisation, reflection padding and per-layer noise. The transformer GAN uses a 12-block, width-768 GAT-B/2 network, writes FLUX.2 latent tokens and adds a latent PatchGAN with weight 1. Its pixel discriminator sees the frozen decoder's photograph reconstructions.

Latent U-Net diffusion fully fine-tunes SD1.5, concatenating a five-channel conditioning stack and modulating GroupNorm layers. It predicts noise with min-SNR gamma 5. Latent transformer diffusion fully fine-tunes FLUX.2 klein 4B Base, adding zero-initialised mask-token input columns and predicting rectified flow. Both use global batch 32, AdamW with weight decay 0.01, pretrained learning rates 0.00002 and 0.00001 respectively, new-parameter learning rate 0.0001, 1,000 warm-up steps, gradient clipping 1, EMA 0.999 and independent 0.1 caption/mask dropout. Weed loss weights are multiplied by 8, component size and the weed–crop contact factor, with each image's weights normalised.

Pixel diffusion uses the shared U-Net blocks and widths as an EDM-preconditioned clean-image predictor: nine input planes, a linear output, zero-initialised final convolutions, no spectral normalisation or injected noise maps, and dropout 0.1 at resolutions up to 16 pixels. The loss uses the shared weed/size/contact weight map and divides squared prediction error by `max(s, 0.05)^2`. Noise levels use time shift 5.89; EDM `sigma_data` is 0.427. Training uses batch 16, AdamW learning rate 0.0001, betas (0.9, 0.999), weight decay 0.01, 1,000 warm-up steps, clipping 1 and EMA 0.9999. Mask and growth-stage planes each have dropout probability 0.1.

| Identifier | s0 schedule | s2 schedule |
|---|---|---|
| `dif_unet` | 90,000 steps, continued to 120,000 | 100,000 steps |
| `dif_dit` | 60,000 steps | 20,000 steps |
| `dif_pix` | 200,000 steps | 200,000 steps |
| `gan_spadeg` | 150,000 iterations | 85,000 iterations |
| `gan_unet` | 150,000 iterations, continued to 200,000 | 165,000 iterations |
| `gan_gat` | 150,000 iterations | 125,000 iterations |

Continuation keeps the optimizer state and pools all snapshots in the same run directory. Inference snapshots are retained every 5,000 iterations/steps. The latent U-Net uses DPM-Solver++ multistep with 40 steps, fp16 rendering and default text/mask guidance 1/2. The latent transformer uses Euler with 40 steps, bf16 rendering, fp32 VAE and default guidance 1/1. Pixel diffusion uses Heun on the EDM grid with 32 steps (63 network evaluations), rho 7, sigma maximum 640, minimum 0.002 and mask guidance 1.5. GAN sampling is a single generator draw. Applicable EMA GAN weights have spectral-normalisation vectors recalculated with 500 power iterations.

The shared generation seed is converted into a stable quadrant-specific seed using the existing name-based hash. Each mask is rendered once per selected generator run as lossless 8-bit RGB PNG. Matching conditioning masks and machine-readable sampler/seed/checkpoint manifests accompany the images.

### Selection

The real-image adherence critic is DeepLabV3+ with an ImageNet ResNet-50 encoder, trained only on `train_1` for 7,000 steps with batch 8. It uses AdamW learning rate 0.0001, weight decay 0.0001, 500 warm-up steps, cosine decay, class-weighted cross entropy, gradient clipping 5, uniform crops, flips, rotations and colour jitter. Its images are upsampled by two before segmentation and logits returned to native size. The final critic is used; `train_2` does not select it.

Each generator candidate renders `train_2` and a fixed, date-stratified probe of up to 100 `train_1` masks. GANs compare both raw and EMA snapshots. Candidate gates are:

| Gate | Threshold |
|---|---|
| Adherence | For every date, critic weed/crop IoU at least 0.85/0.90 times the corresponding photograph IoU |
| Colour | Every class/date mean HSV saturation within 0.10 of photographs |
| Collapse | Minimum LPIPS between different masks in a fixed 24-quadrant strip at least 0.01 |
| Memorisation | Median paired render–photograph LPIPS on the training probe minus the selection probe at least −0.05 |
| GAN training health | Within ±2,500 iterations: mean discriminator loss below 1.5, mean absolute logit at least 1, absolute mean real-sign statistic below 0.95 |
| Pixel diffusion colour means | Absolute per-channel class/date deviation at most 0.05 soil, 0.05 crop, 0.10 weed |
| Pixel diffusion colour standard deviations | Relative per-channel class/date deviation at most 0.16 soil, 0.15 crop, 0.24 weed |
| Pixel diffusion fine band | Every date's mean absolute grayscale Laplacian divided by its photograph reference in [0.9, 1.1] |

Selection KID uses torchvision Inception-v3, averages date-wise KID and is distinct from held-out KID below. Its estimator uses 100 subsets of up to 100 quadrants per date. The selection noise floor is the mean absolute date-wise KID difference between render seeds 0 and 1 at the passing leader. Select the earliest passing snapshot within that floor of the passing leader; ties at one step use lower KID.

For s0 latent diffusion, compare snapshots initially at text/mask guidance 6/4 or 4/4 respectively, search text `{1, 2, 4, 6}` × mask `{1, 1.5, 2, 2.5, 4}` at the pick, and, if the winning guidance differs from the starting one, repeat candidate selection and the grid once at the winning guidance. Guidance ties within the floor favour critic weed IoU. Pixel diffusion starts at mask guidance 1.5 and searches `{1, 1.5, 2}`, favouring the lowest tied scale; repeat snapshot selection if that scale changes. s2 uses s0's selected guidance and performs no guidance search. When s0 selection was not run, s2 uses the supplied-model defaults above. No passing candidate produces a JSON rejection with a null final choice; generation then requires a supplied checkpoint or a successful selection.

## Evaluation definitions

**Held-out KID.** Use torch-fidelity's TF-FID Inception-v3 2048-dimensional pool features. Each quadrant is cut into four non-overlapping 256-pixel tiles before the extractor's own resize to 299 pixels. The cubic kernel is `(x·y / 2048 + 1)^3`; unbiased MMD squared excludes all pairs of tiles belonging to one quadrant in both within-set terms and, for matched comparisons, the cross term. Generator comparisons pair photographs and renders of identical held-out masks. Confidence intervals use 2,000 UAV-image bootstrap draws with seed 0, shared across models. KID output values are multiplied by 1,000.

Two photograph references use the same features and estimator: photographs of `train_1 ∪ train_2` versus `val_2 ∪ val_1`, with unpaired cross terms; and the mean over 100 random six-versus-six splits of the 12 held-out UAV images, with seed 0. Those references compare different masks. Selection KID and held-out KID use different features and aggregation and cannot be substituted for one another.

**TSTR.** Train DeepLabV3+ with an ImageNet ResNet-50 encoder, output stride 16, ASPP rates 6/12/18 and the low-level decoder. Train on each generator's `train_1 ∪ train_2` renders with seeds 0/1/2; train the photograph baseline once for those same seeds. Use 100 epochs, batch 8, AdamW learning rate 0.0001, weight decay 0.0001, two warm-up epochs, cosine decay, class weights `(1, 2.7932, 12.9339)` and gradient clipping 5. Augmentation uses scale 1–1.5, native-size random crop, flips and quarter-turns. Select the earliest maximum-mIoU checkpoint on real `val_2`; evaluate real `val_1`. IoU is true positives divided by union, and mIoU is the equal mean over soil, crop and weed. Values are percentages averaged across evaluation seeds.

**Detection.** Binary and seven-class joint detectors are scratch-trained ResNet-18 networks at 512 pixels. Every source contributes images of the same masks, with equal class counts. Fit `train_1 ∪ train_2`, select minimum loss on `val_2`, evaluate `val_1`, using seeds 0/1/2. Use 100 epochs, batch 32, AdamW learning rate 0.001 and weight decay 0.05, two warm-up epochs, cosine decay, and quarter-turns/horizontal flips. Refresh batch-normalisation statistics on up to 640 training images before evaluation. Binary loss is BCE with logits; joint loss is cross entropy over photographs followed by the six identifiers in package order. Accuracy is the percentage of correctly classified images. Attribution uses the selected validation-loss checkpoint and bf16 inference logits.

## Attribution and numerical summaries

Every game compares images of the same mask. Class and scale games explain the binary synthetic logit, or a joint-detector logit difference: generator minus photograph, or generator minus generator. The joint detector evaluates all 15 unordered generator pairs in each generator run. Patch games use the binary detectors. The reference receives selected groups of the render–reference difference. Composites are clipped and rounded to 8-bit pixels.

The class game has soil, crop and weed players, eight coalitions and exact Shapley values over all six orders. The frequency game uses per-channel two-dimensional Fourier transforms. Its 12 players and radial frequency boundaries, in cycles per pixel, are:

| Player | Wavelength label | Frequency interval |
|---|---|---|
| `colour` | Per-channel mean | DC bin |
| `b0` | >64 px | (0, 1/64) |
| `b1lo` | 48–64 px | [1/64, 1/48) |
| `b1hi` | 32–48 px | [1/48, 1/32) |
| `b2lo` | 24–32 px | [1/32, 1/24) |
| `b2hi` | 16–24 px | [1/24, 1/16) |
| `b3lo` | 12–16 px | [1/16, 1/12) |
| `b3hi` | 8–12 px | [1/12, 1/8) |
| `b4lo` | 6–8 px | [1/8, 1/6) |
| `b4hi` | 4–6 px | [1/6, 1/4) |
| `b5lo` | 2–4 px | [1/4, 1/2) |
| `b5hi` | <2 px, diagonal content | [1/2, √(1/2)] |

Colour and `b0` remain singleton unions. Each adjacent lo/hi pair forms an octave union. Exact hierarchical Owen values use 768 distinct coalitions: 128 whole-union coalitions and 640 containing a single half of a split union. The 16–64 pixel cue sums `b1lo`, `b1hi`, `b2lo` and `b2hi`; the <4 pixel cue sums `b5lo` and `b5hi`.

The patch game has 256 leaves of 32 × 32 pixels. The binary hierarchy splits left/right first, top/bottom next, alternating through eight levels. Its 43,692 distinct coalitions yield exact hierarchical Owen values. The release writes arrays and numeric summaries for these games.

For each detector seed, retain pairs whose render–reference score span is strictly greater than 1 logit. Average the retained seeds per pair. Class and scale shares divide summed contributions by summed spans; class enrichment divides share by the retained masks' class-area fraction. A pair's patch map divides its pooled patch contributions by that pair's span. Signed shares can be negative or exceed 1.

Confidence intervals resample complete UAV images 2,000 times with seed 0. A share carries exploratory statistical evidence when its 95% interval excludes 0 and all three detector seeds agree in direction. Enrichment uses reference 1. The mean patch map divides each patch's summed contributions by the summed spans, like the class and scale shares; its evidence uses reference `1/256`, and numeric categories are above `+1`, below `−1`, or inconclusive `0`, requiring the same interval and three-seed direction rule. These flags are uncorrected for multiple comparisons. The completeness, parameter-randomisation and shifted-grid patch-deletion checks are not part of this code release; their thresholds and outcomes are in [`appendix/readme.md`](appendix/readme.md#1-validity-checks). There, GAN-FLUX s2 fails scale randomisation, so the paper treats its scale values as descriptive; `summarize` does not mark this.

Patch concentration uses the positive part of each pair's map, normalised to a probability distribution: entropy divided by `ln(256)` and effective count `exp(entropy × ln(256))`. Border credit is the outer ring's summed contributions divided by the summed spans; the ring holds 60 of the 256 patches (area `60/256`). Mean-map explained variation is `1 − sum((pair_maps − mean_map)^2) / sum((pair_maps − 1/256)^2)` over all retained pairs and patches. Detector-seed agreement is the median over images of the mean Spearman correlation between the detector seeds' positive maps of the same image. Between-generator-run agreement is the median over images of the Spearman correlation between the s0 and s2 detector-seed mean maps of the same image. Both agreements use every pair, before span filtering.

Numerical aggregation includes full scale profiles, equal-weight group means for model family, output pathway and the controlled pairs (of the attribution shares, and of KID, TSTR scores and detection accuracy next to the mean of the remaining generators), scale-profile half-L1 distances, and the shared-decoder contrast against pairs containing exactly one FLUX.2 decoder. Generator-separation floors are each generator's absolute s0–s2 difference. A separation requires the s0 difference to exceed both floors and its direction to repeat in s2; this is a descriptive floor rule, not a significance test.

Correlations use generator means across runs and separate s0/s2 analyses. KID against mIoU and the class IoUs uses Pearson correlation; every attribution cue, including its association with KID, uses Spearman correlation. Per-generator scale-cue correlations leave out `gan_gat` s2, which fails scale randomisation, as a fixed analysis setting: the s2 analysis omits `gan_gat`, and the mean analysis uses its s0 values for both cue and outcome. Joint-detector, class and spatial analyses keep their applicable generators. Correlations and their unadjusted p-values are exploratory, with only five or six generators.

## Outputs and continuation

The default ignored output root contains:

```text
outputs/
  runs/         critic, generator checkpoints, training logs, candidate renders and selection JSON/CSV
  renders/      seed_0|seed_2/<identifier>/<split>/{images,semantics,manifest.json,sampler.json}
  evaluation/   per-run segmenters, detectors, logits and held-out KID features/metrics
  attribution/  per-run detector/contrast/game logits and attribution arrays
  aggregate/    metrics, shares, spatial measures, numeric mean maps, groups and correlations as CSV
  state/        computation identities and completion records
```

Prepared data, downloaded weights and caches are ignored under the data root. Keep external output roots outside version control too. Identity records bind configuration, implementation, input manifests, checkpoints and sampler settings before reusing artifacts. Incompatible reuse stops and requires another output root. Generator training resumes its checkpoint and optimizer; candidate and final generation resume complete images, and attribution resumes complete per-pair arrays. Completed evaluation tasks can be reused when identities match. An interrupted evaluation training directory requires a fresh output root.

Retraining produces different checkpoints and numerical results within run-to-run variation; random draws, CUDA kernels and hardware introduce differences. Supplied checkpoints avoid generator retraining differences; matching sampling seeds, precision, assets and GPU behavior still matters. The repository contains no computed results and does not promise bitwise reproduction of the submitted values.

[`appendix/`](appendix/readme.md) holds the paper's further results: the thresholds and outcomes of the validity checks, the full scale profiles, the shared FLUX.2 decoder comparisons and the group means of KID and TSTR scores, all with the paper's numbers. `appendix/scale_shares.csv` lists every scale share with its interval and per-seed values.

## Citation

```bibtex
@inproceedings{Wachter2027,
  author    = {Wachter, Paul and Niehaus, Lukas and Sch{\"o}ning, Julius},
  title     = {{Where GANs and Diffusion Models Leave Their Traces: An XAI Comparison on Synthetic Sugar-Beet Imagery}},
  booktitle = {47. GIL-Jahrestagung, Souver{\"a}nit{\"a}t in der Land-, Forst- und Ern{\"a}hrungswirtschaft},
  publisher = {Gesellschaft f{\"u}r Informatik e.V.},
  month     = feb,
  year      = {2027}
}
```

Machine-readable citation metadata is in [CITATION.cff](CITATION.cff), which GitHub shows as "Cite this repository".

## Use of AI tools

We used Anthropic's Claude Sonnet 5.5 and Opus 5.5 to help draft and refine the text of the paper and this repository and to review and optimise code. The authors designed the research, manually validated all outputs and conclusions, and take full responsibility for the work.

## License

The code is licensed under the Apache License 2.0, see [LICENSE](LICENSE). It does not cover data or pretrained weights, which keep their own licences:

| Material | Licence | Relation to this repository |
|---|---|---|
| [PhenoBench](https://phenobench.org/dataset.html) images and annotations | CC BY-SA 4.0 | Downloaded by `download`; `data/splits/` lists only its file names |
| [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | CreativeML OpenRAIL-M | Downloaded; Diff-SD is fine-tuned from it |
| [FLUX.2 klein 4B Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | Apache 2.0 | Downloaded; Diff-FLUX is fine-tuned from it, GAN-FLUX uses its decoder |
| ResNet-50, Inception-v3 and AlexNet weights | Terms of torchvision, torch-fidelity and LPIPS | Downloaded |

The supplied checkpoints and renders are not part of this repository. The Diff-SD checkpoint is a modification of Stable Diffusion 1.5 and is subject to the use restrictions of the CreativeML OpenRAIL-M licence. The renders are generated from PhenoBench masks and ship with them, so their redistribution follows CC BY-SA 4.0.
