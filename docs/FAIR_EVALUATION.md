# Evaluation protocol

This document describes the evaluation protocol used by the public implementation. Measured results,
per-object tables, and logs are distributed separately with the release materials rather than in the
source tree.

## Data and splits

- Objects: `ficus`, `musclecar`, `toaster`, `helmet` from the ReCap RelightObj export.
- Each object uses 180 training views, 20 held-out validation views (`frame_idx` 9, 19, ..., 199,
  excluded from training), and 200 test views disjoint from training. Test images are never used for
  training, model selection, or color matching.
- Fixed validation files (`val6`) use six held-out validation frames (9, 49, 89, 119, 159, 199)
  paired with relighting transforms from the relighting scene's **training** split only.
- Geometry is initialized from train-split-only Ref-Gaussian checkpoints. Both the IRGS baseline and
  IR-HGP use the same geometry initialization and training images for each object.

## Compared methods

- **IRGS baseline**: official IRGS stage-2 training for 10,000 iterations with the same geometry,
  training views, seed, environment resolution, and color management as IR-HGP.
- **IR-HGP**: default configuration (`configs/default.yaml`) for 10,000 iterations and seed 0. The
  released model uses the public LuxDiT-based illumination prior, HVD hybrid visibility,
  metallic-roughness + clearcoat shading, and PARC/appearance losses. Some implementation and
  optimization details differ from the paper's original implementation.

## Evaluation settings

- 20 fixed test views rendered at 800x800 sRGB on a black background.
- Novel-view synthesis under the training light (`fireplace`).
- Relighting under four paired HDR environments (`courtyard`, `forest`, `snow`, `sunset`) with paired
  test images and identical cameras/environment transforms for both methods.
- Environment sample budgets: 128 and 256 samples; deterministic sampling and fixed MIS fractions
  during evaluation.
- Metrics: PSNR, SSIM, VGG LPIPS, foreground PSNR/MAE, top-5% highlight MAE, and environment
  log-luminance correlation/MSE/energy ratio against the GT environment (diagnostic only; GT is
  never used as a prior). Composite PSNR is `0.5 * NVS + 0.5 * mean(relighting)`.
- No per-object method selection, test-time tuning, or test-image color matching is performed.

The multi-object benchmark can be reproduced with `scripts/eval_all.py` or
`bash scripts/run_benchmark.sh`; material diagnostics, environment panels, and videos are produced
by the corresponding scripts in `scripts/`.
