# IR-HGP Benchmark Support

This document describes the official IRGS-compatible benchmark entry points for
**Synthetic4Relight**, **TensoIR**, and the preserved **ReCap RelightObj** workflow. The benchmark
adds new scripts, configs and an evaluation module only; the core IR-HGP algorithm, BRDF, HVD, PARC,
LuxDiT interface, CUDA code and original ReCap training/inference paths are unchanged.

The benchmark protocol was cross-checked against the upstream IRGS checkout at pinned
commit `c484710` (`github.com/fudan-zvg/IRGS`, also served under `LogosIntelligenceLab/IRGS`). The
relevant benchmark scripts were verified byte-identical at upstream HEAD
`80b6f8f9867db830d2093b13494618f01034fb73`: `run_syn4relight.sh`, `run_tensoir.sh`,
`train_refgaussian.py`, `train.py`, `render.py`, the `compute_albedo_scale_*`, `eval_material_*`,
`eval_relighting_*` scripts, and the argument/dataset/camera/light/render/loss modules.

> **Scope note.** This update provides code/configuration adaption and CPU/dry-run/data validation.
> No full 50,000 + 20,000 benchmark training is performed by this update, and the numbers produced
> on a locally available subset of a dataset are not claimed as completed benchmark results.

## 1. Supported Datasets

| Dataset | Official scenes | Train / test views | Test environments for relighting | Material GT |
|---|---|---|---|---|
| Synthetic4Relight (Syn4Relight) | `air_baloons`, `chair`, `hotdog`, `jugs` | official `transforms_train.json` / `transforms_test.json` (e.g. 100 or 200 train, 200 test) | `envmap6`, `envmap12` | albedo, roughness |
| TensoIR (`TensoIR_Synthetic`) | `armadillo`, `ficus`, `hotdog`, `lego` | official `transforms_train.json` / `transforms_test.json` (100 train, 200 test, 10 val in the local release) | `bridge`, `city`, `fireplace`, `forest`, `night` | albedo, normal |
| ReCap RelightObj (preserved) | `ficus`, `musclecar`, `toaster`, `helmet` | 180 train / 20 held-out val / 200 test (existing `data_splits`) | `courtyard`, `forest`, `snow`, `sunset` (existing fair benchmark) | none (not available) |

ReCap is kept on its existing protocol (`configs/default.yaml`, 10,000 iterations, 128/256
environment samples) and existing `scripts/run_benchmark.sh` / `scripts/eval_all.py`; the new
`run_recap.sh` writes to `outputs/benchmark_update/recap/` by default so existing ReCap outputs are
never overwritten.

## 2. Dataset Preparation

Synthetic4Relight and TensoIR should be obtained from their official distributions. No dataset is
bundled. The benchmark accepts the official directory layout directly; no manual renaming or
editing of the original data is required.

### Synthetic4Relight

```text
Synthetic4Relight/
├── air_baloons/
│   ├── transforms_train.json   # file_path: "train/000", ...
│   ├── transforms_test.json    # file_path: "test/000", ...
│   ├── train/000_rgb.exr, 000_mask.png, ...
│   ├── test/000_rgba.png, 000_albedo.png, 000_rough.png, ...
│   └── test_rli/envmap6_000.png, envmap12_000.png, ...
├── chair/  hotdog/  jugs/
```

`envmap6.exr` and `envmap12.exr` are the official relighting maps distributed with IRGS under
`assets/env_map/`; the evaluator resolves them from `$IRGS_ROOT/assets/env_map` or `--env_root`.
For training, the adapter creates a cache under `<output_root>/_cache/syn4relight/<scene>/` and
converts each `train/XXX_rgb.exr` + `train/XXX_mask.png` to an sRGB RGBA PNG using the IRGS
`load_img_rgb` semantics (linear RGB -> clipped sRGB, binary mask, black background). Original EXR
and PNG files are never modified. Test cameras and GT are read from the original files during
evaluation.

### TensoIR

```text
TensoIR_Synthetic/
├── armadillo/  ficus/  hotdog/  lego/
│   ├── transforms_train.json   # file_path: "./train_000/rgba", ...
│   ├── transforms_test.json    # file_path: "./test_000/rgba", ...
│   ├── transforms_val.json     # optional
│   ├── train_000/rgba.png, albedo.png, normal.png, metadata.json, ...
│   └── test_000/rgba.png, albedo.png, normal.png,
│                  rgba_bridge.png, rgba_city.png, rgba_fireplace.png,
│                  rgba_forest.png, rgba_night.png, ...
└── Environment_Maps/
    └── high_res_envmaps_2k/
        ├── bridge.hdr  city.hdr  fireplace.hdr  forest.hdr  night.hdr
        └── (courtyard/snow/sunset variants exist in the official release)
```

The adapter uses the original TensoIR RGBA PNGs directly (no pixel conversion) and writes only
standardized transform JSON/cache metadata under `<output_root>/_cache/tensoir/<scene>/`.
`transforms_test.json` has 200 test frames; official scripts index test folders as
`test_{idx:03d}` for relighting GT and use `file_path` directly for albedo/normal.

### ReCap RelightObj

The existing ReCap preparation is unchanged:

```bash
python scripts/prepare_aboutdata.py --src_root /path/to/RelightObj --dst_root data/AboutData \
  --objects ficus musclecar toaster helmet --environments fireplace courtyard forest snow sunset
python scripts/prepare_data.py --about_root data/AboutData --out_root data_splits \
  --objects ficus musclecar toaster helmet --light fireplace \
  --relight_lights courtyard forest snow sunset
```

## 3. Directory Structure

Benchmark outputs default to `<repo>/outputs/benchmark_update/` (override with `--output_root`):

```text
outputs/benchmark_update/
├── _cache/
│   └── <dataset>/<scene>/          # standardized transforms + converted Syn4 train PNGs
├── priors/
│   └── <dataset>/<scene>/          # LuxDiT predictions, manifest, fused prior .npz/report
├── <dataset>/<scene>/
│   ├── refgs/
│   │   └── chkpnt50000.pth         # stage-1 Ref-Gaussian geometry (final iteration 50k)
│   └── irhgp_20k/
│       ├── point_cloud/iteration_20000/{point_cloud.ply,point_cloud1.map,normal_res.pt,materials_extra.pt,training_state.pt}
│       ├── chkpnt20000.pth
│       ├── hvd/
│       ├── train_summary.json
│       └── eval_official_20000/
│           ├── nvs/{metrics.json,metrics.csv}
│           ├── material/{metrics.json,metrics.csv,albedo_scale.json}
│           ├── relighting/{metrics.json,metrics.csv}
│           └── summary.csv, summary.json
└── recap/<object>/irhgp_10k/       # preserved ReCap layout (never overlaps outputs/<object>/irhgp_10k)
```

## 4. Training

Root entry points: `train.sh` (orchestrator), `eval.sh` (evaluation only), and the one-command
wrappers `run_syn4relight.sh`, `run_tensoir.sh`, `run_recap.sh`.

```bash
# one dataset, all official scenes (training + evaluation)
bash run_tensoir.sh
bash run_syn4relight.sh

# single scene / all scenes
bash train.sh --dataset tensoir --scene lego
bash train.sh --dataset tensoir --scene all
bash train.sh --dataset syn4relight --scene chair
bash train.sh --dataset syn4relight --scene all

# explicit 50k RefGS geometry checkpoint
bash train.sh --dataset tensoir --scene lego --refgs_ckpt /path/to/chkpnt50000.pth

# explicitly run without a generative prior
bash train.sh --dataset tensoir --scene lego --no_prior

# custom dataset/output/environment roots
bash train.sh --dataset tensoir --scene lego --data_root /path/to/TensoIR_Synthetic \
  --output_root /path/to/outputs --gpu 0

# dry-run: print complete commands, paths, budgets; no GPU work
bash train.sh --dataset syn4relight --scene all --dry_run
```

Stage 1 and stage 2 are separate:

- Stage 1 runs official `train_refgaussian.py` with `-s <dataset-named source> -m <refgs_dir>
  --eval -w --lambda_mask_entropy 0.05 --iterations 50000 --checkpoint_iterations 50000`. The
  dataset-named symlink path under the cache preserves IRGS's substring-based reader dispatch
  (`Synthetic4Relight` -> official EXR/mask reader; `TensoIR` -> Blender/RGBA reader). Stage 2 is
  only launched after `chkpnt50000.pth` exists; the wrapper passes `--refgs_ckpt` explicitly.
  `--skip_geometry` skips stage 1 but requires the 50k checkpoint; an existing 50k checkpoint is
  reused; `--refgs_ckpt` loads a user-supplied checkpoint. There is no fallback to a stale 30000-step
  checkpoint.
- Stage 2 calls the unchanged `train.py` with `configs/syn4relight.yaml` or
  `configs/tensoir.yaml`, which set `geometry_iterations: 50000`, `train.iterations: 20000`,
  `save_iterations/checkpoint_iterations: [5000,10000,15000,20000]`. Final outputs are
  `point_cloud/iteration_20000/` and `chkpnt20000.pth` / `training_state.pt`. Resume is available
  with `--resume` (forwards `--resume_checkpoint`).
- The original ReCap config `configs/default.yaml` (10,000 iterations; save list
  `[2000,5000,10000]`) is untouched.

## 5. Evaluation

```bash
# one scene / all scenes
bash eval.sh --dataset tensoir --scene lego
bash eval.sh --dataset syn4relight --scene chair
bash eval.sh --dataset tensoir --scene all

# explicit iteration and sample budget
bash eval.sh --dataset tensoir --scene lego --iteration 20000 --num_samples 512

# explicitly choose another official scale mode (0=no scale, 1=single channel, 2=3-channel median, 3=3-channel mean)
bash eval.sh --dataset syn4relight --scene air_baloons --albedo_rescale 2

# dry-run (also validates checkpoint/data paths without training)
bash eval.sh --dataset tensoir --scene all --dry_run
```

`eval.sh` never launches training or stage 1. If data, environment maps, or the requested
`point_cloud/iteration_<iter>/point_cloud.ply` are missing, it exits with a clear error. By default
evaluation uses all official test views (`--max_views 0`), `--num_samples 512`, and the per-scene
official albedo-rescale mode. `--max_views N` is only intended for smoke tests; the official
protocol runs every test view.

Tasks and official metric definitions (mirroring the official IRGS scripts):

- **NVS**: all test views; clamp render/GT to `[0,1]`; PSNR/SSIM/LPIPS(VGG) averaged over full
  800x800 images (black background, official IRGS test camera loading).
- **Material (Synthetic4Relight)**: `material_only` rasterization; GT albedo linearized with
  `srgb_to_rgb` after alpha compositing, model albedo linear map evaluated after official per-scene
  scale and GT mask; albedo PSNR/SSIM/LPIPS; roughness `MSE` on masked RGBA roughness against
  raster roughness. Both official aligned metrics and `*_unaligned_avg` (scale mode 0) are written.
- **Material (TensoIR)**: albedo PSNR/SSIM/LPIPS using the official TensoIR GT convention (no
  `srgb_to_rgb` in the official script), and normal MAE in degrees using the official
  `arccos(clamp(N_gt . N_pred))` definition with background normal `(0,0,1)` and the rasterizer's
  raw normal (`rend_normal`), again reported both scaled and unaligned.
- **Relighting**: official test environments (Syn4: `envmap6`, `envmap12`; TensoIR: `bridge`,
  `city`, `fireplace`, `forest`, `night`); same test cameras; GT RGBA alpha mask; background black;
  `render * mask + (1-mask)*bg` compared to GT RGB after alpha multiplication; PSNR/SSIM/LPIPS per
  view/environment, per-environment averages, and overall `psnr_pbr_avg`/`ssim_pbr_avg`/
  `lpips_pbr_avg`. No test-time color fitting or post-processing beyond the official albedo-scale
  alignment is applied to relighting images.
- **Recap**: `eval.sh --dataset recap` delegates to the existing `evaluate.py`; the full ReCap fair
  IRGS comparison remains `bash scripts/run_benchmark.sh` / `scripts/eval_all.py`.

## 6. Geometry Initialization

- Both Synthetic4Relight and TensoIR use the official Ref-Gaussian stage-1 implementation from
  IRGS (`train_refgaussian.py`), with **50,000 iterations** and the official flags
  (`--eval -w --lambda_mask_entropy 0.05`).
- The stage-1 checkpoint is expected at `<output_root>/<dataset>/<scene>/refgs/chkpnt50000.pth`;
  the wrapper verifies its existence before stage 2 and passes it explicitly via `--refgs_ckpt`.
- For Synthetic4Relight the stage-1 `-s` path is the dataset-named cache symlink (original EXR/mask
  files); for TensoIR it is the dataset-named cache symlink (original `rgba.png` files). This keeps
  the official IRGS `Scene` dataset dispatch intact without editing original files.
- ReCap keeps its existing geometry behavior; existing ReCap-trained geometry checkpoints can be
  supplied with `--refgs_ckpt` / `--skip_geometry`.

## 7. Illumination Prior

- The public implementation uses LuxDiT as an optional public illumination prior backend (not the
  original closed-source generative illumination model). LuxDiT and CogVideoX-5b-I2V weights are
  external and not bundled; see `docs/MODELS.md` / the source README for acquisition.
- For benchmark scenes, `train.sh` automatically prepares an 8-view **training-only** prior when no
  `--prior_npz` is provided and `--no_prior` is not set:
  1. `scripts/benchmark_prior.py` selects 8 evenly spaced training views (never test views), writes
     LDR PNG inputs (Synthetic4Relight: official train EXR/mask -> RGBA PNG in cache; TensoIR:
     original `train_XXX/rgba.png`), then invokes the existing `scripts/generate_prior.py`;
  2. `scripts/build_prior_manifest.py` builds a world-space manifest with the independent synthetic
     calibration `docs/luxdit_basis_calibration.json` (no target-scene GT environment);
  3. `scripts/fuse_prior.py` writes `outputs/benchmark_update/priors/<dataset>/<scene>/prior_luxdit_<dataset>_<scene>.npz`.
- The calibration record maps canonical LuxDiT map local `+Z` (map center) to the OpenGL camera
  forward direction (`-c2w_z`) with signs `[1,1,1]`. `scripts/verify_benchmark_prior_convention.py`
  (CPU-only) checks that Synthetic4Relight and TensoIR transform matrices use the same OpenGL/Blender
  c2w convention as ReCap and that the derived basis is valid. Passing a different calibration JSON
  via `--prior_calibration` is supported if a backend uses a different orientation convention.
- If LuxDiT/CogVideoX paths are not configured, `train.sh` exits with a clear error; it does **not**
  silently fall back and label the run as the full method. Pass `--no_prior` explicitly to run
  without a prior. For ReCap, if no clean prior `.npz` exists under `prior_cache/`, the existing
  ReCap no-prior path is used with an explicit message.

## 8. Material Alignment

The official albedo scale protocol is reproduced exactly:

- `compute_albedo_scale_syn4.py`: GT albedo RGBA PNG is multiplied by its alpha and linearized with
  `srgb_to_rgb`; foreground pixels use the albedo alpha; per-pixel ratios `gt / max(pred,1e-6)` of
  the rendered linear albedo map produce:
  - `"0"`: `[1,1,1]` (no scale),
  - `"1"`: red-channel median repeated across RGB,
  - `"2"`: per-channel median,
  - `"3"`: per-channel mean.
- `compute_albedo_scale_tensoir.py`: GT albedo is alpha-composited in the PNG's stored RGB values
  without `srgb_to_rgb` (as in the official script), foreground mask = albedo alpha AND all GT
  channels > 0; same scale definitions.
- Official per-scene defaults from `run_syn4relight.sh` / `run_tensoir.sh`:
  Syn4 `air_baloons` uses `albedo_rescale=1`; Syn4 `chair/hotdog/jugs` use `2`; every TensoIR scene
  uses `2`. The raw (unaligned, mode 0) results are always also reported and clearly named
  `*_unaligned_avg` / `*_unaligned` in CSV. The scale file is saved as
  `eval_official_<iter>/material/albedo_scale.json` in the official keys `"0".."3"`.
- Relighting uses the same official scale mode as material evaluation; no other test-GT-based fitting
  or post-processing is applied.

## 9. Expected Outputs

For each benchmark scene `<dataset>/<scene>`:

- Stage 1: `refgs/chkpnt50000.pth` (and stage-1 visualizations/checkpoints from
  `train_refgaussian.py`).
- Stage 2: `irhgp_20k/point_cloud/iteration_20000/point_cloud.ply`, `point_cloud1.map`,
  `normal_res.pt`, `materials_extra.pt`, `training_state.pt`; `chkpnt20000.pth`; `hvd/`;
  `train_summary.json`; `train_log.csv`.
- Evaluation: `irhgp_20k/eval_official_20000/{nvs,material,relighting}/metrics.{json,csv}`,
  `material/albedo_scale.json`, `summary.csv`, `summary.json`; for `--scene all` an aggregate
  `outputs/benchmark_update/<dataset>/eval_official_summary/summary.{csv,json}`.
- JSON keys mirror the official IRGS outputs where applicable: NVS `psnr_avg/ssim_avg/lpips_avg`;
  material `psnr_albedo_avg/ssim_albedo_avg/lpips_albedo_avg/mse_roughness_avg` (Syn4) or
  `mae_normal_avg` (TensoIR), plus explicit `*_unaligned_avg`; relighting per-environment task keys
  (`env6`, `env12`, or `envmap_bridge`, ...) and `psnr_pbr_avg/ssim_pbr_avg/lpips_pbr_avg`.

## 10. Training and Sampling Budgets

Official IRGS budgets (from the pinned scripts):

| Dataset | Stage 1 geometry | Stage 2 inverse rendering |
|---|---:|---:|
| Synthetic4Relight | 50,000 iterations | 20,000 iterations |
| TensoIR | 50,000 iterations | 20,000 iterations |
| ReCap (preserved) | existing ReCap geometry protocol / `configs/default.yaml` | 10,000 iterations, unchanged |

Sampling/parameter semantics from the actual IRGS code (not just the README):

- IRGS `PipelineParams`: `diffuse_sample_num` is the number of Fibonacci-hemisphere
  incident directions per shaded pixel; `light_sample_num=0` disables independent environment-map
  PDF sampling and uses only those hemisphere directions. When `light_sample_num>0` (official
  relighting: 512 + 256), directions are a mixture of `diffuse_sample_num` hemisphere and
  `light_sample_num` environment-PDF directions with MIS weights (`p_diffuse = 512/768 = 2/3`,
  `p_light = 1/3`), requiring `env_map.update_pdf()`.
- IRGS training runs with `train_ray=True`, `trace_num_rays=2**18=262,144`, and
  `diffuse_sample_num=256`; `render_ir` computes `num_pixels = trace_num_rays // (diffuse + light) =
  262144 // 256 = 1024` shaded pixels per step, each with 256 hemisphere directions (one Gaussian
  trace/visibility/indirect per direction). Training `light_sample_num=0` (no independent env-pdf
  sampling). Evaluation `render.py --diffuse_sample_num 512` shades all foreground pixels with 512
  hemisphere directions; material evaluation uses `material_only=True` (rasterization only, no
  environment integration); relighting uses 512+256 = 768 directions per foreground pixel.
- IR-HGP's renderer uses its own MIS mixture (cosine + GGX + environment PDF) and keeps its physical
  HVD/indirect/normal/clearcoat path. The benchmark configs map the nominal budgets as follows:
  - **Training** (`configs/{syn4relight,tensoir}.yaml`): `num_samples: 256` MIS directions per shaded
    pixel, `train_pixels: 1024` main foreground pixels/step, `chunk_pixels: 128` to bound VRAM, plus
    the existing IR-HGP `48x48x24` patch supervision every 5 steps (same method defaults otherwise,
    including independent environment MIS fraction and 256x512 base environment graph). Main budget
    is `1024 * 256 = 262,144` directions/step (same nominal count as IRGS `train_ray`); patch adds
    `48*48*24 = 55,296` directions every 5th step (average +11,059, ~4% nominal extra), and IR-HGP
    additionally pays two rasterization passes and VGG patch LPIPS. This is a deliberately comparable
    nominal budget, **not** identical compute time or identical sampling distribution.
  - **Evaluation**: default `--num_samples 512` MIS directions per shaded pixel for NVS and
    relighting; material task uses rasterization only (sample count does not affect it). IRGS
    relighting nominally uses 768 hemisphere/env directions (512+256); IR-HGP's 512 MIS directions
    are not the same estimator or exact compute count. Pass `--num_samples 768` if you wish to match
    the nominal direction count; the default benchmark recommendation is 512. Invalid parameter
    combinations are rejected by the official IRGS code; IR-HGP preserves its own MIS and does not
    reimplement IRGS sampling. Neither protocol is claimed to have identical FLOPs/rays.
- Memory safety: if 256 training samples with 1024 pixels exceed available memory, reduce
  `train_pixels` and/or `chunk_pixels` in the benchmark config or pass `--config` to a copy; this
  changes the sampling budget and should be reported. `train.py` also handles OOM by halving
  `train_pixels`/`chunk_pixels` in the existing trainer.
