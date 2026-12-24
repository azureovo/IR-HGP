<h1 align="center">IR-HGP: Physically-Aware Gaussian Inverse Rendering for High-Illumination Scenes via Generative Priors</h1>

<p align="center">
  <a href="https://azureovo.github.io/IR-HGP/">Project Page</a> &nbsp;|&nbsp;
  <a href="https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_IR-HGP_Physically-Aware_Gaussian_Inverse_Rendering_for_High-Illumination_Scenes_via_Generative_CVPR_2026_paper.html">Paper</a>
</p>

<p align="center">
  <img src="assets/teaser_paper.png" width="100%" alt="IR-HGP teaser: environment-map reconstruction and novel-view synthesis on high-illumination scenes, compared with TensoIR, GS-IR, R3DG and DSDF.">
</p>

IR-HGP is a physically-aware Gaussian inverse rendering framework for scenes captured under a
single strongly illuminated HDR environment. It jointly recovers relightable geometry,
physically-based materials and HDR illumination from multi-view images, and supports novel-view
synthesis, material decomposition, environment-map estimation and relighting under unseen HDR
environments.

<p align="center">
  <img src="assets/rotating_relight.gif" width="42%" alt="Continuous environment-rotation relighting rendered with the released ficus checkpoint.">
</p>

## Overview

<p align="center">
  <img src="assets/pipeline_paper.png" width="100%" alt="IR-HGP framework overview: Hybrid Visibility Decomposition (HVD), Generative Illumination Field Prior (GIFP) and Physics-Aware Radiance Correction (PARC).">
</p>

In the public implementation, geometry is initialized with the Ref-Gaussian / 2DGS stage of IRGS;
HVD combines a fused TSDF/BVH proxy mesh with Gaussian soft visibility for global direct light;
illumination is regularized by an offline, training-only public prior whose LuxDiT predictions are
fused with reliability confidence (and can be disabled); materials follow a metallic-roughness
Cook-Torrance BRDF with multiple importance sampling and an optional learnable clearcoat lobe; and
PARC is realized by a learnable tone curve with physics-aware photometric losses.

## Installation

Tested environment: Linux, Python 3.8, PyTorch 2.0.1 with CUDA 11.8, OptiX 7.x, and one NVIDIA
RTX 3090 (24 GB). The public implementation depends on an external checkout of IRGS (pinned commit
`c484710`); third-party source, CUDA extensions, model weights, and datasets are not redistributed
in this repository.

```bash
cd IR-HGP

# 1. Create the Python environment (or use scripts/install.sh after activating it)
conda env create -f environment.yml
conda activate irhgp

# 2. Obtain the pinned IRGS checkout (rasterizer, OptiX tracer, Ref-Gaussian stage)
git clone https://github.com/LogosIntelligenceLab/IRGS.git submodules/IRGS
cd submodules/IRGS && git checkout c484710

# 3. Build the required IRGS CUDA / OptiX extensions
pip install submodules/diff-surfel-rasterization submodules/simple-knn
pip install submodules/raytracing
cd submodules/surfel_tracer && rm -rf ./build && mkdir build && cd build && cmake .. && make
cd /path/to/IR-HGP/submodules/IRGS
pip install submodules/surfel_tracer
cd /path/to/IR-HGP

# 4. Install nvdiffrast 0.3.1 separately (tested version)
git clone https://github.com/NVlabs/nvdiffrast.git /path/to/nvdiffrast
cd /path/to/nvdiffrast && git checkout tags/v0.3.1 && pip install .
cd /path/to/IR-HGP

# 5. Point the code to IRGS and verify imports
export IRGS_ROOT=$PWD/submodules/IRGS
export PYTHONPATH=$IRGS_ROOT:$PWD:$PYTHONPATH
IRHGP_PYTHON=$(which python) bash scripts/install.sh --check
```

If `libnvoptix.so.1` is unavailable, install a matching OptiX runtime or add a directory containing
`libnvoptix.so.1`, `libnvidia-rtcore.so`, and `nvoptix.bin` to `LD_LIBRARY_PATH`. See
[`submodules/README.md`](submodules/README.md) for the complete upstream build reference. No
third-party licence is accepted on your behalf, and no Hugging Face mirror is configured.

## Dataset Preparation

No datasets or environment maps are redistributed in this repository. Three benchmarks are
supported: **ReCap RelightObj** (the protocol used for the released checkpoints), and
**Synthetic4Relight** and **TensoIR** (benchmark protocol following
[IRGS](https://github.com/LogosIntelligenceLab/IRGS)). Complete directory layouts, conversion notes
and metric definitions are documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Dataset | Official source | Scenes |
|---|---|---|
| Synthetic4Relight | [InvRender](https://github.com/zju3dv/InvRender) | `air_baloons`, `chair`, `hotdog`, `jugs` |
| TensoIR | [TensoIR](https://github.com/Haian-Jin/TensoIR) / [Zenodo](https://zenodo.org/record/7880113) | `armadillo`, `ficus`, `hotdog`, `lego` |
| ReCap RelightObj | [ReCap](https://github.com/jingzhi/ReCap) | `ficus`, `musclecar`, `toaster`, `helmet` |

### Synthetic4Relight

Download the official Synthetic4Relight release and place it as `data/Synthetic4Relight/`. The
relighting environment maps `envmap6.exr` and `envmap12.exr` are distributed with IRGS under
`assets/env_map/` and are resolved from `$IRGS_ROOT/assets/env_map` or `--env_root`. The benchmark
reads the official files directly and writes a converted training cache under
`<output_root>/_cache/syn4relight/<scene>/` without modifying the original data.

### TensoIR

Download `TensoIR_Synthetic` (including `Environment_Maps/high_res_envmaps_2k/`) and place it as
`data/TensoIR_Synthetic/`. The original RGBA PNGs are used as-is; only standardized transform
metadata is cached under `<output_root>/_cache/tensoir/<scene>/`.

### ReCap RelightObj

This implementation is evaluated on the **ReCap RelightObj** dataset (CVPR 2025) with its HDR
environment maps. Download the dataset and `high_res_env_maps_1k` from the official ReCap repository
([github.com/jingzhi/ReCap](https://github.com/jingzhi/ReCap)) under their terms. The paper uses a
curated dataset and split; the public implementation uses the ReCap RelightObj export described
below, so numerical results are not necessarily directly comparable to the paper's original tables.

Official `RelightObj` stores images and transforms per object across eight environments. This
implementation expects each object/environment pair in its own folder (`AboutData` layout). The
conversion utility reorganizes the files without modifying pixel values:

```bash
python scripts/prepare_aboutdata.py \
  --src_root /path/to/RelightObj \
  --dst_root data/AboutData \
  --objects ficus musclecar toaster helmet \
  --environments fireplace courtyard forest snow sunset
```

Expected layout:

```text
data/
├── AboutData/
│   └── <object>_relight/
│       ├── fireplace/
│       │   ├── transforms_train.json
│       │   ├── transforms_test.json
│       │   ├── points3d.ply
│       │   ├── train/
│       │   └── test/
│       ├── courtyard/  forest/  snow/  sunset/
└── Environment_Maps/
    └── high_res_env_maps_1k/
        ├── fireplace.hdr
        ├── courtyard.hdr
        ├── forest.hdr
        ├── snow.hdr
        └── sunset.hdr
```

Each `transforms_train.json` contains 200 training views (800x800 RGBA PNG); `transforms_test.json`
contains the corresponding 200 test views. The HDR maps are latitude-longitude `.hdr` files. Then
build the per-object splits used by training and evaluation (180 train / 20 held-out validation / 200
test; test is never used for training or model selection):

```bash
export IRHGP_ABOUT_ROOT=$PWD/data/AboutData
python scripts/prepare_data.py \
  --about_root "$IRHGP_ABOUT_ROOT" --out_root data_splits \
  --objects ficus musclecar toaster helmet --light fireplace \
  --relight_lights courtyard forest snow sunset
```

Set `IRHGP_ENV_DIR=$PWD/data/Environment_Maps/high_res_env_maps_1k` when running evaluation
scripts. The generated split JSONs contain absolute paths resolved at preparation time; regenerate
them if you relocate the dataset.

## Public Illumination Prior (Optional)

Due to laboratory licensing and time constraints, the original GIFP generative illumination model
is not publicly released at this time. Instead, `scripts/generate_prior.py` runs an external public
backend (LuxDiT; see [`docs/MODELS.md`](docs/MODELS.md)) on 4–8 **training-only** views, and the
following scripts build a confidence-weighted prior. Neither the LuxDiT weights nor the original
generative model are included in this repository.

```bash
export LUXDIT_REPO=/path/to/LuxDiT
export LUXDIT_WEIGHTS=/path/to/weights   # contains CogVideoX-5b-I2V/ and LuxDiT/
export LUXDIT_PYTHON=/path/to/luxdit_env/bin/python

python scripts/generate_prior.py \
  --images /path/to/train_view_images --output prior_predictions --seed 33

python scripts/build_prior_manifest.py \
  --pred_dir prior_predictions --scene helmet \
  --transforms_train data_splits/helmet_relight/fireplace/transforms_train.json \
  --calibration_json docs/luxdit_basis_calibration.json --height 64

python scripts/fuse_prior.py \
  --pred_dir prior_predictions \
  --out_npz prior_luxdit_helmet_fireplace.npz \
  --out_report prior_helmet_report.json
```

Fusion outputs the world-space prior `env`, directional confidence, low/high-frequency residuals,
view weights, and a global reliability score. `docs/luxdit_basis_calibration.json` records the
independent synthetic calibration used for the released priors. Training accepts `--prior_mode
none` to run without a generative prior; no ground-truth environment map is used as a prior.

## Training and Evaluation

We provide scripts for training and evaluating IR-HGP on Synthetic4Relight, TensoIR, and ReCap
RelightObj. The Synthetic4Relight and TensoIR entry points follow the official IRGS dataset
conventions and two-stage iteration budgets, while the existing ReCap RelightObj workflow is
preserved unchanged.

### Synthetic4Relight

```bash
bash run_syn4relight.sh
```

### TensoIR

```bash
bash run_tensoir.sh
```

### ReCap RelightObj

```bash
bash run_recap.sh
```

### Single-scene Training

```bash
bash train.sh --dataset tensoir --scene lego
bash train.sh --dataset syn4relight --scene chair
bash train.sh --dataset recap --scene helmet
```

### Benchmark Evaluation

```bash
bash eval.sh --dataset tensoir --scene lego
bash eval.sh --dataset syn4relight --scene chair
```

Add `--dry_run` to print the full commands, paths and budgets without launching GPU jobs. Data,
output and environment roots can be overridden with `--data_root`, `--output_root`, `--env_root`
or the `DATA_ROOT`, `OUTPUT_ROOT` and `ENV_ROOT` environment variables. Pass `--no_prior` to run
explicitly without the public illumination prior. Precomputed geometry checkpoints
(`--refgs_ckpt` / `--skip_geometry`), resume, custom configs, albedo-scale alignment and the exact
metric definitions are described in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Training Budgets

| Dataset | Geometry | Inverse Rendering |
|---|---|---|
| Synthetic4Relight | 50,000 | 20,000 |
| TensoIR | 50,000 | 20,000 |

For Synthetic4Relight and TensoIR, we provide training configurations following the two-stage
iteration budgets of IRGS, with 50,000 iterations for geometry reconstruction and 20,000 iterations
for inverse rendering. The released ReCap RelightObj checkpoints were trained with 10,000 inverse
rendering iterations under the unchanged default configuration; they are not 20k benchmark weights.

> **Scope.** This repository provides benchmark training and evaluation scripts, dataset adapters,
> IRGS-aligned iteration budgets, and material and relighting evaluation. Full Synthetic4Relight
> and TensoIR training runs, benchmark results and pre-trained models for these two datasets are
> not included in this release.

### ReCap RelightObj (Default Configuration)

One command trains with the single default configuration (`configs/default.yaml`):

```bash
python train.py \
  -s data_splits/helmet_relight/fireplace \
  -m outputs/helmet/irhgp_10k \
  --config configs/default.yaml \
  --refgs_ckpt /path/to/refgs/chkpnt.pth \
  --prior_npz prior_luxdit_helmet_fireplace.npz
```

- If `--refgs_ckpt` is omitted, `train.py` runs the Ref-Gaussian geometry stage first; otherwise it
  loads the provided train-split geometry checkpoint.
- If `--prior_npz` is omitted or `--prior_mode none` is passed, training runs without the public
  illumination prior and never falls back to a ground-truth environment map.
- The default schedule uses 10,000 iterations, 112 environment samples x 224 pixels plus a 48x48x24
  patch every 5 iterations, and a single unified configuration for all objects.
- To resume from a saved state:
  `python train.py -s ... -m ... --extra "--resume_checkpoint outputs/helmet/irhgp_10k/training_state.pt"`.
- The foreground/background convention follows the alpha channel of the ReCap images; background is
  black during rendering and evaluation.

A convenience pipeline wrapper runs optional prior/training/render/relight/evaluate steps and can
reuse an existing model:

```bash
bash scripts/run_pipeline.sh \
  --dataset data_splits/helmet_relight/fireplace --output outputs/helmet/irhgp_10k \
  --refgs_ckpt /path/to/refgs/chkpnt.pth \
  --prior_npz prior_luxdit_helmet_fireplace.npz \
  --relight_env /path/to/courtyard.hdr \
  --relight_source /path/to/AboutData/helmet_relight/courtyard \
  --split test --num_samples 128
```

Use `SKIP_TRAIN=1` to reuse an existing model or `--no_prior` to disable the public prior.

## Rendering and Relighting

```bash
python render.py -m outputs/helmet/irhgp_10k \
  -s data_splits/helmet_relight/fireplace --split test --num_samples 128

python relight.py -m outputs/helmet/irhgp_10k \
  -s data_splits/helmet_relight/fireplace \
  --env /path/to/any_equirectangular.hdr \
  --relight_source_path /path/to/AboutData/helmet_relight/courtyard \
  --relight_split test --num_samples 128
```

`--env` accepts any latitude-longitude `.hdr`/`.exr` environment map. Paired GT images and a
directory of relighting cameras are optional; if no `--relight_source_path` is given, the test
cameras from the training scene are used. `--relight_env_transform` rotates the environment map
(default `[[0,-1,0],[0,0,1],[-1,0,0]]`) if your map uses a different convention.

## Evaluation

Synthetic4Relight and TensoIR use `eval.sh` (see [Training and Evaluation](#training-and-evaluation)).
The following covers the ReCap RelightObj protocol:

```bash
python evaluate.py -m outputs/helmet/irhgp_10k \
  -s data_splits/helmet_relight/fireplace --split test --num_samples 128 \
  --relight_env_path /path/to/courtyard.hdr \
  --relight_source_path /path/to/AboutData/helmet_relight/courtyard \
  --relight_split test \
  --gt_env_path /path/to/fireplace.hdr
```

`evaluate.py` reports PSNR, SSIM, VGG LPIPS, foreground PSNR/MAE, top-5% highlight MAE, and
environment log-luminance correlation/MSE/energy ratio. The multi-object benchmark comparing the
official IRGS baseline and IR-HGP uses 20 fixed test views, NVS on fireplace, relighting on
courtyard/forest/snow/sunset, and 128/256 environment samples:

```bash
python scripts/eval_all.py \
  --repo_root "$PWD" --about_root "$IRHGP_ABOUT_ROOT" \
  --env_dir "$IRHGP_ENV_DIR" --splits_root data_splits \
  --objects ficus musclecar toaster helmet \
  --lights courtyard forest snow sunset --budgets 128 256 --num_views 20 \
  --a_root_template "outputs/{obj}/A_irgs_irgs10k" \
  --b_root_template "outputs/{obj}/irhgp_10k" \
  --out_dir outputs/eval_final
```

or `bash scripts/run_benchmark.sh` with the corresponding environment variables. Evaluation uses
800x800 sRGB output, black background, deterministic sampling, and identical cameras/environments
for both methods. Material diagnostics, environment panels, and videos can be generated with
`scripts/material_diagnostics.py`, `scripts/export_environment.py`, `scripts/render_videos.py`, and
`scripts/make_assets.py`. Further details are given in [`docs/`](docs/).

## Citation

```bibtex
@InProceedings{Zhang_2026_CVPR,
  author    = {Zhang, Qingan and Li, Wensheng and Gao, Chengying},
  title     = {IR-HGP: Physically-Aware Gaussian Inverse Rendering for High-Illumination Scenes via Generative Priors},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2026},
  pages     = {1210--1220}
}
```

## Acknowledgements

This implementation builds on the following open-source projects, models, and datasets. We thank
the authors and maintainers of these projects; if you use this code or the released checkpoints,
please also cite the corresponding papers and follow their licenses (see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the full license terms).

- **IRGS** — [LogosIntelligenceLab/IRGS](https://github.com/LogosIntelligenceLab/IRGS) (CVPR 2025):
  provides the 2D Gaussian rasterizer, OptiX surfel tracer, Ref-Gaussian geometry stage, and the
  official IRGS baseline.
- **Ref-Gaussian** — [fudan-zvg/ref-gaussian](https://github.com/fudan-zvg/ref-gaussian): geometry
  initialization methodology used in the Ref-Gaussian stage.
- **2D Gaussian Splatting** — [hbb1/2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting)
  (SIGGRAPH 2024): 2D Gaussian surfel representation and rasterization.
- **3D Gaussian Splatting** — [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)
  (SIGGRAPH 2023): Gaussian splatting framework and differentiable rasterization.
- **ReCap** — [jingzhi/ReCap](https://github.com/jingzhi/ReCap) (CVPR 2025) and the RelightObj
  benchmark with its HDR environment maps.
- **LuxDiT** — [nv-tlabs/LuxDiT](https://github.com/nv-tlabs/LuxDiT) (weights:
  [nvidia/LuxDiT](https://huggingface.co/nvidia/LuxDiT)): optional public illumination prior backend.
- **CogVideoX** — [zai-org/CogVideo](https://github.com/zai-org/CogVideo) (weights:
  [THUDM/CogVideoX-5b-I2V](https://huggingface.co/THUDM/CogVideoX-5b-I2V)): image-to-video model used
  by the external LuxDiT backend.
- **nvdiffrast** — [NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast): differentiable
  rasterization utilities.
- **LPIPS** — [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity):
  perceptual metric used for evaluation.
- **PyTorch** — [pytorch/pytorch](https://github.com/pytorch/pytorch): deep learning framework.

## License

See [`LICENSE.md`](LICENSE.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). This
repository does not redistribute third-party source code, model weights, or datasets. IRGS, 2DGS,
Ref-Gaussian, ReCap RelightObj, LuxDiT, CogVideoX, and nvdiffrast remain under their respective
upstream licenses; no MIT licensing is asserted for derivative or third-party components. This
code and the released checkpoints are provided for non-commercial academic research use only;
commercial use requires clearing every upstream license.
