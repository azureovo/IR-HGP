# Models, datasets and public illumination priors

No model weights, datasets, credentials, or third-party source code are included in this repository.

## Required baseline components

- **IRGS** ([github.com/LogosIntelligenceLab/IRGS](https://github.com/LogosIntelligenceLab/IRGS), pinned commit `c484710`): provides
  the Ref-Gaussian geometry stage, 2D Gaussian rasterizer, OptiX surfel tracer, renderutils,
  raytracing, and the official IRGS baseline renderer used for comparison. Build it according to
  [`submodules/README.md`](../submodules/README.md) and expose it at `IRGS_ROOT` or
  `submodules/IRGS`.
- **nvdiffrast 0.3.1** ([github.com/NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast)): CUDA
  rasterization / cube-map utilities used by the renderer and environment module. Install it
  separately into the active Python environment.
- **Dataset**: ReCap RelightObj and its HDR environment maps
  ([github.com/jingzhi/ReCap](https://github.com/jingzhi/ReCap), CVPR 2025). Use them according to the
  dataset's own license and terms. See the README for the expected folder layout and preparation
  commands.

## Public illumination prior interface (LuxDiT)

The paper's original generative illumination model is not publicly released. The public
implementation uses an offline public predictor, **LuxDiT** (reference backend), to generate
training-only illumination predictions, then builds and fuses a confidence-weighted prior:

1. **LuxDiT backend** — [github.com/nv-tlabs/LuxDiT](https://github.com/nv-tlabs/LuxDiT) (tested commit
   `a191884afbd757bab546bb01f2eaa967fb80b375`), weights
   [nvidia/LuxDiT](https://huggingface.co/nvidia/LuxDiT) (tested revision
   `6c10bcbbe11439660d4bad514250e6d30a32999d`), and
   [zai-org/CogVideoX-5b-I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V) (the older
   `THUDM/CogVideoX-5b-I2V` id redirects here; tested revision
   `a6f0f4858a8395e7429d82493864ce92bf73af11`). LuxDiT uses its own Python 3.10 environment
   (PyTorch 2.4.x + CUDA 11.8); see [`INSTALLATION.md`](INSTALLATION.md). For IR-HGP single-image
   inference only these public weight components are needed:
   - `LuxDiT/luxdit_image` (image-finetuned transformer checkpoint) and `LuxDiT/hdr_merge_mlp`
     (HDR merger) from `nvidia/LuxDiT`;
   - `CogVideoX-5b-I2V/vae`, `CogVideoX-5b-I2V/scheduler`, `CogVideoX-5b-I2V/model_index.json` from
     CogVideoX (the env-conditioned LuxDiT pipeline does **not** load CogVideoX's `text_encoder` or
     `transformer`; the transformer weights come from `luxdit_image`). `luxdit_video` and LoRA
     adapters are optional and not required for IR-HGP's synthetic-scene prior generation.

   Canonical weights layout expected by `scripts/generate_prior.py` (created automatically by
   `scripts/download_prior_weights.sh`):

   ```text
   LUXDIT_WEIGHTS/                 # default: <IR-HGP repo>/weights
   ├── CogVideoX-5b-I2V/
   │   ├── vae/
   │   ├── scheduler/
   │   └── model_index.json
   └── LuxDiT/
       ├── luxdit_image/
       │   ├── config.json
       │   └── diffusion_pytorch_model.safetensors
       └── hdr_merge_mlp/
           ├── config.json
           └── diffusion_pytorch_model.safetensors
   ```

   Note: running `hf download nvidia/LuxDiT --local-dir checkpoints` directly from LuxDiT's README
   produces a flat layout (`checkpoints/luxdit_image`, `checkpoints/hdr_merge_mlp`) and downloads the
   whole repo (~23.5 GB including `luxdit_video`). Use `scripts/download_prior_weights.sh` instead to
   download only the required image/merger components (~11.5 GB) and organize the canonical layout.
   `scripts/luxdit_paths.py` still recognizes the flat layout and prints a hint.

2. **Run LuxDiT + HDR merger** — `scripts/generate_prior.py` invokes
   `inference_luxdit.py` then `hdr_merger.py` in the LuxDiT environment (auto-discovered from
   `$LUXDIT_PYTHON`, `<repo>/.luxdit_env`, or a conda env named `luxdit`; no manual conda
   activation is required). `scripts/install_luxdit.sh` creates the independent LuxDiT environment
   and checks `diffusers==0.32.0`, `transformers==4.47.1`, `accelerate==1.3.0`, `peft==0.7.0`.
   LuxDiT's `hdr_merger.py` automatically rolls/flips the dual-tone predictions into the HDR EXR so
   that the map centre aligns with the input camera forward direction. IR-HGP's
   `map_to_world_from_c2w(..., prior_center="+Z")` assumes exactly that convention (recorded in
   `docs/luxdit_basis_calibration.json`: `M_fwd`, signs `[1,1,1]`), so no second roll/flip is applied
   by `build_prior_manifest.py`/`fuse_prior.py`.

3. **Build manifest and fuse** — `scripts/build_prior_manifest.py` verifies the independent synthetic
   calibration record and converts each prediction to world space for its training-view camera;
   `scripts/fuse_prior.py` fuses the maps with confidence/reliability weighting and writes
   `prior_luxdit_<dataset>_<scene>.npz` (`env`, `confidence`, `conf_dense`, `env_low`,
   `env_high_ratio`, `view_weights`, `prior_global_conf`, manifest). No target-scene ground-truth
   or test image is used. The fused NPZ is passed to training with `--prior_npz`.

4. **Environment check** — `python scripts/check_environment.py` checks the IR-HGP environment, CUDA
   extensions, LuxDiT environment/repo/weights layout, and prints the next command. Training accepts
   `--no_prior` / `--prior_mode none` as an explicit optional no-prior ablation; when a prior is
   requested but missing, the public scripts fail with an actionable error instead of silently
   falling back.

## Checkpoint format

A trained model folder contains:

```text
<model_path>/
├── point_cloud/iteration_<N>/
│   ├── point_cloud.ply       # Gaussian geometry and material parameters
│   ├── point_cloud1.map      # collapsed HDR environment map
│   ├── normal_res.pt         # tangent-space normal residual (mode/bounds included)
│   ├── materials_extra.pt    # learnable clearcoat weight and roughness
│   └── training_state.pt     # optimizer/RNG/stage/evidence/prior state for resume
├── hvd/
│   ├── hvd_mesh_v0001.ply
│   ├── hvd_mesh_v0001.json
│   └── hvd_latest.json
├── config.yaml
├── source_path.txt
├── prior_report.json
├── prior_diagnostics.json
└── train_summary.json
```

`normal_res.pt` and `materials_extra.pt` are loaded automatically by `render.py`, `relight.py`, and
`evaluate.py`. HVD mesh paths in the JSON metadata are stored relative to the `hvd/` folder so a
checkpoint can be moved without changing numeric contents.

## Released checkpoints (v1.0.0, no LuxDiT required)

Public model archives are published on
[GitHub Releases v1.0.0](https://github.com/azureovo/IR-HGP/releases/tag/v1.0.0):
`ir-hgp-ficus.zip` (18.5 MiB), `ir-hgp-musclecar.zip` (15.3 MiB), `ir-hgp-toaster.zip` (19.7 MiB),
`ir-hgp-helmet.zip` (48.4 MiB), plus `CHECKPOINTS.md` and `SHA256SUMS.txt`. They are 10,000-iteration
ReCap RelightObj (`fireplace`) checkpoints and contain the complete inference state; **LuxDiT is not
needed** to render, relight, or evaluate them.

```bash
mkdir -p checkpoints
curl -LO https://github.com/azureovo/IR-HGP/releases/download/v1.0.0/CHECKPOINTS.md
curl -LO https://github.com/azureovo/IR-HGP/releases/download/v1.0.0/SHA256SUMS.txt
for obj in ficus musclecar toaster helmet; do
  curl -LO https://github.com/azureovo/IR-HGP/releases/download/v1.0.0/ir-hgp-${obj}.zip
  unzip ir-hgp-${obj}.zip -d checkpoints
done
# Produces checkpoints/ficus, checkpoints/musclecar, checkpoints/toaster, checkpoints/helmet

# NVS render / relight / evaluate (example: helmet; prepare its ReCap split per README first)
python render.py -m checkpoints/helmet -s data_splits/helmet_relight/fireplace --split test --num_samples 128
python relight.py -m checkpoints/helmet -s data_splits/helmet_relight/fireplace   --env /path/to/courtyard.hdr --relight_source_path /path/to/AboutData/helmet_relight/courtyard   --relight_split test --num_samples 128
python evaluate.py -m checkpoints/helmet -s data_splits/helmet_relight/fireplace --split test   --num_samples 128 --relight_env_path /path/to/courtyard.hdr   --relight_source_path /path/to/AboutData/helmet_relight/courtyard --relight_split test   --gt_env_path /path/to/fireplace.hdr
```

Verify the archive checksums against `SHA256SUMS.txt` before use. The release `CHECKPOINTS.md`
documents the per-object metadata and the same commands. The source repository itself does not
redistribute weights; the release is the canonical public checkpoint download entry.
