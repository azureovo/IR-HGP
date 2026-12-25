# Public illumination prior (LuxDiT) workflow

IR-HGP can train with an offline illumination prior generated from **public LuxDiT** on 4–8
training-only views. The original paper's GIFP is not publicly released; LuxDiT is the public
backend provided here. This prior is optional: `--no_prior` / `--prior_mode none` runs the
no-prior ablation, and released-model rendering/relighting never needs LuxDiT.

## 1. What gets downloaded

Sources (official public):

| Component | Source | Revision tested | Needed for IR-HGP prior? |
|---|---|---|---|
| LuxDiT code | `https://github.com/nv-tlabs/LuxDiT` | `a191884afbd757bab546bb01f2eaa967fb80b375` | yes (inference + hdr_merger) |
| LuxDiT image checkpoint + HDR merger | `https://huggingface.co/nvidia/LuxDiT` (`luxdit_image`, `hdr_merge_mlp`) | `6c10bcbbe11439660d4bad514250e6d30a32999d` | yes |
| LuxDiT video checkpoint / LoRA | same HF repo | same | no (optional; IR-HGP uses single-image inference) |
| CogVideoX VAE + scheduler | `https://huggingface.co/zai-org/CogVideoX-5b-I2V` (`THUDM/CogVideoX-5b-I2V` redirects here) | `a6f0f4858a8395e7429d82493864ce92bf73af11` | yes |
| CogVideoX text encoder / transformer | same HF repo | same | **no** for LuxDiT's env-conditioned pipeline (`cond_mode: env`); LuxDiT image transformer comes from `luxdit_image`. This saves ~19 GB. |

These weights are not redistributed in the IR-HGP repo. `scripts/download_prior_weights.sh` uses
`huggingface_hub.snapshot_download` with the needed `allow_patterns`, writes the canonical layout
below, and supports resume via Hugging Face's local cache.

```text
weights/ (or $LUXDIT_WEIGHTS)
├── CogVideoX-5b-I2V/
│   ├── vae/{config.json,diffusion_pytorch_model.safetensors}
│   ├── scheduler/scheduler_config.json
│   └── model_index.json
└── LuxDiT/
    ├── luxdit_image/{config.json,diffusion_pytorch_model.safetensors}
    └── hdr_merge_mlp/{config.json,diffusion_pytorch_model.safetensors}
```

If Hugging Face requires authentication/terms acceptance, visit the model page, accept its terms,
run `hf auth login`, and retry. The scripts never ask you to put a token in the repository. If your
network blocks `huggingface.co`, configure your own proxy or `HF_ENDPOINT` explicitly; no mirror is
forced by the code.

## 2. Install LuxDiT and download weights

```bash
bash scripts/install_luxdit.sh          # independent Python 3.10 env at ./.luxdit_env, pinned LuxDiT repo
bash scripts/download_prior_weights.sh  # public weights -> ./weights in canonical layout
python scripts/check_environment.py     # reports IR-HGP + LuxDiT + weights status
```

For a different location:

```bash
bash scripts/install_luxdit.sh --repo /data/LuxDiT --prefix /data/envs/luxdit
export LUXDIT_PYTHON=/data/envs/luxdit/bin/python
bash scripts/download_prior_weights.sh --weights-dir /data/luxdit_weights
export LUXDIT_REPO=/data/LuxDiT LUXDIT_WEIGHTS=/data/luxdit_weights
```

You can omit `LUXDIT_REPO`/`LUXDIT_WEIGHTS`/`LUXDIT_PYTHON` if you use the default locations above:
`generate_prior.py` and `benchmark_train.py` auto-discover `./third_party/LuxDiT`, `./weights`, and
`./.luxdit_env/bin/python` (or `environments/luxdit`, or a conda env named `luxdit`).

## 3. Generate, manifest, fuse, and train

### Automatic (recommended, used by `train.sh`)

```bash
bash train.sh --dataset syn4relight --scene air_baloons \
  --data_root /path/to/Synthetic4Relight
```

On the first run `scripts/benchmark_train.py` calls `scripts/benchmark_prior.py`, which:
1. selects 8 evenly spaced **training-only** views via `scripts/benchmark_data.py` and converts
   Synthetic4Relight EXR RGB to sRGB PNGs (no test images, no GT environment);
2. runs `scripts/generate_prior.py` (LuxDiT 50-step image inference at 480x720, seed 33 + HDR
   merger producing EXRs);
3. runs `scripts/build_prior_manifest.py` (synthetic basis calibration `docs/luxdit_basis_calibration.json`,
   world-space conversion per camera) and `scripts/fuse_prior.py` (confidence/reliability-weighted
   multi-view fusion);
4. passes the fused `prior_luxdit_<dataset>_<scene>.npz` to `train.py --prior_npz`.

If a fused NPZ already exists under `<output_root>/priors/<dataset>/<scene>/`, it is reused. If
`LuxDiT` setup/weights are missing while a prior is requested, the command fails with an actionable
error (use `--no_prior` explicitly for the no-prior ablation).

### Manual step-by-step (debugging / custom scenes)

```bash
# 1. Generate predictions from train-only views
python scripts/generate_prior.py \
  --images /path/to/train_only_images --output prior_predictions --seed 33

# 2. Build the camera/world manifest (uses training transforms and independent synthetic calibration)
python scripts/build_prior_manifest.py \
  --pred_dir prior_predictions --scene air_baloons \
  --transforms_train /path/to/transforms_train.json \
  --calibration_json docs/luxdit_basis_calibration.json --height 64

# 3. Fuse to NPZ
python scripts/fuse_prior.py \
  --pred_dir prior_predictions \
  --out_npz prior_luxdit_air_baloons.npz \
  --out_report prior_air_baloons_report.json

# 4. Train with the fused prior (explicit path or auto)
bash train.sh --dataset syn4relight --scene air_baloons \
  --data_root /path/to/Synthetic4Relight \
  --prior_npz path/to/prior_luxdit_air_baloons.npz
```

`generate_prior.py --dry-run` prints resolved paths and commands without running a GPU. It writes
`backend_meta.json` with input count, EXR count, timings, and resolved LuxDiT paths.

## 4. Conventions and what is actually verified

- LuxDiT's `hdr_merger.py` automatically rolls and flips dual-tone predictions so the EXR map centre
  points toward the input camera's forward direction (`inference_luxdit.py` output LDR/log maps have
  the input view at the edges). IR-HGP's `map_to_world_from_c2w(..., prior_center="+Z")` uses that
  convention (calibration `M_fwd`, signs `[1,1,1]`), so IR-HGP does **not** roll/flip the EXR again.
- `build_prior_manifest.py` records pairwise cross-view consistency and `basis_verified` from the
  independent synthetic calibration margin; `fuse_prior.py` checks all records are train-only with
  `basis_verified=true` and writes `env`, `confidence`, `conf_dense`, `env_low`, `env_high_ratio`,
  `view_weights`, `prior_global_conf`, and manifest metadata.
- Training loads the NPZ via `irhgp/illumination/prior.py::make_prior_state`, initializes the
  EnvLight low-frequency shape, and applies confidence-weighted `prior_loss` on differentiable
  `query_env_world` environment parameters according to `prior_start_frac`/`prior_end_frac`/
  `prior_every` in the config. Missing or invalid prior targets raise errors rather than falling
  back to ground-truth environments.
- `--no_prior` is an explicit user choice; there is no automatic fallback from prior-requested to
  no-prior mode (including the ReCap workflow).
