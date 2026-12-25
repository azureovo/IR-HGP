# Installation (IR-HGP public implementation)

This guide is the verified path for a new user. It keeps **two independent environments**:
`irhgp` (main IR-HGP runtime) and `luxdit` (optional public illumination prior backend). You do
**not** need LuxDiT if you only render/relight an existing released model or use `--no_prior`.

## 0. Prerequisites

- Linux x86_64, NVIDIA driver with CUDA 11.8 runtime/compat, one NVIDIA GPU (24 GB RTX 3090 tested).
- `git`, a C++ compiler compatible with CUDA 11.8, and **CMake >= 3.18** (for `surfel_tracer`).
- NVIDIA **OptiX runtime** matching the installed display driver:
  `libnvoptix.so.1`, `libnvidia-rtcore.so*`, and `nvoptix.bin`. They are not redistributed here.
  If the host driver package does not install them system-wide, extract/install the matching
  runtime yourself and add its directory to `LD_LIBRARY_PATH` (see `TROUBLESHOOTING.md`).
- Python 3.8 environment (provided by `environment.yml`); LuxDiT uses its own Python 3.10 env.
- Free disk space: ~10 GB for IR-HGP/CUDA extensions + ~12.5 GB for public LuxDiT/CogVideoX weights.

Do not set a Hugging Face mirror globally unless you intentionally need one; the scripts respect
`HF_ENDPOINT`/`HF_HOME`/`PIP_INDEX_URL` from your environment and never embed tokens or mirrors.

## 1. Clone IR-HGP and create the main environment

```bash
git clone https://github.com/azureovo/IR-HGP.git
cd IR-HGP

conda env create -f environment.yml
conda activate irhgp
```

If `conda` is unavailable/very old, create an equivalent prefix with micromamba/mamba using the same
`environment.yml` (Python 3.8, PyTorch 2.0.1, torchvision 0.15.2, CUDA toolkit 11.8) and activate it.
The environment file now pins `OpenEXR==3.4.9` and includes `kornia==0.6.12`, `mediapy==1.1.2`,
`scikit-image==0.21.0`, and `ninja==1.13.2`, which are needed by the Ref-Gaussian/HVD utilities.

## 2. Obtain the pinned IRGS checkout

```bash
git clone https://github.com/LogosIntelligenceLab/IRGS.git submodules/IRGS
cd submodules/IRGS
git checkout c484710c17de48b0ee0097135a01b96aaf917d7f
cd ../..
```

`git clone` may be slow for the large IRGS tree; a pinned source archive from
`https://github.com/LogosIntelligenceLab/IRGS/archive/c484710c17de48b0ee0097135a01b96aaf917d7f.tar.gz`
extracted into `submodules/IRGS` is equivalent.

## 3. Build IRGS CUDA/OptiX extensions and nvdiffrast

```bash
# PyTorch CUDA extensions (run inside the activated irhgp env)
pip install submodules/IRGS/submodules/diff-surfel-rasterization \
            submodules/IRGS/submodules/simple-knn
pip install submodules/IRGS/submodules/raytracing

# surfel_tracer: configure with explicit CUDA root if /usr/local/cuda does not exist
cd submodules/IRGS/submodules/surfel_tracer
rm -rf build && mkdir build && cd build
cmake -DTCNN_CUDA_ARCHITECTURES=86 \
      -DCUDAToolkit_ROOT=${CUDA_HOME:-/usr/local/cuda-11.8} \
      -DCMAKE_CUDA_COMPILER=${CUDA_HOME:-/usr/local/cuda-11.8}/bin/nvcc ..
make -j4
cd ../../..                         # back to submodules/IRGS
pip install submodules/surfel_tracer
cd ../..                            # back to IR-HGP repository root

# nvdiffrast 0.3.1 (tested version; not listed in some older upstream READMEs)
git clone https://github.com/NVlabs/nvdiffrast.git third_party/nvdiffrast
cd third_party/nvdiffrast && git checkout tags/v0.3.1 && pip install .
cd ../..
```

Set `TCNN_CUDA_ARCHITECTURES` to your GPU architecture (`86` for RTX 3090; e.g. `89` for RTX 4090).
If building as a non-root user on a host with a newer CMake, pass the explicit CUDA compiler flags
above; they avoid the `Could not find CUDA library root` error seen with CMake 4.

## 4. Verify the main environment

```bash
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-11.8}   # needed for runtime JIT CUDA extensions
export PATH=$CUDA_HOME/bin:$PATH
export IRGS_ROOT=$PWD/submodules/IRGS
export PYTHONPATH=$IRGS_ROOT:$PWD
bash scripts/install.sh --check      # verifies torch + IRGS extensions + IRHGP modules
python scripts/check_environment.py  # full check; LuxDiT will be reported as optional/not installed yet
```

If OptiX files are missing, `install.sh --check` exits with a clear message before importing
`surfel_tracer` (which would otherwise crash with a segfault). Fix OptiX using
`TROUBLESHOOTING.md`, then re-run.

## 5. Optional: install the public illumination prior backend (LuxDiT)

Required only for full public IR-HGP training with the generative prior (`--prior_npz` or automatic
prior generation). It is **not** needed for `--no_prior`, rendering, relighting, or material viewing.

```bash
# Creates ./third_party/LuxDiT (pinned commit a191884), Python 3.10 env at ./.luxdit_env,
# PyTorch 2.4.1+cu118, and LuxDiT inference dependencies.
bash scripts/install_luxdit.sh

# Downloads public weights with Hugging Face Hub (nvidia/LuxDiT + CogVideoX-5b-I2V VAE/scheduler)
# into ./weights/LuxDiT/{luxdit_image,hdr_merge_mlp} and ./weights/CogVideoX-5b-I2V/
bash scripts/download_prior_weights.sh

# Verify both environments, repo paths, and weight layout
python scripts/check_environment.py
```

Default locations used by the scripts: `./third_party/LuxDiT`, `./.luxdit_env`, `./weights`.
You can customize with `--repo/--prefix` to `install_luxdit.sh`, `--weights-dir` to
`download_prior_weights.sh`, or environment variables `LUXDIT_REPO`, `LUXDIT_WEIGHTS`,
`LUXDIT_PYTHON`, `LUXDIT_ENV_PREFIX`. `scripts/generate_prior.py` auto-detects the LuxDiT Python
interpreter and weights layout, so you do not need to switch conda environments for every prior run.
See `LIGHTING_PRIOR.md` for the full prior workflow and `TROUBLESHOOTING.md` for download/authorization
issues.

## 6. Next steps

- Full public IR-HGP with prior:
  `bash train.sh --dataset syn4relight --scene air_baloons --data_root /path/to/Synthetic4Relight`
  (prior is generated automatically on the first run from 8 training views if no cached NPZ exists).
- Explicit no-prior mode:
  `bash train.sh --dataset syn4relight --scene air_baloons --data_root /path/to/Synthetic4Relight --no_prior`
- Released-model inference (way A): see `MODELS.md` for the checkpoint folder layout and
  `render.py`/`relight.py`/`evaluate.py` commands; LuxDiT is not required.
- Benchmarks: Synthetic4Relight/TensoIR data layouts and metric definitions are in `BENCHMARKS.md`.
