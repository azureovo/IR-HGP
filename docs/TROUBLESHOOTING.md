# Troubleshooting (public IR-HGP setup)

Run `python scripts/check_environment.py` first; it reports IR-HGP imports, CUDA/OptiX, IRGS_ROOT,
LuxDiT environment/repo, and weight layout, and prints next steps. Use `bash scripts/install.sh --check`
for the main environment only.

## Environment creation / pip

- **`conda env create` fails with a libmamba/plugin error or never resolves.**
  Use a clean conda/mamba/micromamba installation (Python 3.8 environment matching `environment.yml`),
  or create a prefix with micromamba. `environment.yml` is the source of truth for Python/PyTorch/CUDA.
- **`pip install` reports no matching version / HTTP 403 for a mirror.**
  The repository does not configure a mirror. Use the official index or a mirror reachable from your
  network (`PIP_INDEX_URL=...`), and check proxy settings. If a mirror lacks a wheel, try the official
  PyPI or download wheels on a connected machine and use `--find-links`.
- **OpenEXR build failure on older GCC (e.g. `vpdpbusd`).**
  `requirements.txt` pins `OpenEXR==3.4.9`; ensure you use the updated file and a wheel, not an
  unpinned OpenEXR sdist. `pip install --only-binary=:all: OpenEXR==3.4.9` can confirm.
- **`ModuleNotFoundError: kornia / mediapy / skimage / ninja` during stage 1 or HVD.**
  These are now in `requirements.txt`/`environment.yml`; run `bash scripts/install.sh` inside the
  activated `irhgp` environment.

## CUDA extensions / CMake

- **`CMake 3.18 or higher is required` (surfel_tracer).**
  Install a newer CMake (`cmake>=3.18`) or use a conda/mamba env with cmake; do not use system CMake
  3.5 on older Ubuntu images.
- **CMake error `Could not find CUDA library root` (CMake 4).**
  Pass explicit flags (see `INSTALLATION.md`):
  `-DCUDAToolkit_ROOT=$CUDA_HOME -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DTCNN_CUDA_ARCHITECTURES=86`.
- **Build fails with `optix_ptx.h: No such file or directory`.**
  The CMake configure step for `surfel_tracer` failed earlier; fix CMake/CUDA configure, remove
  `submodules/IRGS/submodules/surfel_tracer/build`, rerun cmake+make, then `pip install submodules/surfel_tracer`.
- **Runtime JIT error `cudaStreamIsCapturing was not declared` / `cudaStreamCreate` in nvdiffrast's
  `torch_bindings.cpp` (first training step).**
  `CUDA_HOME` was not set or CUDA's headers/bin were not on `PATH` when the runtime extension was
  compiled. Export `CUDA_HOME=/usr/local/cuda-11.8` and prepend `$CUDA_HOME/bin` to `PATH` before
  running training/eval (or install matching headers and rebuild nvdiffrast 0.3.1).
- **Link/loader errors mixing glibc versions or `__sigtimedwait/GLIBC_PRIVATE` during extension build.**
  Do not mix a custom/newer glibc runtime (`LD_LIBRARY_PATH`/patched interpreter) into the compile/link
  step. Build extensions in the standard activated environment first, then apply any OS-specific
  runtime compatibility for runtime use. On Ubuntu 16.04 (glibc 2.23), open3d 0.13 needs a newer
  glibc (>=2.27) and modern OpenGL; use a newer container/OS or an isolated runtime, not a host-wide change.
- **Importing `surfel_tracer` segfaults or reports missing `libnvoptix.so.1` / OptiX.**
  The host driver package may not include the OptiX runtime. Obtain the matching
  `libnvoptix.so.1`, `libnvidia-rtcore.so*`, and `nvoptix.bin` (NVIDIA driver package or OptiX SDK),
  put them in one directory, and add it to `LD_LIBRARY_PATH` **in addition to** standard CUDA libs.
  `scripts/install.sh` and `check_environment.py` preflight OptiX before importing `surfel_tracer`
  and print an actionable error instead of crashing. Do not redistribute those files in the repo.
- **`undefined symbol: nvrtcGetCUBIN` / cuDNN loads an old system libnvrtc at runtime.**
  A stale system `libnvrtc.so` is being picked up. Ensure your environment's `lib` directory comes
  first in `LD_LIBRARY_PATH` (or create env-local `libnvrtc.so -> libnvrtc.so.11.2` and
  `libnvrtc-builtins.so -> libnvrtc-builtins.so.11.8` symlinks when using CUDA 11.8 wheels). Test with
  `python -c "import torch; m=torch.nn.Conv2d(3,3,1).cuda(); print(m(torch.randn(1,3,8,8,device='cuda')).shape)"`.
- **Multiple GPUs / wrong device selected.**
  IR-HGP no longer forces `CUDA_VISIBLE_DEVICES=0` in child jobs or prior generation. Export a
  physical GPU UUID explicitly before running:
  `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-xxxxxxxx-...`
  (or use `--gpu <id/uuid>` with `train.sh`). Numeric indices can reorder on heterogeneous hosts.

## LuxDiT public prior

- **`LuxDiT setup incomplete: missing weight file ...`**
  Run `bash scripts/download_prior_weights.sh` (it creates the canonical `weights/LuxDiT/...` and
  `weights/CogVideoX-5b-I2V/...` layout). Running LuxDiT's `hf download nvidia/LuxDiT --local-dir
  checkpoints` directly creates a flat layout and downloads unnecessary video weights; `luxdit_paths.py`
  accepts flat layouts with a hint, but the canonical layout is recommended. Confirm with
  `python scripts/check_environment.py`.
- **`huggingface_hub: 401/403/gated` or connection timeout.**
  Verify you can reach `huggingface.co`; visit model pages (`nvidia/LuxDiT`, `zai-org/CogVideoX-5b-I2V`)
  and accept terms if prompted, then `hf auth login` (never put tokens in files). If your network
  requires a proxy/mirror, set it explicitly (`HTTPS_PROXY`, or your own `HF_ENDPOINT`); the repo does
  not force a mirror. `THUDM/CogVideoX-5b-I2V` is an alias redirecting to `zai-org/CogVideoX-5b-I2V`.
- **`LUXDIT_PYTHON` is the IR-HGP python, or imports fail (`diffusers`/`transformers`/`omegaconf`).**
  LuxDiT needs its own Python 3.10 environment (PyTorch 2.4.x + CUDA 11.8). Run
  `bash scripts/install_luxdit.sh`; it writes `./.luxdit_env`. `generate_prior.py` auto-detects
  `$LUXDIT_PYTHON`, `./.luxdit_env`, `./environments/luxdit`, or a conda env named `luxdit`.
- **`--no_prior` was not passed and training stops saying prior is missing.**
  This is intentional: the public scripts do not silently disable a requested prior. Either install
  LuxDiT/weights and generate the prior, or pass `--no_prior` explicitly for the ablation.
- **Bad/black/rotated prior maps.**
  `build_prior_manifest.py` validates finite/non-black maps and cross-view consistency; `fuse_prior.py`
  requires >=2 valid views. LuxDiT's `hdr_merger.py` already rolls/flips EXRs to camera-forward centre;
  IR-HGP expects that convention (`prior_center="+Z"`, `docs/luxdit_basis_calibration.json`). Do not
  add another roll/flip; check generated EXRs have finite positive values and normal dynamic range.

## Checkpoints, resume, and evaluation

- **Training completes but wrapper says `expected final outputs were not saved` or resume cannot find state.**
  The public trainer writes `<model_dir>/point_cloud/iteration_N/training_state.pt` (plus
  `<model_dir>/chkpntN.pth`). `benchmark_train.py` now checks that actual path (and accepts a legacy
  root `training_state.pt` if present), and `--resume` / `--resume_checkpoint` selects the latest
  intermediate state instead of only looking for a root final file. Automatic selection never returns
  an iteration above the configured target; for a legacy root state the stored `iteration` is
  verified, and resuming also checks that the checkpoint is below the configured end iteration.
- **Resume iterations skip or exceed the configured budget.**
  Fixed: resumed runs compute `iteration = checkpoint_iteration + (step_local - checkpoint_step)`;
  resuming 5000/10000/15000 continues at 5001/10001/15001 and ends at the configured total (including
  finetune `start_iteration` offsets). Fresh runs are unchanged.
- **CUDA/PyTorch version mismatch (e.g. torch 2.0.0 vs 2.0.1).**
  Main IR-HGP env is tested with torch 2.0.1+cu118/Python 3.8; LuxDiT env with PyTorch 2.4.1/Python
  3.10. Keep them separate; do not install LuxDiT requirements into the IR-HGP env.
