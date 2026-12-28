#!/usr/bin/env bash
# IR-HGP environment check / installation helper. Never accepts third-party licences for you.
# Usage:
#   conda activate irhgp
#   bash scripts/install.sh          # install Python dependencies, then verify imports
#   bash scripts/install.sh --check  # verify only (no pip install)
# Set IRHGP_PYTHON=/path/to/env/bin/python when the active interpreter is not `python3`.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${IRHGP_PYTHON:-python3}"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1
echo "[install] repo=$HERE python=$PY"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "[install] ERROR: python interpreter '$PY' not found. Create/activate the environment from environment.yml or set IRHGP_PYTHON." >&2
  exit 1
fi
if [ "$CHECK_ONLY" = "0" ]; then
  if ! "$PY" -c "import torch" >/dev/null 2>&1; then
    echo "[install] ERROR: PyTorch is not importable in '$PY'. Create and activate the environment first:" >&2
    echo "  conda env create -f environment.yml && conda activate irhgp" >&2
    exit 1
  fi
  if [ -f "$HERE/requirements.txt" ]; then
    "$PY" -m pip install -r "$HERE/requirements.txt"
  fi
fi
if [ -z "${IRGS_ROOT:-}" ]; then
  if [ -d "$HERE/submodules/IRGS" ]; then export IRGS_ROOT="$HERE/submodules/IRGS"; fi
fi
if [ -z "${IRGS_ROOT:-}" ] || [ ! -d "$IRGS_ROOT" ]; then
  echo "[install] IRGS checkout not found. Run from the repository root:" >&2
  echo "  git clone https://github.com/LogosIntelligenceLab/IRGS.git submodules/IRGS && cd submodules/IRGS && git checkout c484710c17de48b0ee0097135a01b96aaf917d7f && cd ../.." >&2
  echo "  then build diff-surfel-rasterization / simple-knn / raytracing / surfel_tracer per README.md (Installation) and set IRGS_ROOT." >&2
  exit 1
fi
export IRGS_ROOT
export PYTHONPATH="$IRGS_ROOT:$HERE:${PYTHONPATH:-}"
"$PY" - <<'PY'
import os, subprocess, sys

def _err(msg):
    print("[install] ERROR:", msg, file=sys.stderr); sys.exit(2)

def _have(name):
    dirs = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    if any(os.path.isfile(os.path.join(d, name)) for d in dirs):
        return True
    try:
        out = subprocess.check_output(["ldconfig", "-p"], stderr=subprocess.DEVNULL, text=True)
        return name in out
    except Exception:
        return False

# OptiX runtime files are provided by the driver/OptiX package; check presence, then probe import
# in a child process so a missing runtime produces a clear error rather than a segfault.
if not (_have("libnvoptix.so.1") or _have("libnvoptix.so.550.107.02")):
    _err("OptiX runtime libnvoptix.so.1 not found on LD_LIBRARY_PATH/ldconfig. Install a matching OptiX runtime "
         "(libnvoptix.so.1, libnvidia-rtcore.so, nvoptix.bin) and add its directory to LD_LIBRARY_PATH; "
         "see README.md (Installation).")
probe = subprocess.run([sys.executable, "-c", "import diff_surfel_rasterization, simple_knn, surfel_tracer; print('EXT_OK')"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if probe.returncode != 0 or "EXT_OK" not in probe.stdout:
    _err("IRGS CUDA/OptiX extension import failed (rc=%s): %s; likely OptiX runtime mismatch or missing CUDA extension build; see README.md (Installation)." % (probe.returncode, probe.stdout.strip()[-1200:]))

try:
    import torch
    print("[install] python", sys.version.split()[0], "torch", torch.__version__, "cuda_available", torch.cuda.is_available())
    import scene.light  # noqa: F401
    import irhgp, irhgp.materials.brdf, irhgp.gaussian_renderer.renderer, irhgp.training.trainer, irhgp.training.evaluator
    import irhgp.native.compat, irhgp.native.irgs_runtime, irhgp.native.trainer, irhgp.native.evaluator, irhgp.native.eval_sharded
    assert irhgp.native.irgs_runtime.overlay_files(), "native IRGS overlay files are missing"
    print("[install] IRGS extensions + IR-HGP modules import OK; version", irhgp.__version__)
except Exception as e:
    print("[install] ERROR: import check failed:", type(e).__name__, e, file=sys.stderr)
    print("[install] Build the IRGS CUDA/OptiX extensions and nvdiffrast v0.3.1 per README.md (Installation).", file=sys.stderr)
    sys.exit(3)
PY
echo "[install] OK"
