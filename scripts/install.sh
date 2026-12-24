#!/usr/bin/env bash
# IR-HGP environment check / installation helper. Never accepts third-party licences for you.
# Set IRHGP_PYTHON=/path/to/env/bin/python when the active interpreter is not `python3`.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${IRHGP_PYTHON:-python3}"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1
echo "[install] repo=$HERE python=$PY"
if [ "$CHECK_ONLY" = "0" ] && [ -f "$HERE/requirements.txt" ]; then
  "$PY" -m pip install -r "$HERE/requirements.txt"
fi
if [ -z "${IRGS_ROOT:-}" ]; then
  if [ -d "$HERE/submodules/IRGS" ]; then export IRGS_ROOT="$HERE/submodules/IRGS"; fi
fi
if [ -z "${IRGS_ROOT:-}" ] || [ ! -d "$IRGS_ROOT" ]; then
  echo "[install] IRGS checkout not found. Run:"
  echo "  git clone https://github.com/LogosIntelligenceLab/IRGS.git submodules/IRGS && cd submodules/IRGS && git checkout c484710"
  echo "  then build diff-surfel-rasterization / surfel_tracer / raytracing per upstream instructions and set IRGS_ROOT."
  exit 1
fi
export IRGS_ROOT
export PYTHONPATH="$IRGS_ROOT:$HERE:${PYTHONPATH:-}"
"$PY" - <<'PY'
import os, sys, torch
print("[install] python", sys.version.split()[0], "torch", torch.__version__, "cuda_available", torch.cuda.is_available())
import diff_surfel_rasterization, surfel_tracer, scene.light
import irhgp, irhgp.materials.brdf, irhgp.gaussian_renderer.renderer, irhgp.training.trainer, irhgp.training.evaluator
print("[install] IRGS extensions + IR-HGP modules import OK; version", irhgp.__version__)
PY
echo "[install] OK (set LD_LIBRARY_PATH with matching OptiX libs if libnvoptix.so.1 is missing)."
