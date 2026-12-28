#!/usr/bin/env bash
# IR-HGP benchmark training entrypoint (Synthetic4Relight / TensoIR / ReCap).
# Stage 1: official IRGS train_refgaussian.py (50000 iterations by default for Syn4/TensoIR).
# Synthetic4Relight: native IRGS-trunk backend (15k IRGS warm-up + 5k IR-HGP refinement; 20k stage-2 total).
# TensoIR/ReCap: existing IR-HGP trainer with configs/{tensoir,default}.yaml.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${IRHGP_PYTHON:-python3}"
if [ -z "${IRGS_ROOT:-}" ] && [ -d "$HERE/submodules/IRGS" ]; then
  export IRGS_ROOT="$HERE/submodules/IRGS"
fi
export PYTHONPATH="${IRGS_ROOT:-$HERE/submodules/IRGS}:$HERE:${PYTHONPATH:-}"
exec "$PY" "$HERE/scripts/benchmark_train.py" "$@"
