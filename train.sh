#!/usr/bin/env bash
# IR-HGP benchmark training entrypoint (Synthetic4Relight / TensoIR / ReCap).
# Stage 1: official IRGS train_refgaussian.py (50000 iterations by default for Syn4/TensoIR).
# Stage 2: existing IR-HGP train.py with configs/{syn4relight,tensoir}.yaml (20000 iterations).
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${IRHGP_PYTHON:-python3}"
if [ -z "${IRGS_ROOT:-}" ] && [ -d "$HERE/submodules/IRGS" ]; then
  export IRGS_ROOT="$HERE/submodules/IRGS"
fi
export PYTHONPATH="${IRGS_ROOT:-$HERE/submodules/IRGS}:$HERE:${PYTHONPATH:-}"
exec "$PY" "$HERE/scripts/benchmark_train.py" "$@"
