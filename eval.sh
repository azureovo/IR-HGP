#!/usr/bin/env bash
# IR-HGP official-protocol evaluation entrypoint (never trains, never launches stage 1/2).
# Synthetic4Relight defaults to the native IRGS-trunk backend; use --backend legacy for old checkpoints.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${IRHGP_PYTHON:-python3}"
if [ -z "${IRGS_ROOT:-}" ] && [ -d "$HERE/submodules/IRGS" ]; then
  export IRGS_ROOT="$HERE/submodules/IRGS"
fi
export PYTHONPATH="${IRGS_ROOT:-$HERE/submodules/IRGS}:$HERE:${PYTHONPATH:-}"
exec "$PY" "$HERE/scripts/benchmark_eval.py" "$@"
