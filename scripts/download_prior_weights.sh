#!/usr/bin/env bash
# Wrapper: runs download_prior_weights.py with the LuxDiT environment Python (needs huggingface_hub).
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${LUXDIT_PYTHON:-}"
if [ -z "$PY" ]; then
  for c in "$HERE/.luxdit_env/bin/python" "$HERE/environments/luxdit/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then PY="python3"; fi
NEED_HF=1
for arg in "$@"; do
  case "$arg" in
    --check-only|--dry-run) NEED_HF=0 ;;
  esac
done
if [ "$NEED_HF" = "1" ] && ! "$PY" -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "[weights] ERROR: huggingface_hub not found in $PY. Run scripts/install_luxdit.sh first or set LUXDIT_PYTHON to the LuxDiT env python." >&2
  exit 1
fi
exec "$PY" "$HERE/scripts/download_prior_weights.py" "$@"
