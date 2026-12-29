#!/usr/bin/env bash
# Install the public LuxDiT backend in its own Python environment (separate from IR-HGP).
# Public sources: https://github.com/nv-tlabs/LuxDiT (tested commit a191884) and PyTorch 2.4.x + CUDA 11.8.
# Never accepts third-party licences for you; never forces a package mirror; reuses an existing prefix if present.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${LUXDIT_REPO:-$HERE/third_party/LuxDiT}"
PREFIX="${LUXDIT_ENV_PREFIX:-$HERE/.luxdit_env}"
COMMIT="${LUXDIT_COMMIT:-a191884afbd757bab546bb01f2eaa967fb80b375}"
WITH_GRADIO=0
DO_CLONE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    --commit) COMMIT="$2"; shift 2 ;;
    --python) PREFIX="$(cd "$(dirname "$2")/.." && pwd)"; shift 2 ;;
    --with-gradio) WITH_GRADIO=1; shift ;;
    --skip-clone) DO_CLONE=0; shift ;;
    -h|--help) sed -n '1,8p' "$0"; exit 0 ;;
    *) echo "[luxdit-install] unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$(dirname "$REPO")"
REPO="$(cd "$(dirname "$REPO")" && pwd)/$(basename "$REPO")"
if [ "$DO_CLONE" = "1" ] && [ ! -d "$REPO/.git" ]; then
  echo "[luxdit-install] cloning https://github.com/nv-tlabs/LuxDiT.git -> $REPO"
  git clone https://github.com/nv-tlabs/LuxDiT.git "$REPO"
fi
if [ -d "$REPO/.git" ]; then
  CUR="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || true)"
  if [ "$CUR" != "$COMMIT" ]; then
    if git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
      echo "[luxdit-install] checkout tested LuxDiT commit $COMMIT"
      git -C "$REPO" checkout "$COMMIT"
    else
      echo "[luxdit-install] WARNING: commit $COMMIT not found in $REPO (current $CUR); continuing with current checkout." >&2
    fi
  fi
fi
if [ ! -f "$REPO/inference_luxdit.py" ] || [ ! -f "$REPO/hdr_merger.py" ]; then
  echo "[luxdit-install] ERROR: $REPO is not a LuxDiT checkout (missing inference_luxdit.py/hdr_merger.py)" >&2
  exit 1
fi
if [ ! -x "$PREFIX/bin/python" ]; then
  echo "[luxdit-install] creating Python 3.10 environment at $PREFIX"
  if command -v micromamba >/dev/null 2>&1; then
    micromamba create -y -p "$PREFIX" -c conda-forge python=3.10 pip
  elif command -v mamba >/dev/null 2>&1; then
    mamba create -y -p "$PREFIX" -c conda-forge python=3.10 pip
  elif command -v conda >/dev/null 2>&1; then
    conda create -y -p "$PREFIX" -c conda-forge python=3.10 pip
  else
    echo "[luxdit-install] ERROR: micromamba/mamba/conda not found. Create a Python 3.10 env yourself and pass --python /path/to/env/bin/python." >&2
    exit 1
  fi
fi
PY="$PREFIX/bin/python"
if ! "$PY" -c "import torch, torchvision" >/dev/null 2>&1; then
  echo "[luxdit-install] installing PyTorch 2.4.1 + torchvision 0.19.1 (CUDA 11.8) into $PREFIX"
  if command -v micromamba >/dev/null 2>&1; then
    micromamba install -y -p "$PREFIX" -c pytorch -c nvidia -c conda-forge pytorch=2.4.1 torchvision=0.19.1 cudatoolkit=11.8
  elif command -v mamba >/dev/null 2>&1; then
    mamba install -y -p "$PREFIX" -c pytorch -c nvidia -c conda-forge pytorch=2.4.1 torchvision=0.19.1 cudatoolkit=11.8
  elif command -v conda >/dev/null 2>&1; then
    conda install -y -p "$PREFIX" -c pytorch -c nvidia -c conda-forge pytorch=2.4.1 torchvision=0.19.1 cudatoolkit=11.8
  else
    "$PY" -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
  fi
fi
REQ_TMP="$(mktemp)"
CONSTRAINTS_TMP="$(mktemp)"
trap 'rm -f "$REQ_TMP" "$CONSTRAINTS_TMP"' EXIT
if [ "$WITH_GRADIO" = "1" ]; then
  cp "$REPO/requirements.txt" "$REQ_TMP"
else
  grep -v -E '^[[:space:]]*gradio([[:space:]]|==|$)' "$REPO/requirements.txt" > "$REQ_TMP" || true
fi
cat > "$CONSTRAINTS_TMP" <<'EOF'
opencv-python==4.11.0.86
OpenEXR==3.4.9
EOF
echo "[luxdit-install] installing LuxDiT requirements (gradio=$WITH_GRADIO; pinned opencv-python==4.11.0.86, OpenEXR==3.4.9)"
"$PY" -m pip install -c "$CONSTRAINTS_TMP" -r "$REQ_TMP"
echo "[luxdit-install] verifying imports"
"$PY" - <<'PY'
import torch, diffusers, transformers, accelerate, peft, omegaconf, cv2, imageio, mediapy
print("[luxdit-install] torch", torch.__version__, "torchvision", __import__("torchvision").__version__,
      "diffusers", diffusers.__version__, "transformers", transformers.__version__,
      "accelerate", accelerate.__version__, "peft", peft.__version__)
print("[luxdit-install] cuda_available", torch.cuda.is_available())
PY
echo "[luxdit-install] OK"
echo "[luxdit-install] LuxDiT repo : $REPO"
echo "[luxdit-install] LuxDiT python: $PY"
echo "[luxdit-install] next: bash scripts/download_prior_weights.sh --weights-dir ${LUXDIT_WEIGHTS:-$HERE/weights}"
