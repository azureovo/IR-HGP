#!/usr/bin/env bash
# One-command IR-HGP pipeline: geometry init (auto if missing) -> optional public prior -> train -> render -> relight -> evaluate.
# Usage: bash scripts/run_pipeline.sh --dataset DATASET --output OUTPUT [--config configs/default.yaml]
#        [--refgs_ckpt REFGS.pth] [--prior_npz PRIOR.npz] [--no_prior] [--relight_env LIGHT.hdr]
#        [--relight_source PATH] [--gt_env ENV.hdr] [--iterations N] [--split test] [--num_samples 128]
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${IRHGP_PYTHON:-python3}"
DATASET="${DATASET:-}"; OUTPUT="${OUTPUT:-}"; CONFIG="${CONFIG:-$HERE/configs/default.yaml}"
REFGS="${REFGS_CKPT:-}"; PRIOR="${PRIOR_NPZ:-}"; NO_PRIOR="${NO_PRIOR:-0}"
RELIGHT_ENV="${RELIGHT_ENV:-}"; RELIGHT_SOURCE="${RELIGHT_SOURCE:-}"; GT_ENV="${GT_ENV:-}"
ITER="${ITERATIONS:-}"; SPLIT="${SPLIT:-test}"; SAMPLES="${SAMPLES:-128}"
while [ $# -gt 0 ]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2;; --output) OUTPUT="$2"; shift 2;;
    --config) CONFIG="$2"; shift 2;; --refgs_ckpt) REFGS="$2"; shift 2;;
    --prior_npz) PRIOR="$2"; shift 2;; --no_prior) NO_PRIOR=1; shift;;
    --relight_env) RELIGHT_ENV="$2"; shift 2;; --relight_source) RELIGHT_SOURCE="$2"; shift 2;;
    --gt_env) GT_ENV="$2"; shift 2;; --iterations) ITER="$2"; shift 2;;
    --split) SPLIT="$2"; shift 2;; --num_samples) SAMPLES="$2"; shift 2;;
    -h|--help) sed -n '1,8p' "$0"; exit 0;;
    *) echo "unknown arg: $1"; exit 2;;
  esac
done
[ -n "$DATASET" ] && [ -n "$OUTPUT" ] || { echo "need --dataset and --output"; exit 2; }
if [ -d "$HERE/submodules/IRGS" ] && [ -z "${IRGS_ROOT:-}" ]; then export IRGS_ROOT="$HERE/submodules/IRGS"; fi
export PYTHONPATH="${IRGS_ROOT:-$HERE/submodules/IRGS}:$HERE:${PYTHONPATH:-}"
TRAIN_ARGS=(-s "$DATASET" -m "$OUTPUT" --config "$CONFIG")
[ -n "$REFGS" ] && TRAIN_ARGS+=(--refgs_ckpt "$REFGS")
[ "$NO_PRIOR" = "1" ] && TRAIN_ARGS+=(--prior_mode none) || { [ -n "$PRIOR" ] && TRAIN_ARGS+=(--prior_npz "$PRIOR"); }
[ -n "$ITER" ] && TRAIN_ARGS+=(--iterations "$ITER")
if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  echo "[pipeline] training"
  "$PY" "$HERE/train.py" "${TRAIN_ARGS[@]}"
else
  echo "[pipeline] SKIP_TRAIN=1 -> reuse existing output $OUTPUT"
fi
echo "[pipeline] render $SPLIT"
"$PY" "$HERE/render.py" -s "$DATASET" -m "$OUTPUT" --split "$SPLIT" --num_samples "$SAMPLES" --save_images 3
if [ -n "$RELIGHT_ENV" ]; then
  echo "[pipeline] relight with $RELIGHT_ENV"
  ARGS=(-s "$DATASET" -m "$OUTPUT" --env "$RELIGHT_ENV" --relight_split "$SPLIT" --num_samples "$SAMPLES" --save_images 3)
  [ -n "$RELIGHT_SOURCE" ] && ARGS+=(--relight_source_path "$RELIGHT_SOURCE")
  "$PY" "$HERE/relight.py" "${ARGS[@]}"
fi
echo "[pipeline] evaluate"
EVAL_ARGS=(-s "$DATASET" -m "$OUTPUT" --split "$SPLIT" --num_samples "$SAMPLES" --save_images 3)
if [ -n "$RELIGHT_ENV" ]; then
  EVAL_ARGS+=(--relight_env_path "$RELIGHT_ENV" --relight_split "$SPLIT")
  [ -n "$RELIGHT_SOURCE" ] && EVAL_ARGS+=(--relight_source_path "$RELIGHT_SOURCE")
fi
[ -n "$GT_ENV" ] && EVAL_ARGS+=(--gt_env_path "$GT_ENV")
"$PY" "$HERE/evaluate.py" "${EVAL_ARGS[@]}"
echo "[pipeline] done"
