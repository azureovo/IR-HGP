#!/usr/bin/env bash
# Preserve the existing ReCap workflow (configs/default.yaml, 10000 iterations, ReCap split format).
# Outputs default to outputs/benchmark_update/recap/<object>/irhgp_10k so existing ReCap outputs are not overwritten.
# Common env overrides: DATA_ROOT OUTPUT_ROOT GPU NO_PRIOR SKIP_GEOMETRY SKIP_TRAIN REFGS_CKPT PRIOR_NPZ NUM_SAMPLES.
# Optional: --dry_run, --help. The full ReCap fair IRGS comparison remains scripts/run_benchmark.sh.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY=0
for arg in "$@"; do
  case "$arg" in
    --dry_run) DRY=1 ;;
    -h|--help) sed -n '1,8p' "$0"; exit 0 ;;
    *) echo "[run_recap] unknown arg: $arg (use env vars for paths/budgets)" >&2; exit 2 ;;
  esac
done
COMMON=(--dataset recap --scene all)
[ -n "${DATA_ROOT:-}" ] && COMMON+=(--data_root "$DATA_ROOT")
[ -n "${OUTPUT_ROOT:-}" ] && COMMON+=(--output_root "$OUTPUT_ROOT")
[ -n "${ENV_ROOT:-}" ] && COMMON+=(--env_root "$ENV_ROOT")
[ -n "${GPU:-}" ] && COMMON+=(--gpu "$GPU")
[ "$DRY" = "1" ] && COMMON+=(--dry_run)
if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  TARGS=("${COMMON[@]}")
  [ "${NO_PRIOR:-0}" = "1" ] && TARGS+=(--no_prior)
  [ "${SKIP_GEOMETRY:-0}" = "1" ] && TARGS+=(--skip_geometry)
  [ -n "${REFGS_CKPT:-}" ] && TARGS+=(--refgs_ckpt "$REFGS_CKPT")
  [ -n "${PRIOR_NPZ:-}" ] && TARGS+=(--prior_npz "$PRIOR_NPZ")
  bash "$HERE/train.sh" "${TARGS[@]}"
else
  echo "[run_recap] SKIP_TRAIN=1 -> skip training; eval.sh will reuse existing checkpoints and never train"
fi
EARGS=("${COMMON[@]}")
[ -n "${NUM_SAMPLES:-}" ] && EARGS+=(--num_samples "$NUM_SAMPLES")
bash "$HERE/eval.sh" "${EARGS[@]}"
