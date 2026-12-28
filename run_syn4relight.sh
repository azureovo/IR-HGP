#!/usr/bin/env bash
# One-command Synthetic4Relight benchmark: train (50k geometry + 15k IRGS warm-up + 5k IR-HGP refinement) then official eval.
# Common env overrides: DATA_ROOT OUTPUT_ROOT ENV_ROOT GPU NO_PRIOR SKIP_GEOMETRY SKIP_TRAIN REFGS_CKPT PRIOR_NPZ NUM_SAMPLES MAX_VIEWS.
# Optional: --dry_run (prints commands/budgets without running anything), --help.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY=0
for arg in "$@"; do
  case "$arg" in
    --dry_run) DRY=1 ;;
    -h|--help) sed -n '1,8p' "$0"; exit 0 ;;
    *) echo "[run_syn4relight] unknown arg: $arg (use env vars for paths/budgets)" >&2; exit 2 ;;
  esac
done
COMMON=(--dataset syn4relight --scene all)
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
  echo "[run_syn4relight] SKIP_TRAIN=1 -> skip training; eval.sh will reuse existing checkpoints and never train"
fi
EARGS=("${COMMON[@]}")
[ -n "${NUM_SAMPLES:-}" ] && EARGS+=(--num_samples "$NUM_SAMPLES")
[ -n "${MAX_VIEWS:-}" ] && EARGS+=(--max_views "$MAX_VIEWS")
bash "$HERE/eval.sh" "${EARGS[@]}"
