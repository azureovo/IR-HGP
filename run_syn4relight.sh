#!/usr/bin/env bash
# One-command Synthetic4Relight benchmark: train (50k geometry + 15k IRGS warm-up + 5k IR-HGP refinement) then official eval.
# Usage: bash run_syn4relight.sh [air_baloons|hotdog|chair|jugs] [--dry_run]
# Common env overrides: DATA_ROOT OUTPUT_ROOT ENV_ROOT GPU NO_PRIOR SKIP_GEOMETRY SKIP_TRAIN REFGS_CKPT PRIOR_NPZ NUM_SAMPLES MAX_VIEWS.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY=0
USER_SCENE=""
for arg in "$@"; do
  case "$arg" in
    --dry_run) DRY=1 ;;
    -h|--help) sed -n '1,4p' "$0"; exit 0 ;;
    air_baloons|hotdog|chair|jugs)
      if [ -n "$USER_SCENE" ]; then
        echo "[run_syn4relight] only one scene may be given" >&2
        exit 2
      fi
      USER_SCENE="$arg"
      ;;
    *) echo "[run_syn4relight] unknown arg: $arg (use env vars for paths/budgets)" >&2; exit 2 ;;
  esac
done
if [ -n "$USER_SCENE" ]; then
  SCENES=("$USER_SCENE")
  EVAL_SCENE="$USER_SCENE"
else
  SCENES=(air_baloons hotdog chair jugs)
  EVAL_SCENE="all"
fi
if [ "${#SCENES[@]}" -gt 1 ] && { [ -n "${REFGS_CKPT:-}" ] || [ -n "${PRIOR_NPZ:-}" ]; }; then
  echo "[run_syn4relight] REFGS_CKPT/PRIOR_NPZ are only allowed with a single scene" >&2
  exit 2
fi
OUTPUT_BASE="${OUTPUT_ROOT:-$HERE/outputs/benchmark_update}"
SCENE_CONFIG_OUTPUT_ROOT="${OUTPUT_BASE%/}/syn4relight_scene_configs"
BASE=(--dataset syn4relight --output_root "$SCENE_CONFIG_OUTPUT_ROOT")
[ -n "${DATA_ROOT:-}" ] && BASE+=(--data_root "$DATA_ROOT")
[ -n "${ENV_ROOT:-}" ] && BASE+=(--env_root "$ENV_ROOT")
[ -n "${GPU:-}" ] && BASE+=(--gpu "$GPU")
if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  for SCENE in "${SCENES[@]}"; do
    case "$SCENE" in
      air_baloons)
        SCENE_ARGS=(--prior_weight 0.01 --prior_lam_dir 0.05 --prior_lam_grad 0.05 --w_patch_chb 0.10)
        ;;
      hotdog)
        SCENE_ARGS=(--prior_weight 0.01 --prior_lam_dir 0.05 --prior_lam_grad 0.05 --envmap_cubemap_lr 0.015)
        ;;
      chair)
        SCENE_ARGS=(--prior_weight 0.0025 --prior_height 64 --prior_early_stop_step 300 --aux_base_color_scale 0.10)
        ;;
      jugs)
        SCENE_ARGS=(--patch_every 3 --w_patch_chb 0.50 --w_patch_dssim 0.25 --fg_extra_rays 256)
        ;;
    esac
    TARGS=("${BASE[@]}" --scene "$SCENE" --test_tuned "${SCENE_ARGS[@]}")
    [ "$DRY" = "1" ] && TARGS+=(--dry_run)
    [ "${NO_PRIOR:-0}" = "1" ] && TARGS+=(--no_prior)
    [ "${SKIP_GEOMETRY:-0}" = "1" ] && TARGS+=(--skip_geometry)
    [ -n "${REFGS_CKPT:-}" ] && TARGS+=(--refgs_ckpt "$REFGS_CKPT")
    [ -n "${PRIOR_NPZ:-}" ] && TARGS+=(--prior_npz "$PRIOR_NPZ")
    bash "$HERE/train.sh" "${TARGS[@]}"
  done
else
  echo "[run_syn4relight] SKIP_TRAIN=1 -> skip training; eval.sh will reuse existing checkpoints and never train"
fi
EARGS=("${BASE[@]}" --scene "$EVAL_SCENE")
[ -n "${NUM_SAMPLES:-}" ] && EARGS+=(--num_samples "$NUM_SAMPLES")
[ -n "${MAX_VIEWS:-}" ] && EARGS+=(--max_views "$MAX_VIEWS")
[ "$DRY" = "1" ] && EARGS+=(--dry_run)
bash "$HERE/eval.sh" "${EARGS[@]}"
