#!/usr/bin/env bash
# Fair multi-object benchmark: official IRGS vs IR-HGP, 20 fixed test views, NVS + 4 lights, 128/256 samples.
# Environment:
#   REPO_ROOT (default repo root), ABOUT_ROOT, ENV_DIR, SPLITS_ROOT, A_TEMPLATE, B_TEMPLATE,
#   OBJECTS (default "ficus musclecar toaster helmet"), OUT_DIR, NUM_VIEWS (default 20), BUDGETS (default "128 256")
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${IRHGP_PYTHON:-python3}"
REPO_ROOT="${REPO_ROOT:-$HERE}"
ABOUT_ROOT="${ABOUT_ROOT:-$REPO_ROOT/data/AboutData}"
ENV_DIR="${ENV_DIR:-$REPO_ROOT/data/Environment_Maps}"
SPLITS_ROOT="${SPLITS_ROOT:-$REPO_ROOT/data_splits}"
A_TEMPLATE="${A_TEMPLATE:-$REPO_ROOT/outputs/{obj}/A_irgs_irgs10k}"
B_TEMPLATE="${B_TEMPLATE:-$REPO_ROOT/outputs/{obj}/irhgp_10k}"
OBJECTS="${OBJECTS:-ficus musclecar toaster helmet}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/outputs/eval_final}"
NUM_VIEWS="${NUM_VIEWS:-20}"
BUDGETS="${BUDGETS:-128 256}"
read -r -a OBJ_ARR <<< "$OBJECTS"
read -r -a BUD_ARR <<< "$BUDGETS"
if [ -d "$REPO_ROOT/submodules/IRGS" ] && [ -z "${IRGS_ROOT:-}" ]; then export IRGS_ROOT="$REPO_ROOT/submodules/IRGS"; fi
export PYTHONPATH="${IRGS_ROOT:-$REPO_ROOT/submodules/IRGS}:$REPO_ROOT:${PYTHONPATH:-}"
"$PY" "$HERE/eval_all.py" --repo_root "$REPO_ROOT" --about_root "$ABOUT_ROOT" --env_dir "$ENV_DIR" \
  --splits_root "$SPLITS_ROOT" --a_root_template "$A_TEMPLATE" --b_root_template "$B_TEMPLATE" \
  --objects "${OBJ_ARR[@]}" --lights courtyard forest snow sunset --budgets "${BUD_ARR[@]}" \
  --num_views "$NUM_VIEWS" --a_iter 10000 --b_iter 10000 --out_dir "$OUT_DIR"
