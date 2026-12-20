#!/usr/bin/env bash
# Unified offline ranking evaluation: reports BOTH candidate scopes (full corpus and sampled).
set -uo pipefail
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd -P)"
PY="${PY:-python}"
export PYTHONNOUSERSITE=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
OUT="${OUT:-$ROOT/output_v2}"
export TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-$ROOT/TencentGR_1k}"
export EVAL_DATA_PATH="${EVAL_DATA_PATH:-$ROOT/TencentGR_1k}"
export TRAIN_CKPT_PATH="$OUT/checkpoints"
export MODEL_OUTPUT_PATH="$OUT/checkpoints"
export TRAIN_LOG_PATH="$OUT/logs"
export EVAL_RESULT_PATH="$OUT/eval_results"
mkdir -p "$TRAIN_LOG_PATH" "$EVAL_RESULT_PATH"

RUN_NAME="${RUN_NAME:-baseline_seed2026_neg1024_T0.07}"
CKPT="${CKPT:-$TRAIN_CKPT_PATH/$RUN_NAME}"
SPLIT="${SPLIT:-test}"
DEV="${DEV:-cuda}"

echo "eval ckpt=$CKPT split=$SPLIT device=$DEV"
"$PY" -u eval_offline.py --ckpt-dir "$CKPT" --split "$SPLIT" --device "$DEV" --full 1 2>&1 \
  | tee "$TRAIN_LOG_PATH/eval_${RUN_NAME}_${SPLIT}.log"
rc=${PIPESTATUS[0]}
echo "rc=$rc"
exit $rc
