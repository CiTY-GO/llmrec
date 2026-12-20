#!/usr/bin/env bash
# Inference / retrieval artifacts: rebuild the missing predict files, then run inference.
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
DEV="${DEV:-cuda}"

echo "== 1) rebuild predict files =="
"$PY" -u make_predict_files.py --device cpu 2>&1 | tee "$TRAIN_LOG_PATH/make_predict.log"
rc1=${PIPESTATUS[0]}
echo "== 2) inference / retrieval =="
"$PY" -u infer.py --ckpt-dir "$CKPT" --device "$DEV" 2>&1 | tee "$TRAIN_LOG_PATH/infer_${RUN_NAME}.log"
rc2=${PIPESTATUS[0]}
echo "make_predict rc=$rc1  infer rc=$rc2"
exit $(( rc1 + rc2 ))
