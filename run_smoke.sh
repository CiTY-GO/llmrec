#!/usr/bin/env bash
# Smoke test: exercise the whole chain (load -> time split -> negative sampling ->
# forward/backward -> eval -> artifacts) with a tiny run, in its own run_name.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd -P)"
PY="${PY:-python}"
# 不主动改动 CUDA_VISIBLE_DEVICES；想只跑某张卡就用 CUDA_VISIBLE_DEVICES=n bash run_smoke.sh
export PYTHONNOUSERSITE=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
OUT="${OUT:-$ROOT/output_v2}"
export TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-$ROOT/TencentGR_1k}"
export TRAIN_CKPT_PATH="$OUT/checkpoints"
export TRAIN_LOG_PATH="$OUT/logs"
export TRAIN_TF_EVENTS_PATH="$OUT/logs/tf_events"
export EVAL_RESULT_PATH="$OUT/eval_results"
mkdir -p "$TRAIN_CKPT_PATH" "$TRAIN_LOG_PATH" "$EVAL_RESULT_PATH"

DEV="${DEV:-cpu}"
if [ "$DEV" = "cuda" ]; then DEVARG=cuda; else DEVARG=cpu; fi
echo "smoke device=$DEVARG"

"$PY" -u main.py \
  --batch_size 8 --num_epochs 1 --num_blocks 2 --num_heads 2 --hidden_units 32 \
  --num_negatives 64 --max_steps 6 --device "$DEVARG" --deterministic 1 \
  --run_name smoke_$DEVARG --eval_full 1 2>&1 | tail -40
rc=${PIPESTATUS[0]}
echo "smoke rc=$rc"
exit $rc
