#!/usr/bin/env bash
# TCGR822 baseline training (fixed). All paths are relative to the copy root;
# /data/TCGR822 is never referenced.
#
# Usage:
#   bash run_baseline.sh
#   PY=/path/to/python bash run_baseline.sh
#   GPUS=1 bash run_baseline.sh
#   EXTRA_ARGS="--max_steps 20" bash run_baseline.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd -P)"

PY="${PY:-python}"
GPUS="${GPUS:-}"
if [ -n "$GPUS" ]; then export CUDA_VISIBLE_DEVICES="$GPUS"; fi   # 只有显式 GPUS=1 时才限制卡号，默认用全部可见卡
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

OUT="${OUT:-$ROOT/output_v2}"
export TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-$ROOT/TencentGR_1k}"
export EVAL_DATA_PATH="${EVAL_DATA_PATH:-$ROOT/TencentGR_1k}"
export TRAIN_CKPT_PATH="$OUT/checkpoints"
export MODEL_OUTPUT_PATH="$OUT/checkpoints"
export TRAIN_LOG_PATH="$OUT/logs"
export TRAIN_TF_EVENTS_PATH="$OUT/logs/tf_events"
export EVAL_RESULT_PATH="$OUT/eval_results"
mkdir -p "$TRAIN_CKPT_PATH" "$TRAIN_LOG_PATH" "$TRAIN_TF_EVENTS_PATH" "$EVAL_RESULT_PATH"

SEED="${SEED:-2026}"
NEG="${NEG:-1024}"
TEMP="${TEMP:-0.07}"
EPOCHS="${EPOCHS:-10}"
BATCH="${BATCH:-32}"
RUN_NAME="${RUN_NAME:-baseline_seed${SEED}_neg${NEG}_T${TEMP}}"
LOG="$TRAIN_LOG_PATH/train_${RUN_NAME}.stdout.log"

echo "=================================================================="
echo " root      : $ROOT"
echo " python    : $PY"
echo " out       : $OUT"
echo " run_name  : $RUN_NAME"
echo " epochs    : $EPOCHS  batch: $BATCH  neg: $NEG  T: $TEMP  seed: $SEED"
echo " gpus      : ${CUDA_VISIBLE_DEVICES:-<all>}"
echo "=================================================================="
date -Is | tee "$LOG"

"$PY" -u main.py \
  --batch_size "$BATCH" \
  --lr 0.001 \
  --num_epochs "$EPOCHS" \
  --hidden_units 64 \
  --num_blocks 4 \
  --num_heads 4 \
  --dropout_rate 0.3 \
  --norm_type rmsnorm \
  --optimizer adamw \
  --weight_decay 0.01 \
  --lr_scheduler cosine \
  --min_lr 1e-6 \
  --clip_norm 1.0 \
  --l2_emb 1e-5 \
  --mm_emb_id 81 \
  --temperature "$TEMP" \
  --num_negatives "$NEG" \
  --seed "$SEED" \
  --device cuda \
  --use_rqvae 0 \
  --deterministic 1 \
  --run_name "$RUN_NAME" \
  $EXTRA_ARGS 2>&1 | tee -a "$LOG"

rc=${PIPESTATUS[0]}
echo "---- train exit code: $rc ----" | tee -a "$LOG"
date -Is | tee -a "$LOG"
echo "weights dir: $TRAIN_CKPT_PATH/$RUN_NAME" | tee -a "$LOG"
exit $rc
