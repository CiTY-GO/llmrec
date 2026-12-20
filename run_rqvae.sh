#!/usr/bin/env bash
# Optional: build RQ-VAE semantic ids (only needed with --use_rqvae 1).
# Output: <root>/rqvae/{semantic_id.json,stats.json,rqvae.pt}
set -uo pipefail
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd -P)"
PY="${PY:-python}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
OUT="${OUT:-$ROOT/output_v2}"
DATA="${TRAIN_DATA_PATH:-$ROOT/TencentGR_1k}"
mkdir -p "$OUT/logs"
LEVELS="${LEVELS:-3}"
CB="${CB:-256}"
STEPS="${STEPS:-150}"
MAXITEMS="${MAXITEMS:-0}"
DEV="${DEV:-cpu}"

echo "RQ-VAE: levels=$LEVELS codebook=$CB steps=$STEPS maxitems=$MAXITEMS device=$DEV"
"$PY" -u rqvae_semantic_id.py \
  --data-dir "$DATA" \
  --out-dir "$ROOT/rqvae" \
  --feature-id 81 --levels "$LEVELS" --codebook-size "$CB" \
  --steps "$STEPS" --max-items "$MAXITEMS" --device "$DEV" --seed 2026 2>&1 \
  | tee "$OUT/logs/rqvae_train.log"
rc=${PIPESTATUS[0]}
echo "rc=$rc"
exit $rc
