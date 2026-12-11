#!/bin/bash
# Release 2 training launcher (same settings as the run that produced the Release 2 model).
#
# Run it from this code folder; the data is expected in ../data (see README):
#     ./train_release2.sh                      # train from scratch
#     ./train_release2.sh PRETRAINED.pth       # fine-tune from a reference checkpoint
#     ./train_release2.sh PRETRAINED.pth OUT   # ... and choose the output folder
# Use "" for the first argument to train from scratch with a custom output folder.
#
# Settings: labels [digit,10] for 1-digit numbers, body crop, low-res augmentation,
# 2,500 extra 3-digit samples per epoch, no sticker augmentation, batch size 16.
set -e
cd "$(dirname "$0")"

PRE="${1:-}"
OUT="${2:-checkpoints/release2_run}"
DATA="$(cd ../data 2>/dev/null && pwd)" || { echo "Missing ../data folder (see README)"; exit 1; }
LOG="logs/$(basename "$OUT").txt"

[ -f jerseyNumberRecognitior_Training.py ] || { echo "Run this from the code folder"; exit 1; }
[ -d "$DATA/Training_HCL" ]   || { echo "Missing $DATA/Training_HCL"; exit 1; }
[ -d "$DATA/number_labels" ]  || { echo "Missing $DATA/number_labels"; exit 1; }
[ -d "$DATA/validation" ]     || { echo "Missing $DATA/validation"; exit 1; }
[ -z "$PRE" ] || [ -f "$PRE" ] || { echo "Missing pre-trained model $PRE"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists, refusing to overwrite"; exit 1; }

# sanity checks on the code
grep -q "int(number_text), 10\]" utils/jersey_dataset.py || { echo "1-digit label [digit,10] not found in utils/jersey_dataset.py"; exit 1; }
grep -q "HCL KD" jerseyNumberRecognitior_Training.py && { echo "KD code still present in training script"; exit 1; }

PRE_ARG=""
[ -z "$PRE" ] || PRE_ARG="--pre_trained_model $PRE"

mkdir -p logs checkpoints
echo "Training; log: $LOG"
BODY_CROP=1 DIGIT_BOX_DIR="$DATA/number_labels/" LOWRES=1 REAL3_EXTRA=2500 PYTHONPATH="$PWD" \
python -u jerseyNumberRecognitior_Training.py \
  --epochs 480 --batch_size 16 --sticker_prob 0 \
  --data_config "$DATA/Training_HCL/" \
  $PRE_ARG \
  --output "$OUT" 2>&1 | tee "$LOG"
