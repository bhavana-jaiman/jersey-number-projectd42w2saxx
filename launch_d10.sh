#!/bin/bash
# Launch D10 training: labels [digit,10], no KD, body crop, lowres, real3 extras.
# Run from ~/workspace_final/workspace_08_12_2026
DATA=$HOME/workspace_final/data
PRE=$HOME/workspace_final/workspace_30_11_2026/checkpoints/29_11_2026/train_28112026_v1/jerseyNumberRecognitior_best.pth
OUT=checkpoints/08_12_2026_D10
LOG=logs/08_12_2026_D10.txt

[ -f jersey_training_state_whole_digit.py ] || { echo "Run this from the workspace_08_12_2026 folder"; exit 1; }
[ -d "$DATA/Training_HCL" ] || { echo "Missing $DATA/Training_HCL"; exit 1; }
[ -d "$DATA/number_labels" ] || { echo "Missing $DATA/number_labels"; exit 1; }
[ -f "$PRE" ] || { echo "Missing pre-trained model $PRE"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists, refusing to overwrite"; exit 1; }

grep -q "int(number_text), 10\]" utils/jersey_new_whole_digit.py || { echo "1-digit label [digit,10] not found in utils/jersey_new_whole_digit.py"; exit 1; }
grep -q "HCL KD" jersey_training_state_whole_digit.py && { echo "KD code still present in training script"; exit 1; }

mkdir -p logs checkpoints
BODY_CROP=1 DIGIT_BOX_DIR=$DATA/number_labels/ LOWRES=1 REAL3_EXTRA=2500 PYTHONPATH="$PWD" \
nohup python -u jersey_training_state_whole_digit.py \
  --epochs 480 --batch_size 16 --sticker_prob 0 \
  --data_config $DATA/Training_HCL/ \
  --pre_trained_model $PRE \
  --output $OUT > $LOG 2>&1 &
echo "Started. Watch with: tail -f $LOG"
