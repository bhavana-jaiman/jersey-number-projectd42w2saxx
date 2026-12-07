#!/bin/bash
# Usage (in ~/workspace_final/workspace_03_12_2026):
#   bash check_all.sh <new_best.pth> <path to Testing_WithEmptyJersey>
# Runs: (1) resize grep  (2) 96x96 probe in training  (3) 96x96 probe in test  (4) real test accuracy
CKPT="$1"; TEST_DIR="$2"
REF=$HOME/workspace_final/workspace_30_11_2026/checkpoints/29_11_2026/train_28112026_v1/jerseyNumberRecognitior_best.pth
LAB=$HOME/workspace_bhavana/data/number_labels/
TRAIN=$HOME/workspace_bhavana/data/Training_HCL/
if [ -z "$CKPT" ] || [ -z "$TEST_DIR" ]; then echo "usage: bash check_all.sh <ckpt.pth> <Testing_WithEmptyJersey dir>"; exit 1; fi
[ -f JerseyTesting_WithState.py ] || { echo "run this inside ~/workspace_final/workspace_03_12_2026"; exit 1; }
export PYTHONPATH="$PWD:$PYTHONPATH"
[ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }
[ -d "$TEST_DIR" ] || { echo "test dir not found: $TEST_DIR"; exit 1; }
OUT=check_all_out; mkdir -p $OUT

cat > $OUT/shape_probe.py <<'PY'
import sys, runpy, torch
seen = set()
first = []
orig = torch.nn.Conv2d.forward
def fwd(self, x):
    if not first:
        first.append(self)          # the first conv ever called = the network stem
    s = tuple(x.shape[1:])
    if self is first[0] and s not in seen:
        seen.add(s)
        print("[probe] model input (C,H,W) =", s, "batch", x.shape[0], flush=True)
    return orig(self, x)
torch.nn.Conv2d.forward = fwd
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
PY

echo "===== 1. where the resize / 96 appears in the code ====="
grep -n "96\|Resize\|resize\|interpolate" utils/jersey_new_whole_digit.py jersey_training_state_whole_digit.py JerseyTesting_WithState.py | tee $OUT/1_grep.txt

echo; echo "===== 2. TRAINING input shape (BODY_CROP=1, 1 epoch, stops itself after 7 min) ====="
BODY_CROP=1 DIGIT_BOX_DIR=$LAB timeout 420 python -u $OUT/shape_probe.py jersey_training_state_whole_digit.py \
  --epochs 1 --batch_size 16 --sticker_prob 0 --data_config $TRAIN --pre_trained_model $REF --output $HOME/bc_dry \
  > $OUT/2_train_full.txt 2>&1
grep "\[probe\]\|body-crop\|Error" $OUT/2_train_full.txt | tee $OUT/2_train_shapes.txt

echo; echo "===== 3. TEST-script input shape ====="
python3 $OUT/shape_probe.py JerseyTesting_WithState.py --checkpoint "$CKPT" --test_image_path "$TEST_DIR" \
  > $OUT/3_test_probe_full.txt 2>&1
grep "\[probe\]\|Error" $OUT/3_test_probe_full.txt | tee $OUT/3_test_shapes.txt

echo; echo "===== 4. REAL test accuracy (the numbers to report) ====="
N=$(ls "$TEST_DIR"/images 2>/dev/null | wc -l)
echo "images in test folder: $N (expect 2386)"
[ "$N" != "2386" ] && echo "WARNING: this is NOT Testing_WithEmptyJersey - do not report these numbers to the client"
python3 JerseyTesting_WithState.py --checkpoint "$CKPT" --test_image_path "$TEST_DIR" 2>&1 | tee $OUT/4_test_result.txt | tail -40

echo; echo "Done. Send me: $OUT/1_grep.txt, $OUT/2_train_shapes.txt, $OUT/3_test_shapes.txt and the last lines of $OUT/4_test_result.txt"
