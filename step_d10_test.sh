#!/bin/bash
# Run in the training folder (workspace_08_12_2026).
# 1) Test script: 1-digit target [-100, digit] -> [digit, 10]
# 2) Prints the label/loss lines I need for the training-side edit into d10_info.txt
F=JerseyTesting_WithState.py
OUT=d10_info.txt

if [ ! -f "$F" ]; then echo "ABORT: $F not found. Run this in the training folder."; exit 1; fi
if grep -q "\[jersey_number\[0\], 10\]" "$F"; then
  echo "Already changed: $F already has [jersey_number[0], 10]. Nothing to do."
else
  if ! grep -q "jersey_number = \[-100, jersey_number\[0\]\]" "$F"; then
    echo "ABORT: the old line was not found in $F (expected: jersey_number = [-100, jersey_number[0]])"; exit 1
  fi
  [ -f "$F.bak_d10" ] || cp "$F" "$F.bak_d10"
  sed -i 's/jersey_number = \[-100, jersey_number\[0\]\]/jersey_number = [jersey_number[0], 10]/' "$F"
  sed -i "s/# match training's masking convention: digit_1 is masked (-100)/# 1-digit jersey: target is [digit, 10] (class 10 in digit 2 = no second digit)/" "$F"
  sed -i "s/# sits in slot 1 and lines up with the label \[-100, digit\]/# digit in slot 0, class 10 in slot 1/" "$F"
  echo "changed $F (backup: $F.bak_d10)"
fi

echo "--- check: old line must be gone, new line present ---"
grep -n -E "\[jersey_number\[0\], 10\]|\[-100, jersey_number\[0\]\]" "$F"
python -m py_compile "$F" && echo "compile OK"

{
  echo "=== IGNORE_INDEX in dataset ==="
  grep -n "IGNORE_INDEX" utils/jersey_new_whole_digit.py
  echo "=== label building in dataset ==="
  grep -n -E "digit_number_labels|digit_labels|number_text\[" utils/jersey_new_whole_digit.py | head -40
  echo "=== loss ignore_index ==="
  grep -n -E "ignore_index|CrossEntropy|cross_entropy" utils/lossWithState.py | head -20
} > "$OUT" 2>&1
echo "wrote $OUT  (send me its content)"
