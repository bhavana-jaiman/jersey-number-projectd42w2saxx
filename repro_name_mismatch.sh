#!/bin/bash
# Usage (in ~/workspace_final/workspace_03_12_2026):
#   bash repro_name_mismatch.sh <ckpt.pth> <path to Testing_WithEmptyJersey>
# Simulates the client's model name "classificier_state" (extra i): renames the state-head keys,
# then runs our test script. With strict=False the state head is NOT loaded (random), so the
# numbers show what the client may be seeing.
CK="$1"; TEST_DIR="$2"
[ -f JerseyTesting_WithState.py ] || { echo "run this inside ~/workspace_final/workspace_03_12_2026"; exit 1; }
[ -f "$CK" ] || { echo "checkpoint not found: $CK"; exit 1; }
[ -d "$TEST_DIR" ] || { echo "test dir not found: $TEST_DIR"; exit 1; }
mkdir -p check_out
export CK PYTHONPATH="$PWD:$PYTHONPATH"
python - <<'PY'
import os, torch
sd = torch.load(os.environ["CK"], map_location="cpu")
new, n = {}, 0
for k, v in sd.items():
    if k.startswith("classifier_state"):
        k = k.replace("classifier_state", "classificier_state", 1); n += 1
    new[k] = v
torch.save(new, "check_out/ckpt_client_names.pth")
print("renamed", n, "state-head tensors -> check_out/ckpt_client_names.pth")
PY
echo "=== test with renamed head (simulates client's naming) ==="
python3 JerseyTesting_WithState.py --checkpoint check_out/ckpt_client_names.pth --test_image_path "$TEST_DIR" 2>&1 | tee check_out/renamed_result.txt | grep "the accuracy"
echo; echo "Compare with the real checkpoint: 2 digit 82.60, state 88.81, state0 82.00, state1 90.50, state2 83.01"
