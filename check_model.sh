#!/bin/bash
# Usage (in ~/workspace_final/workspace_03_12_2026):
#   bash check_model.sh [checkpoint.pth]
# Writes everything to check_model_out.txt
CK="${1:-checkpoints/05_12_2026_EXP2/train_04122026_v1/jerseyNumberRecognitior_best.pth}"
[ -f JerseyTesting_WithState.py ] || { echo "run this inside ~/workspace_final/workspace_03_12_2026"; exit 1; }
[ -f "$CK" ] || { echo "checkpoint not found: $CK"; exit 1; }
export CK
{
echo "=== 1. md5 of the checkpoint ==="
md5sum "$CK"
ls -l "$CK"

echo; echo "=== 2. other copies with a similar name (the one you uploaded may be here) ==="
find ~ -maxdepth 6 -name "jerseyNumberRecognitior_u*" 2>/dev/null | xargs -r md5sum

echo; echo "=== 3. backbone and head shapes inside the checkpoint ==="
python - <<'PY'
import os, torch
ck = torch.load(os.environ["CK"], map_location="cpu")
sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
print("top-level keys:", list(ck.keys())[:8] if isinstance(ck, dict) else type(ck))
for k, v in sd.items():
    if any(t in k for t in ("block4_1", "block5", "digit_", "classificier_state")) and hasattr(v, "shape"):
        print(k, tuple(v.shape))
print("total tensors:", len(sd))
PY

echo; echo "=== 4. how the test and training scripts build and load the model ==="
grep -n "MultiTaskLearnerWithState\|load_state_dict\|strict\|featureExtractor" JerseyTesting_WithState.py jersey_training_state_whole_digit.py

echo; echo "=== 5. the backbone patch in training (lines 130-150) ==="
sed -n 130,150p jersey_training_state_whole_digit.py

echo; echo "=== 6. test-script preprocessing (lines 440-480 and 520-530) ==="
sed -n 440,480p JerseyTesting_WithState.py
echo "..."
sed -n 520,530p JerseyTesting_WithState.py
} 2>&1 | tee check_model_out.txt
echo; echo "Done. Send me check_model_out.txt (or a screenshot of it)."
