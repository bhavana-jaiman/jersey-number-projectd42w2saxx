#!/bin/bash
# Run in ~/workspace_final/workspace_08_12_2026:   bash check_config.sh
# Read-only. Prints where each setting from the Experiments slide is in the code.
T=jersey_training_state_whole_digit.py
D=utils/jersey_new_whole_digit.py
B=subModules/backbone_model_drop.py
PRE=$HOME/workspace_final/workspace_30_11_2026/checkpoints/29_11_2026/train_28112026_v1/jerseyNumberRecognitior_best.pth
[ -f "$T" ] || { echo "run this in the training folder"; exit 1; }

echo "=== 1. RandomAffine (slide: degrees=0, translate=(0.05,0.05), scale=(0.9,1.1), fill=128, p=0.5) ==="
grep -n -A4 "RandomAffine" $T $D | head -20 || true
echo
echo "=== 2. RandomResizedCrop (slide: scale 0.7) ==="
grep -n "RandomResizedCrop" $T $D | head -10
echo
echo "=== 3. Pad-to-Square (slide: removed). Lines mentioning pad/square: ==="
grep -n -i -E "pad|square" $T $D | head -15
echo "(nothing active here, or only comments, means it is removed)"
echo
echo "=== 4. 3-digit generated from real 2-digit crops (slide: yes, per epoch) ==="
grep -n -E "_make_three_from_two|REAL3_EXTRA|real3" $T $D | head -15
echo
echo "=== 5. Digit head sizes in code ==="
grep -n -E "self.digit_[12] *= *nn.Linear" $B
echo
echo "=== 6. Digit head sizes in the checkpoint we fine-tune from ==="
python - <<PY
import torch
ck = torch.load("$PRE", map_location="cpu", weights_only=False)
sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
for k, v in sd.items():
    if k.endswith(("digit_1.weight", "digit_2.weight")):
        print(k, tuple(v.shape), "-> classes:", v.shape[0])
PY
