#!/bin/bash
# Usage (in ~/workspace_final/workspace_03_12_2026):
#   bash check_model2.sh [checkpoint.pth]
# Output is also saved to check_model2_out.txt
CK="${1:-checkpoints/05_12_2026_EXP2/train_04122026_v1/jerseyNumberRecognitior_best.pth}"
[ -f JerseyTesting_WithState.py ] || { echo "run this inside ~/workspace_final/workspace_03_12_2026"; exit 1; }
[ -f "$CK" ] || { echo "checkpoint not found: $CK"; exit 1; }
export CK PYTHONPATH="$PWD:$PYTHONPATH"
{
echo "=== 1. checkpoint md5 ==="
md5sum "$CK"; ls -l "$CK"

echo; echo "=== 2. checkpoint keys OUTSIDE feature_extractor + load with OUR model class ==="
python - <<'PY'
import os, torch
CK = os.environ["CK"]
sd = torch.load(CK, map_location="cpu")
if isinstance(sd, dict):
    for k in ("model_state_dict", "state_dict", "model"):
        if k in sd and isinstance(sd[k], dict):
            sd = sd[k]; break
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
print("total tensors:", len(sd))
for k, v in sd.items():
    if not k.startswith("feature_extractor"):
        print("  ", k, tuple(v.shape))
try:
    from subModules.backbone_model_drop import MultiTaskLearnerWithState
    m = MultiTaskLearnerWithState()
    r = m.load_state_dict(sd, strict=False)
    print("missing keys   :", r.missing_keys)
    print("unexpected keys:", r.unexpected_keys)
    print("top-level modules:", [n for n, _ in m.named_children()])
    print("parameters:", sum(p.numel() for p in m.parameters()))
except Exception as e:
    print("could not build our model class:", repr(e))
PY

echo; echo "=== 3. strides / dilation / teacher switch / class names in our model file ==="
grep -n "stride\|dilation\|TEACHER\|class \|classif" subModules/backbone_model_drop.py | head -80

echo; echo "=== 4. how test script loads the checkpoint (lines 405-430) ==="
sed -n 405,430p JerseyTesting_WithState.py
} 2>&1 | tee check_model2_out.txt
echo; echo "Done. Send me check_model2_out.txt (or screenshots of it)."
