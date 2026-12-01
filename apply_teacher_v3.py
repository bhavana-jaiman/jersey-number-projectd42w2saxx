#!/usr/bin/env python3
"""Teacher v3 patch (dilation implemented in the block class, like the old backbone_ying.py).
  backbone_model_drop.py : block(..., dilation=1) kwarg (depthwise 3x3: padding=dilation, dilation=dilation);
                           TEACHER=1 TEACHER_DIL=1 -> block5/block5_1 rebuilt with dilation=2
  training script       : LOWRES=1 -> RandomLowResolution(20,64,p=0.5) before ToTensor (grid untouched)
                          KD loader  -> builds same dilated teacher when KD_TEACHER_DIL=1 (only if KD patch present)
Usage: python apply_teacher_v2.py [backbone.py] [train.py]    |  --revert
"""
import re, sys, shutil
args = [a for a in sys.argv[1:] if not a.startswith("--")]
bb = args[0] if len(args) > 0 else "subModules/backbone_model_drop.py"
tr = args[1] if len(args) > 1 else "jersey_training_state_whole_digit.py"
if "--revert" in sys.argv:
    for p in (bb, tr):
        shutil.copy(p + ".bak_v3", p); print("reverted", p)
    sys.exit(0)

b = open(bb).read(); t = open(tr).read()
assert "TEACHER_DIL" not in b and "RandomLowResolution" not in t, "already patched"

# ---- 1) backbone: dilation kwarg in block + teacher switch
sig = re.compile(r'(def __init__\(self, in_channel, out_channel, stride, expand_ratio, use_se, use_exDw, use_ConvNext=False)\)(:)')
assert len(sig.findall(b)) == 1, "block signature not found exactly once"
b2 = sig.sub(r'\1, dilation=1)\2', b)
dw = re.compile(r'(nn\.Conv2d\(hidden_dim,\s*hidden_dim,\s*3,\s*stride,\s*)1(,\s*groups=hidden_dim,\s*bias=False\))')
n_dw = len(dw.findall(b2)); assert n_dw >= 1, "depthwise 3x3 conv (stride, 1, groups=hidden_dim) not found"
b2 = dw.sub(r'\1dilation, dilation=dilation\2', b2)
print("depthwise convs updated:", n_dw)
pat = re.compile(r'^([ \t]*)if os\.environ\.get\("TEACHER", "0"\) == "1":[ \t]*\n[ \t]+self\.feature_extractor\.block4_1 = block\(64, 96, 1, 4, 0, 1\)[ \t]*\n', re.M)
assert len(pat.findall(b2)) == 1, "teacher switch not found exactly once"
def add_b(m):
    i = m.group(1)
    return (m.group(0) +
        i + 'if os.environ.get("TEACHER", "0") == "1" and os.environ.get("TEACHER_DIL", "0") == "1":  # HCL teacher dilation\n' +
        i + '    self.feature_extractor.block5 = block(96, 96, 1, 2, 0, 0, dilation=2)\n' +
        i + '    self.feature_extractor.block5_1 = block(96, 96, 1, 2, 0, 0, dilation=2)\n')
b2 = pat.sub(add_b, b2)

# ---- 2) training script: RandomLowResolution
LOWRES = '''# ===== HCL LOWRES =====
class RandomLowResolution:
    """PIL: with prob p shrink to a random side in [low, high], then resize back."""
    def __init__(self, low=20, high=64, p=0.5):
        self.low, self.high, self.p = low, high, p
    def __call__(self, img):
        import random as _r
        from PIL import Image as _Im
        if _r.random() >= self.p:
            return img
        w, h = img.size
        s = _r.randint(self.low, self.high)
        return img.resize((s, s), _Im.BILINEAR).resize((w, h), _Im.BILINEAR)
# ===== end HCL LOWRES =====

'''
m = re.search(r'^def train_one_epoch\(', t, re.M); assert m, "train_one_epoch not found"
t2 = t[:m.start()] + LOWRES + t[m.start():]
p2 = re.compile(r'^([ \t]*)Transforms\.ToTensor\(\),[ \t]*$', re.M)
assert len(p2.findall(t2)) == 1, "ToTensor line: expected exactly 1, got %d" % len(p2.findall(t2))
t2 = p2.sub(lambda m: m.group(1) + '*([RandomLowResolution(20, 64, p=0.5)] if __import__("os").environ.get("LOWRES", "0") == "1" else []),  # HCL LOWRES\n' + m.group(0), t2)

# ---- 3) KD loader (optional)
kd = re.compile(r'^([ \t]*)t\.feature_extractor\.block4_1 = type\(blk\)\(64, 96, 1, 4, 0, 1\)[ \t]*$', re.M)
if "_kd_load_teacher" in t2 and len(kd.findall(t2)) == 1:
    def add_kd(m):
        i = m.group(0); ind = m.group(1)
        return (i + '\n' + ind + 'if _kd_os.environ.get("KD_TEACHER_DIL", "0") == "1":  # HCL teacher dilation\n' +
                ind + '    t.feature_extractor.block5 = type(t.feature_extractor.block5)(96, 96, 1, 2, 0, 0, dilation=2)\n' +
                ind + '    t.feature_extractor.block5_1 = type(t.feature_extractor.block5_1)(96, 96, 1, 2, 0, 0, dilation=2)')
    t2 = kd.sub(add_kd, t2); kd_done = True
else:
    kd_done = False

shutil.copy(bb, bb + ".bak_v3"); shutil.copy(tr, tr + ".bak_v3")
open(bb, "w").write(b2); open(tr, "w").write(t2)
print("patched", bb, "and", tr, "| KD loader updated:", kd_done)
