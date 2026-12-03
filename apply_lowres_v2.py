"""Make the LOWRES augmentation tunable (defaults = exactly the old behaviour).

Run on a COPY of the training folder (not the running one):
    python apply_lowres_v2.py [jersey_training_state_whole_digit.py]

New env vars (only used when LOWRES=1):
  LOWRES_P       probability of applying low-res            (default 0.5)
  LOWRES_MIN     smallest side the crop is shrunk to, px    (default 20)
  LOWRES_MAX     largest side                               (default 64)
  LOWRES_LOG     1 = draw the side log-uniformly (more small sides)  (default 0)
  LOWRES_BLUR_P  probability of an extra Gaussian blur first (default 0 = off)
  LOWRES_BLUR_S  max blur sigma in px of the 96x96 crop      (default 1.2)
The crop is 96x96 when this runs: side 30 means the digit has about the detail
of a 30 px tall person crop blown up to 96.
"""
import ast
import os
import re
import shutil
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "jersey_training_state_whole_digit.py"
src = open(path).read()
if "LOWRES_LOG" in src:
    sys.exit("already patched")

NEW_CLASS = '''# ===== HCL LOWRES =====
class RandomLowResolution:
    """PIL: with prob p shrink to a random side in [low, high], then resize back.
    LOWRES_LOG=1 draws the side log-uniformly; LOWRES_BLUR_P adds a Gaussian blur first."""
    def __init__(self, low=20, high=64, p=0.5):
        import os as _o
        self.low, self.high, self.p = low, high, p
        self.log = _o.environ.get("LOWRES_LOG", "0") == "1"
        self.bp = float(_o.environ.get("LOWRES_BLUR_P", "0"))
        self.bs = float(_o.environ.get("LOWRES_BLUR_S", "1.2"))
    def __call__(self, img):
        import math as _m
        import random as _r
        from PIL import Image as _Im, ImageFilter as _F
        if self.bp > 0 and _r.random() < self.bp:
            img = img.filter(_F.GaussianBlur(_r.uniform(0.0, self.bs)))
        if _r.random() >= self.p:
            return img
        w, h = img.size
        if self.log:
            s = int(round(_m.exp(_r.uniform(_m.log(self.low), _m.log(self.high)))))
        else:
            s = _r.randint(self.low, self.high)
        return img.resize((s, s), _Im.BILINEAR).resize((w, h), _Im.BILINEAR)
# ===== end HCL LOWRES =====
'''

m = re.search(r"# ===== HCL LOWRES =====\n.*?# ===== end HCL LOWRES =====\n", src, re.S)
if not m or len(re.findall(r"# ===== HCL LOWRES =====", src)) != 1:
    sys.exit("LOWRES class block not found exactly once; not patching")
out = src[:m.start()] + NEW_CLASS + src[m.end():]

old_call = "RandomLowResolution(20, 64, p=0.5)"
if out.count(old_call) != 1:
    sys.exit(f"expected exactly 1 '{old_call}', found {out.count(old_call)}; not patching")
env = '__import__("os").environ.get'
new_call = (f'RandomLowResolution(int({env}("LOWRES_MIN", "20")), '
            f'int({env}("LOWRES_MAX", "64")), p=float({env}("LOWRES_P", "0.5")))')
out = out.replace(old_call, new_call)
ast.parse(out)

shutil.copy(path, path + ".bak_lr2")
open(path, "w").write(out)
print(f"patched {path} (backup {path}.bak_lr2)")
