#!/usr/bin/env python3
"""Make the Digit_1 / Digit_2 scale plots follow the client's old logic.

Plot-only changes (no effect on accuracy, model or inference):
  1. 1-digit jersey: real box stays in slot 0, dummy [0,0,0,0] goes in slot 1
     (replaces the 'real box in both slots' line from fix_bbox_slot.py).
  2. Digit_2 scale update skips target 10 (ignore_index=10), as the client does.

Usage:  python fix_plot_client_logic.py [file] [--dry]
Default file: JerseyTesting_WithState.py. A backup <file>.bak_client is written.
"""
import re
import shutil
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
dry = "--dry" in sys.argv
path = args[0] if args else "JerseyTesting_WithState.py"

src = open(path).read()
new = src

# 1) box slot
pat1 = re.compile(
    r"digit_bboxes\.append\(list\(digit_bboxes\[0\]\) if len\(digit_bboxes\) > 0 else \[0, 0, 0, 0\]\)"
)
m1 = pat1.findall(new)
if len(m1) == 1:
    new = pat1.sub("digit_bboxes.append([0, 0, 0, 0])", new)
    print("[1] box slot: replaced (dummy box -> slot 1)")
elif "digit_bboxes.append([0, 0, 0, 0])" in new and not re.search(r"digit_bboxes\.insert\(0", new):
    print("[1] box slot: already client style, skipped")
else:
    sys.exit(f"[1] expected exactly 1 match, found {len(m1)}. Nothing changed.")

# 2) digit_2 ignore_index=10
pat2 = re.compile(
    r"(scale_evalutaor_d2\.update\([^\n]*digit_bboxes_metric\.tolist\(\)\[1\])\)"
)
m2 = pat2.findall(new)
if "scale_evalutaor_d2.update" in new and "ignore_index=10" in new:
    print("[2] digit_2 ignore_index: already present, skipped")
elif len(m2) == 1:
    new = pat2.sub(r"\1, ignore_index=10)", new)
    print("[2] digit_2 update: added ignore_index=10")
else:
    sys.exit(f"[2] expected exactly 1 match, found {len(m2)}. Nothing changed.")

if dry:
    print("--dry: no file written")
else:
    shutil.copy(path, path + ".bak_client")
    open(path, "w").write(new)
    print(f"written {path} (backup {path}.bak_client)")
