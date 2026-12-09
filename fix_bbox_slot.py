#!/usr/bin/env python3
"""Fix the 1-digit box slot in the test script so it matches the [digit, 10] label.

Before: digit_bboxes.insert(0, [0, 0, 0, 0])   -> [dummy, real]  (matches old label [-100, digit])
After : real box goes in BOTH slots            -> [real, real]   (digit_1 and digit_2 plots both use the real box)

Usage (run in the workspace folder):
  python fix_bbox_slot.py --dry        # preview only
  python fix_bbox_slot.py              # apply, backup JerseyTesting_WithState.py.bak_bbox
  python fix_bbox_slot.py other_file.py
"""
import re
import shutil
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
dry = "--dry" in sys.argv
path = args[0] if args else "JerseyTesting_WithState.py"

src = open(path, encoding="utf-8").read()

# 1) the main change (must match exactly once)
pat = re.compile(r"digit_bboxes\.insert\(0,\s*\[0,\s*0,\s*0,\s*0\]\)")
hits = pat.findall(src)
if len(hits) != 1:
    sys.exit("ABORT: expected exactly 1 'digit_bboxes.insert(0, [0, 0, 0, 0])', found %d. Nothing changed." % len(hits))
new_line = "digit_bboxes.append(list(digit_bboxes[0]) if len(digit_bboxes) > 0 else [0, 0, 0, 0])"
out = pat.sub(new_line, src)

# 2) stale comments (optional, only replaced if they match)
c1 = re.compile(r"(?m)^(\s*)# CHANGED: insert the dummy box at slot 0 \(was append\) so the real box\n\s*# sits in slot 1 and lines up with the label \[-100, digit\]\n")
if c1.search(out):
    out = c1.sub(lambda m: m.group(1) + "# 1-digit jersey: the real box goes in both slots (digit_1 holds the digit,\n"
                 + m.group(1) + "# digit_2 = 10), so both scale plots use the real box size\n", out)
    print("comment 1: updated")
else:
    print("comment 1: not found, left as is")

c2 = re.compile(r"(?m)^(\s*)# match training's masking convention: digit_1 is masked \(-100\)\n\s*# for single-digit numbers, digit_2 holds the real digit\n")
if c2.search(out):
    out = c2.sub(lambda m: m.group(1) + "# match training's convention: a single-digit number is [digit, 10]\n"
                 + m.group(1) + "# digit_1 holds the digit, digit_2 = 10 (blank, no second digit)\n", out)
    print("comment 2: updated")
else:
    print("comment 2: not found, left as is")

if dry:
    print("DRY RUN: no file written. Main change would replace:\n  %s\nwith:\n  %s" % (hits[0], new_line))
    sys.exit(0)

shutil.copy(path, path + ".bak_bbox")
open(path, "w", encoding="utf-8").write(out)
print("Done. Backup: %s.bak_bbox" % path)
print("Check with: python -m py_compile %s && echo compile_ok" % path)
