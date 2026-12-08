"""Training/validation labels: 1-digit jersey [-100, digit] -> [digit, 10].
Run in the training folder:  python apply_d10_labels.py
Edits utils/jersey_new_whole_digit.py (training dataset line + validation dataset line).
Backup: utils/jersey_new_whole_digit.py.bak_d10   (undo: copy it back)
"""
import os, sys, shutil, py_compile

P = "utils/jersey_new_whole_digit.py"
OLD = "digit_number = [self.IGNORE_INDEX, int(number_text)]"
NEW = "digit_number = [int(number_text), 10]  # 1-digit jersey: [digit, 10] (class 10 in digit 2 = no second digit)"

if not os.path.isfile(P):
    sys.exit("ABORT: %s not found. Run this in the training folder." % P)
lines = open(P).read().split("\n")
hits = [i for i, l in enumerate(lines) if l.strip() == OLD]
if not hits:
    if any("int(number_text), 10]" in l for l in lines):
        print("Already changed: nothing to do.")
        sys.exit(0)
    sys.exit("ABORT: old line not found")
if len(hits) != 2:
    sys.exit("ABORT: expected the old line exactly 2 times (train + validation dataset), found %d at lines %s"
             % (len(hits), [h + 1 for h in hits]))

print("Lines to change (with the 3 lines above, check that each is the 1-digit case):")
for h in hits:
    print("-" * 60)
    for j in range(max(0, h - 3), h + 1):
        print("%4d: %s" % (j + 1, lines[j]))

if not os.path.exists(P + ".bak_d10"):
    shutil.copy(P, P + ".bak_d10")
for h in hits:
    ind = lines[h][: len(lines[h]) - len(lines[h].lstrip())]
    lines[h] = ind + NEW
open(P, "w").write("\n".join(lines))
py_compile.compile(P, doraise=True)
print("-" * 60)
print("changed lines %s, backup %s.bak_d10, compile OK" % ([h + 1 for h in hits], P))
print()
print("Class weights for digit 2 (class 10 is now frequent, check these):")
os.system("grep -n -E 'weights_d2|weights_d1' *.py utils/*.py | head -30")
