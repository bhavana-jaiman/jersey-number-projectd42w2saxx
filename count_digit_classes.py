"""Count how often each digit class occurs in the training labels (first row of each label file).

  1-digit numbers      -> class counts
  2-digit numbers      -> counts for the FIRST digit and for the SECOND digit separately
  3+ digit numbers     -> only counted as a total (digit targets are ignored for them)
Also prints suggested loss weights: sqrt(inverse frequency), scaled so the mean weight is 1.

Usage:  python count_digit_classes.py                 (default Training_HCL/labels)
        python count_digit_classes.py <labels_folder>
"""
import os, sys
from collections import Counter

DEFAULT = os.path.expanduser("~/workspace/jersey_number_recognition_20260626/datasets/Dataset_Modified/Bhavana_Dataset/Training_HCL/labels")
d = sys.argv[1] if len(sys.argv) > 1 else DEFAULT

one, first, second = Counter(), Counter(), Counter()
n_empty = n_three = n_files = 0
for f in os.listdir(d):
    if not f.endswith(".txt"):
        continue
    n_files += 1
    with open(os.path.join(d, f)) as fh:
        t = fh.readline().split()
    if not t:
        n_empty += 1
        continue
    s = t[0]
    if not s.isdigit() or int(s) < 0:
        n_empty += 1                      # -1 / non-number = empty jersey
        continue
    s = str(int(s)) if len(s) > 1 and s.startswith("0") is False else s
    if len(s) == 1:
        one[int(s)] += 1
    elif len(s) == 2:
        first[int(s[0])] += 1
        second[int(s[1])] += 1
    else:
        n_three += 1


def show(name, c):
    tot = sum(c.values())
    print(f"\n{name}   (total {tot})")
    for k in range(10):
        v = c.get(k, 0)
        bar = "#" * int(40 * v / max(1, max(c.values()) if c else 1))
        print(f"  {k}: {v:6d}  {100 * v / max(1, tot):5.1f}%  {bar}")
    present = [k for k in range(10) if c.get(k, 0) > 0]
    inv = {k: (1.0 / c[k]) ** 0.5 for k in present}
    m = sum(inv.values()) / max(1, len(inv))
    w = [round(inv[k] / m, 2) if k in inv else 0.0 for k in range(10)]
    print("  suggested weights (sqrt inverse freq, mean 1; 0.0 = class never occurs):", w)


print("label files:", n_files, " empty/no-number:", n_empty, " 3+ digit numbers:", n_three)
show("1-digit numbers", one)
show("2-digit numbers: FIRST digit", first)
show("2-digit numbers: SECOND digit", second)
allc = Counter()
for c in (one, first, second):
    allc.update(c)
show("ALL digits together", allc)
