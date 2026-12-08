#!/bin/bash
# Usage (in ~/workspace_final/workspace_03_12_2026):
#   bash check_metric.sh <dataset dir with images/ and labels/*.json> [second dataset dir]
# 1) shows how OUR test script computes "the accuracy of the 2 digit"
# 2) counts samples per state in the dataset(s) and shows what 2-digit accuracy would be
#    if the denominator were ALL samples instead of only the 1-2 digit samples
[ -f JerseyTesting_WithState.py ] || { echo "run this inside ~/workspace_final/workspace_03_12_2026"; exit 1; }
[ -n "$1" ] || { echo "usage: bash check_metric.sh <dataset dir> [another dataset dir]"; exit 1; }
{
echo "=== 1. how our script computes the 2-digit accuracy ==="
grep -n "2 digit\|jerseyNumber_correct\|total_state1\|state1_total\|digit_correct" JerseyTesting_WithState.py | head -40
echo "--- context around the counters ---"
grep -n -B6 -A6 "jerseyNumber_correct +=" JerseyTesting_WithState.py | head -90
echo "--- how the final number is printed ---"
grep -n -B4 -A2 "accuracy of the 2 digit" JerseyTesting_WithState.py | head -30

echo; echo "=== 2. samples per state in the dataset(s) ==="
python3 - "$@" <<'PY'
import sys, glob, json, collections
REAL = 82.60
for d in sys.argv[1:]:
    files = sorted(glob.glob(d.rstrip("/") + "/labels/*.json"))
    st = collections.Counter(); lens = collections.Counter(); types = collections.Counter()
    for f in files:
        data = json.load(open(f, encoding="utf8"))
        js = data.get("data", {}).get("jersey", [])
        if not js:
            st[0] += 1; continue
        for j in js:
            n = j.get("jersey_number")
            types[type(n).__name__] += 1
            s = "" if n is None else str(n).strip()
            L = len(s)
            lens[L] += 1
            st[0 if L == 0 else (1 if L <= 2 else 2)] += 1
    tot = sum(st.values())
    print(f"\n{d}\n  label files: {len(files)}   samples: {tot}")
    print(f"  state0 (empty / no jersey): {st[0]}   state1 (1-2 digit): {st[1]}   state2 (3+ digit): {st[2]}")
    print(f"  jersey_number length counts: {dict(sorted(lens.items()))}   types: {dict(types)}")
    if tot and st[1]:
        print(f"  state1 share of all samples: {st[1]/tot*100:.1f}%")
        print(f"  if 82.60% is measured on state1 only and divided by ALL samples -> {REAL*st[1]/tot:.2f}%   (client reports 46.33%)")
PY
} 2>&1 | tee check_metric_out.txt
echo; echo "Done. Send me check_metric_out.txt (or screenshots of it)."
