"""Audit a jersey workspace: which patches/experiments are present, what env
knobs they expose, which runs/logs/checkpoints exist.

Run from inside the workspace folder:   python audit_workspace.py
Read-only: it never changes anything.
"""
import glob
import os
import re
import time

ROOT = os.getcwd()


def read(p):
    try:
        return open(p, errors="ignore").read()
    except Exception:
        return None


def has(p, needle):
    s = read(p)
    return (needle in s) if s is not None else None


def mark(v):
    return {True: "YES", False: "no", None: "file missing"}[v]


def ftime(p):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))


print("=" * 70)
print("WORKSPACE:", ROOT)
print("=" * 70)

DS = "utils/jersey_new_whole_digit.py"
LS = "utils/lossWithState.py"
TR = "jersey_training_state_whole_digit.py"

print("\n[1] PATCHES PRESENT")
rows = [
    ("3-digit: real3 replace mode (REAL3_PROB)", DS, "HCL real3"),
    ("3-digit: real3 EXTRA mode (REAL3_EXTRA)", DS, "HCL real3 extra"),
    ("3-digit helper compose_three", "utils/real3_digits.py", "def compose_three"),
    ("Digit class weights (DIGIT_WEIGHTS=1)", LS, "HCL digit weights"),
    ("LR env (LR_MAX / CYCLE / CYCLE_MULT)", TR, "HCL lr env"),
]
for name, path, needle in rows:
    print("  %-45s %s   (%s)" % (name, mark(has(path, needle)), path))

print("\n[2] BACKUPS (each lets you undo a patch)")
baks = sorted(glob.glob("utils/*.bak*") + glob.glob("*.bak*"))
for b in baks:
    print("  %s   (%s)" % (b, ftime(b)))
if not baks:
    print("  none")

print("\n[3] ENV KNOBS used in code")
for path in (DS, LS, TR):
    s = read(path)
    if not s:
        continue
    names = sorted(set(re.findall(r'environ\.get\(\s*["\'](\w+)["\']\s*,\s*([^)]*)\)', s)))
    for n, d in names:
        print("  %-18s default=%-10s in %s" % (n, d.strip(), path))

print("\n[4] CURRENT LOSS / LR SETTINGS")
s = read(LS) or ""
for pat in (r"state_weights\s*=.*", r"lambda_state\s*=.*", r"weights_d2\[.*\]\s*=.*",
            r"self\.criterion1\s*=.*", r"self\.criterion2\s*=.*"):
    for m in re.findall(pat, s):
        if not m.strip().startswith("#"):
            print("  [loss]", m.strip()[:110])
s = read(TR) or ""
for pat in (r"initial_learning_rate\s*=.*", r"first_cycle_steps=.*", r"cycle_mult=.*",
            r"warmup_steps=.*", r"gamma=.*", r"weight_decay=[^)]*"):
    for m in re.findall(pat, s):
        print("  [lr]  ", m.strip()[:110])

print("\n[5] HELPER SCRIPTS in this folder")
for f in sorted(glob.glob("*.py")):
    print("  %-40s %s" % (f, ftime(f)))

print("\n[6] RUNS: checkpoints")
for d in sorted(glob.glob("checkpoints/*")):
    ck = sorted(glob.glob(d + "/**/*.pth", recursive=True), key=os.path.getmtime)
    if not ck:
        print("  %s: no .pth files" % d)
        continue
    best = [c for c in ck if "best" in os.path.basename(c)]
    print("  %s: %d files, newest %s (%s)" % (d, len(ck), os.path.basename(ck[-1]), ftime(ck[-1])))
    if best:
        print("      best: %s (%s)" % (best[-1], ftime(best[-1])))

print("\n[7] RUNS: logs (last epoch / best accuracy line)")
for lg in sorted(glob.glob("logs/*.txt")):
    t = read(lg) or ""
    ms = re.findall(r"\[Milestone\][^\n]*", t)
    bs = re.findall(r"the best accuracy changed[^\n]*", t)
    on = "digit class weights ON" in t
    ex = re.findall(r"real3 extra:[^\n]*", t)
    print("  %s  (%s)" % (lg, ftime(lg)))
    print("      weights on: %s | %s" % (on, ex[0] if ex else "no real3 extra line"))
    print("      last milestone: %s" % (ms[-1][:150] if ms else "none"))
    print("      last best line: %s" % (bs[-1] if bs else "none"))

print("\n[8] TEST RESULT FOLDERS")
for d in sorted(glob.glob("results/*")):
    print("  %s  (%s)" % (d, ftime(d)))

print("\n[9] RUNNING NOW")
os.system("ps aux | grep jersey_training | grep -v grep | cut -c1-200")
print("\nDone.")
