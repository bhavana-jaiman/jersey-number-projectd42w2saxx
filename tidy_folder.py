"""Tidy the training folder. Nothing is deleted: files are MOVED into _archive/.
Run in the training folder:
    python tidy_folder.py          # dry run, only prints the plan
    python tidy_folder.py --go     # does the move
Undo: move files back from _archive/ (the plan shows exactly where each went).

Stays in the folder: jersey_training_state_whole_digit.py, JerseyTesting_WithState.py,
split_acc_d10.py, State_Testing_Jersey.py, utils/, subModules/, scripts/, checkpoints/, logs/, data/ref/extra if present.
Moved: backups (*.bak*, *_bak_*), patch scripts (apply_*.py, remove_kd.py, step_d10_test.sh), d10_info.txt,
old split_acc.py, new_testingWithState.py, __pycache__ folders, torchinductor_* cache.
A file is NOT moved if a kept .py file imports it by name.
"""
import os, re, sys, glob, shutil

GO = "--go" in sys.argv
if not os.path.isfile("jersey_training_state_whole_digit.py"):
    sys.exit("ABORT: run this in the training folder (jersey_training_state_whole_digit.py not found).")

keep_py = ["jersey_training_state_whole_digit.py", "JerseyTesting_WithState.py",
           "split_acc_d10.py", "State_Testing_Jersey.py"]
keep_py += [p for p in glob.glob("utils/*.py") + glob.glob("subModules/*.py")]
src = ""
for p in keep_py:
    if os.path.isfile(p):
        src += open(p, errors="ignore").read() + "\n"

def imported(mod):
    return re.search(r"^\s*(import|from)\s+(\S*\.)?%s\b" % re.escape(mod), src, re.M) is not None

moves = []   # (path, subfolder in _archive)
for p in sorted(os.listdir(".")):
    if p in ("_archive",):
        continue
    if p.startswith("apply_") and p.endswith(".py") or p in ("remove_kd.py", "step_d10_test.sh"):
        moves.append((p, "patches"))
    elif p in ("d10_info.txt", "split_acc.py", "new_testingWithState.py"):
        moves.append((p, "old"))
    elif ".bak" in p or "_bak_" in p:
        moves.append((p, "bak"))
    elif p == "__pycache__" or p.startswith("torchinductor_"):
        moves.append((p, "cache"))
for d in ("utils", "subModules"):
    for p in sorted(os.listdir(d)):
        if ".bak" in p or "_bak_" in p:
            moves.append((os.path.join(d, p), "bak"))
    if os.path.isdir(os.path.join(d, "__pycache__")):
        moves.append((os.path.join(d, "__pycache__"), "cache"))

plan, skipped = [], []
for p, sub in moves:
    base = os.path.basename(p)
    mod = base[:-3] if base.endswith(".py") else None
    if mod and imported(mod):
        skipped.append((p, "imported by kept code"))
        continue
    plan.append((p, sub))

print("PLAN (%s):" % ("MOVE" if GO else "dry run"))
for p, sub in plan:
    print("  %-55s -> _archive/%s/" % (p, sub))
for p, why in skipped:
    print("  KEEP %-50s (%s)" % (p, why))

if GO:
    for p, sub in plan:
        dest = os.path.join("_archive", sub)
        os.makedirs(dest, exist_ok=True)
        name = p.replace(os.sep, "__")           # utils/x.bak -> utils__x.bak (no clashes)
        shutil.move(p, os.path.join(dest, name))
    print("\ndone. Folder now:")
    for p in sorted(os.listdir(".")):
        print("  ", p)
else:
    print("\nnothing moved. Run again with --go to apply.")
