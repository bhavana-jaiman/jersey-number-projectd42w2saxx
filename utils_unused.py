"""Find which files in utils/ are not needed. Run in the training folder:
    python utils_unused.py          # only prints USED / UNUSED
    python utils_unused.py --go     # moves the UNUSED ones to utils/_unused/  (nothing is deleted)
Starts from: training script, test scripts, split_acc_d10.py, subModules/*.py
and follows every import (also inside functions / if-blocks) through utils/.
"""
import ast, glob, os, shutil, sys

GO = "--go" in sys.argv
ENTRY = [f for f in ["jersey_training_state_whole_digit.py", "JerseyTesting_WithState.py",
                     "split_acc_d10.py", "State_Testing_Jersey.py"] if os.path.isfile(f)]
ENTRY += sorted(glob.glob("subModules/*.py"))
if "jersey_training_state_whole_digit.py" not in ENTRY:
    sys.exit("ABORT: run this in the training folder.")

mods = {os.path.basename(p)[:-3]: p for p in glob.glob("utils/*.py") if not p.endswith("__init__.py")}

def imports_of(path):
    """names of utils modules this file imports (any depth), plus a warning flag for dynamic imports"""
    src = open(path, errors="ignore").read()
    dyn = ("__import__" in src) or ("import_module" in src)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set(), True
    found = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                parts = a.name.split(".")
                for x in parts:
                    if x in mods: found.add(x)
        elif isinstance(n, ast.ImportFrom):
            parts = (n.module or "").split(".")
            for x in parts:
                if x in mods: found.add(x)
            for a in n.names:                      # from utils import X, Y
                if a.name in mods: found.add(a.name)
    return found, dyn

used, who, dyn_files = {}, {}, []
queue = [(e, e) for e in ENTRY]
seen_files = set()
while queue:
    path, origin = queue.pop()
    if path in seen_files:
        continue
    seen_files.add(path)
    found, dyn = imports_of(path)
    if dyn:
        dyn_files.append(path)
    for m in found:
        who.setdefault(m, set()).add(os.path.basename(path))
        if m not in used:
            used[m] = mods[m]
            queue.append((mods[m], origin))

print("USED in utils/ (imported by):")
for m in sorted(used):
    print("  %-28s <- %s" % (m + ".py", ", ".join(sorted(who[m]))))
unused = sorted(m for m in mods if m not in used)
print("\nUNUSED in utils/ (nothing we run imports them):")
for m in unused:
    print("  " + m + ".py")
if dyn_files:
    print("\nNOTE: dynamic imports (__import__/import_module) found in:", ", ".join(dyn_files))
    print("      Check by hand that none of them loads an UNUSED file by name.")

if GO and unused:
    os.makedirs("utils/_unused", exist_ok=True)
    for m in unused:
        shutil.move("utils/%s.py" % m, "utils/_unused/%s.py" % m)
    print("\nmoved %d files to utils/_unused/ (move them back to undo)" % len(unused))
elif unused:
    print("\nnothing moved. Run again with --go to move the UNUSED files.")
