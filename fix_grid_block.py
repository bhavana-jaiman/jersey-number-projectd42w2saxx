#!/usr/bin/env python
"""Set the random-grid block in utils/util.py to the MILD version, whatever
state it is in now (typos, unbalanced brackets, spaces or no spaces), then test it.

Run inside the experiment folder (e.g. ~/workspace_final/workspace_10_12_2026):
    python fix_grid_block.py --dry     # show the block as it would be, write nothing
    python fix_grid_block.py           # fix + test
    python fix_grid_block.py --revert  # restore utils/util.py.bak_grid

The three lines inside `if os.environ.get("GRID_RANDOM", "0") == "1":` become:
    grid_shape = (random.randint(4, 6), random.randint(4, 6))
    color = random.choice([(0, 0, 0), (128, 128, 128)])
    thickness = 1
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

UTIL = os.path.join("utils", "util.py")
BAK = UTIL + ".bak_grid"
TRAIN = "jersey_training_state_whole_digit.py"

NEW = {
    "grid_shape": "grid_shape = (random.randint(4, 6), random.randint(4, 6))",
    "color": "color = random.choice([(0, 0, 0), (128, 128, 128)])",
    "thickness": "thickness = 1",
}


def fail(msg):
    print("STOP: " + msg)
    print("Nothing was written.")
    sys.exit(1)


def indent_of(line):
    return len(line) - len(line.lstrip())


def fix(text):
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if 'os.environ.get("GRID_RANDOM"' in l]
    if len(idx) != 1:
        fail("expected exactly 1 GRID_RANDOM line in utils/util.py, found %d" % len(idx))
    start = idx[0]
    base = indent_of(lines[start])
    # the block = following lines that are indented deeper than the 'if'
    end = start + 1
    while end < len(lines) and (lines[end].strip() == "" or indent_of(lines[end]) > base):
        end += 1
    found = set()
    for i in range(start + 1, end):
        s = lines[i].strip()
        for key, new in NEW.items():
            if re.match(r"^%s\s*=" % key, s):
                lines[i] = " " * indent_of(lines[i]) + new
                found.add(key)
    missing = set(NEW) - found
    if missing:
        fail("did not find these lines inside the GRID_RANDOM block: %s" % ", ".join(sorted(missing)))
    return "\n".join(lines), start, end


def show_blur():
    if not os.path.isfile(TRAIN):
        return
    print("\nBlur lines in %s (active = no leading #):" % TRAIN)
    with open(TRAIN) as fh:
        for n, l in enumerate(fh, 1):
            if "RandomApply" in l and ("GaussianBlur" in l or "RandomMotionBlur" in l):
                state = "OFF" if l.lstrip().startswith("#") else "ACTIVE"
                print("  %s %4d: %s" % (state.ljust(6), n, l.strip()[:110]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    if not os.path.isfile(UTIL):
        fail("%s not found; run this inside the experiment folder" % UTIL)
    if a.revert:
        if os.path.isfile(BAK):
            shutil.copy2(BAK, UTIL)
            print("restored " + UTIL)
        else:
            print("no backup found")
        return

    with open(UTIL) as fh:
        old = fh.read()
    new, s, e = fix(old)
    try:
        compile(new, UTIL, "exec")
    except SyntaxError as ex:
        fail("fixed file would not compile: %s" % ex)
    print("Grid block (lines %d-%d) will be:" % (s + 1, e))
    for l in new.split("\n")[s:e]:
        if l.strip():
            print("   " + l)
    if a.dry:
        print("\n--dry: nothing written.")
        show_blur()
        return
    if not os.path.isfile(BAK):
        shutil.copy2(UTIL, BAK)
    with open(UTIL, "w") as fh:
        fh.write(new)
    print("\nwritten %s (backup %s)" % (UTIL, BAK))

    test = ("import numpy as np; from utils.util import draw_grid; "
            "[draw_grid(np.zeros((96,96,3),dtype=np.uint8),(5,5)) for _ in range(100)]; print('GRID_OK')")
    env = dict(os.environ, GRID_RANDOM="1")
    r = subprocess.run([sys.executable, "-c", test], env=env, capture_output=True, text=True)
    if r.returncode == 0 and "GRID_OK" in r.stdout:
        print("test: GRID_OK (100 random grids drawn with GRID_RANDOM=1)")
    else:
        print("test FAILED:\n" + r.stderr[-800:])
        sys.exit(1)
    show_blur()
    print("\nReady. Launch with GRID_RANDOM=1 and --sticker_prob 0.")


if __name__ == "__main__":
    main()
