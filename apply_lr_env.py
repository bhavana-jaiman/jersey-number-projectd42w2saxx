"""Make learning-rate schedule settings configurable by environment variables.

Run from the workspace folder:
    python apply_lr_env.py            # apply (backup: <script>.bak_lr)
    python apply_lr_env.py --revert

After patching, defaults are unchanged (LR_MAX=1e-3, CYCLE=40, CYCLE_MULT=2.0).
Example single cosine cycle for fine-tuning (no restarts):
    LR_MAX=2e-4 CYCLE=150 CYCLE_MULT=1.0 python jersey_training_state_whole_digit.py --epochs 150 ...
"""
import os
import re
import shutil
import sys

TARGET = os.environ.get("PATCH_TARGET", "jersey_training_state_whole_digit.py")
BAK = TARGET + ".bak_lr"

SUBS = [
    (r"(initial_learning_rate\s*=\s*)1e-3\b",
     r'\1float(os.environ.get("LR_MAX", "1e-3"))  # HCL lr env'),
    (r"(first_cycle_steps\s*=\s*)40\b",
     r'\1int(os.environ.get("CYCLE", "40"))'),
    (r"(cycle_mult\s*=\s*)2\.0\b",
     r'\1float(os.environ.get("CYCLE_MULT", "2.0"))'),
]


def main():
    if "--revert" in sys.argv:
        if not os.path.exists(BAK):
            sys.exit("no backup: " + BAK)
        shutil.copy(BAK, TARGET)
        print("reverted", TARGET)
        return
    src = open(TARGET).read()
    if "HCL lr env" in src:
        sys.exit("already patched")
    new = src
    for pat, rep in SUBS:
        new, n = re.subn(pat, rep, new)
        if n != 1:
            sys.exit("pattern matched %d times (expected 1): %s" % (n, pat))
    if not re.search(r"^\s*import os\b|^import .*\bos\b", new, re.M):
        new = "import os\n" + new
    shutil.copy(TARGET, BAK)
    open(TARGET, "w").write(new)
    print("patched", TARGET, "(backup", BAK + ")")


if __name__ == "__main__":
    main()
