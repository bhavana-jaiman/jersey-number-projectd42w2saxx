"""Patch the training script to use the small-digit sampler (off by default).

Run in the folder that has jersey_training_state_whole_digit.py, with
small_digit_sampler.py next to this file:
  python apply_small_digit.py [jersey_training_state_whole_digit.py]

What it does:
  1. backs up the script as <script>.bak_sd
  2. copies small_digit_sampler.py to utils/
  3. in train_loader = DataLoader(...) replaces shuffle=True with
       shuffle=(_sd_sampler is None), sampler=_sd_sampler
     and adds 4 lines before it that build the sampler ONLY if SD_OVERSAMPLE=1.
Without SD_OVERSAMPLE=1 the run is identical to before.
"""
import ast
import os
import re
import shutil
import sys

here = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else "jersey_training_state_whole_digit.py"
src = open(path).read()

if "SD_OVERSAMPLE" in src:
    print("already patched, nothing to do")
    sys.exit(0)

pat = re.compile(
    r"^(?P<i>[ \t]*)train_loader = DataLoader\(\n"
    r"(?P<a>[ \t]*)train_dataset,\n"
    r"(?P<b>[ \t]*)batch_size=opt\.batch_size,\n"
    r"(?P<c>[ \t]*)shuffle=True,\n",
    re.M,
)
ms = list(pat.finditer(src))
if len(ms) != 1:
    print(f"expected exactly 1 train_loader block, found {len(ms)}; not patching")
    sys.exit(1)
m = ms[0]
i, a, b, c = m["i"], m["a"], m["b"], m["c"]
new = (
    f"{i}# HCL small-digit oversampling (off unless SD_OVERSAMPLE=1)\n"
    f"{i}_sd_sampler = None\n"
    f"{i}if __import__('os').environ.get('SD_OVERSAMPLE', '0') == '1':\n"
    f"{i}    from utils.small_digit_sampler import build_sampler\n"
    f"{i}    _sd_sampler = build_sampler(train_dataset)\n"
    f"{i}train_loader = DataLoader(\n"
    f"{a}train_dataset,\n"
    f"{b}batch_size=opt.batch_size,\n"
    f"{c}shuffle=(_sd_sampler is None),\n"
    f"{c}sampler=_sd_sampler,\n"
)
out = src[: m.start()] + new + src[m.end():]
ast.parse(out)  # refuse to write a broken file

shutil.copy(path, path + ".bak_sd")
os.makedirs("utils", exist_ok=True)
shutil.copy(os.path.join(here, "small_digit_sampler.py"), os.path.join("utils", "small_digit_sampler.py"))
open(path, "w").write(out)
print(f"patched {path} (backup {path}.bak_sd), helper -> utils/small_digit_sampler.py")
