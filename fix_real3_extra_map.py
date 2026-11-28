"""Fix for apply_real3_extra.py: move the index remapping to the very first lines of __getitem__.
Run once on the already-patched file:  PATCH_TARGET=$PWD/utils/jersey_new_whole_digit.py python fix_real3_extra_map.py
"""
import os, re, sys, ast, shutil

TARGET = os.environ.get('PATCH_TARGET') or os.path.expanduser('~/workspace/workspace_29_11_2026/utils/jersey_new_whole_digit.py')
BLOCK = '''# HCL real3 extra: indexes past the original data are extra 3-digit samples of a random 2-digit image
_force_real3 = False
if self.real3_extra > 0 and index >= self._orig_len():
    index = random.choice(self._real3_cands())
    _force_real3 = True
'''

src = open(TARGET).read()
if "HCL real3 extra" not in src:
    sys.exit("ERROR: apply_real3_extra.py was not applied. File not changed.")
if "# HCL real3 extra: indexes past" not in src:
    sys.exit("ERROR: old mapping block not found (already fixed?). File not changed.")

# 1) remove the old block (wherever it is)
pat = re.compile(r"^([ \t]*)# HCL real3 extra: indexes past[^\n]*\n\1_force_real3 = False\n\1if self\.real3_extra > 0 and index >= self\._orig_len\(\):\n\1    index = random\.choice\(self\._real3_cands\(\)\)\n\1    _force_real3 = True\n", re.M)
m = pat.search(src)
if not m:
    sys.exit("ERROR: old block does not match exactly. File not changed.")
src = src[:m.start()] + src[m.end():]

# 2) insert as the first statement of the training dataset's __getitem__
val = src.find("class jerseyWithState_ValidationDataset")
d = re.search(r"^([ \t]*)def __getitem__\(self, index\):[ \t]*\n", src, re.M)
if not d or (0 <= val < d.start()):
    sys.exit("ERROR: __getitem__ of the training dataset not found. File not changed.")
ind = d.group(1) + "    "
block = "".join((ind + ln if ln.strip() else ln) for ln in BLOCK.splitlines(True))
src = src[:d.end()] + block + src[d.end():]

ast.parse(src)
shutil.copy(TARGET, TARGET + ".bak5")
open(TARGET, "w").write(src)
print("fixed OK. backup:", TARGET + ".bak5")
