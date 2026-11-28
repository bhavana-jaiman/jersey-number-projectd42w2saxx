"""Second patch (apply AFTER apply_real3_patch.py): keep every 2-digit sample AND add extra 3-digit samples.

Instead of turning a 2-digit sample into a 3-digit one, the dataset gets REAL3_EXTRA additional items
per epoch. Each extra item picks a random 2-digit image (that has digit boxes and room on its right)
and always builds the 3-digit version (state 2, len 3, digit targets ignored).
All original images stay normal samples with their real digit targets.

Use:  REAL3_EXTRA=1500 python -u jersey_training_state_whole_digit.py ...      (do NOT set REAL3_PROB)
Undo: python apply_real3_extra.py --revert
"""
import os, re, sys, ast, shutil

TARGET = os.environ.get('PATCH_TARGET') or os.path.expanduser('~/workspace/workspace_25_11_2026/utils/jersey_new_whole_digit.py')
MARK = "HCL real3 extra"

INIT_ADD = '''\
# HCL real3 extra: number of EXTRA 3-digit samples added per epoch (originals are kept)
self.real3_extra = int(os.environ.get("REAL3_EXTRA", "0"))
self.real3_cand = None
'''

METHODS = '''\
def _real3_cands(self):
    """HCL real3 extra: indices of 2-digit images that have 2 digit boxes and room on the right."""
    if self.real3_extra <= 0:
        return []
    if self.real3_cand is None:
        cand = []
        for i, lp in enumerate(self.labels_files):
            try:
                with open(lp) as fh:
                    p = fh.readline().split()
                if len(p) < 5 or not (p[0].isdigit() and len(p[0]) == 2):
                    continue
                ucx, ucy, uw, uh = (float(v) for v in p[1:5])
                dpath = os.path.join(self.digit_box_dir, os.path.splitext(os.path.basename(lp))[0] + ".txt")
                if not os.path.exists(dpath):
                    continue
                ux1, ux2, uy1, uy2 = ucx - uw / 2, ucx + uw / 2, ucy - uh / 2, ucy + uh / 2
                mine = []
                with open(dpath) as fh:
                    for line in fh:
                        q = line.split()
                        if len(q) < 5:
                            continue
                        cx, cy, w, h = (float(v) for v in q[1:5])
                        if ux1 <= cx <= ux2 and uy1 <= cy <= uy2:
                            mine.append((q[0], cx - w / 2, cx + w / 2))
                mine.sort(key=lambda t: t[1] + t[2])
                if len(mine) != 2 or mine[0][0] + mine[1][0] != p[0]:
                    continue
                f, l = mine
                gap = max(0.0, l[1] - f[2])
                sw = max(f[2] - f[1], l[2] - l[1])
                if l[2] + gap + sw > ux2:                      # no room on the right
                    continue
                cand.append(i)
            except Exception:
                continue
        self.real3_cand = cand
        print(f"real3 extra: {len(cand)} candidate 2-digit images, {self.real3_extra} extra 3-digit samples per epoch")
    return self.real3_cand

'''

LEN_NEW = '''\
def __len__(self):
    # HCL real3 extra: original samples + extra 3-digit samples
    return self._orig_len() + (self.real3_extra if self._real3_cands() else 0)

def _orig_len(self):
'''

MAP_NEW = '''\
# HCL real3 extra: indexes past the original data are extra 3-digit samples of a random 2-digit image
_force_real3 = False
if self.real3_extra > 0 and index >= self._orig_len():
    index = random.choice(self._real3_cands())
    _force_real3 = True
'''


def indent(text, pre):
    return "".join((pre + ln if ln.strip() else ln) for ln in text.splitlines(True))


def one(pattern, src, what, flags=re.M):
    m = list(re.finditer(pattern, src, flags))
    if not m:
        sys.exit(f"ERROR: {what} not found. File not changed.")
    return m


def main():
    bak = TARGET + ".bak4"
    if "--revert" in sys.argv:
        shutil.copy(bak, TARGET)
        print("restored", TARGET, "from", bak)
        return
    src = open(TARGET).read()
    if "HCL real3:" not in src:
        sys.exit("ERROR: apply apply_real3_patch.py first. File not changed.")
    if MARK in src:
        sys.exit("Already patched. Nothing to do.")

    # 5) branch conditions (exactly once each)
    a = one(r"if self\.real3_prob > 0:", src, "real3 branch")
    b = one(r"and random\.random\(\) < self\.real3_prob", src, "real3 condition")
    if len(a) != 1 or len(b) != 1:
        sys.exit("ERROR: real3 branch not unique. File not changed.")
    src = src.replace("if self.real3_prob > 0:", "if self.real3_prob > 0 or self.real3_extra > 0:  # HCL real3 extra")
    src = src.replace("and random.random() < self.real3_prob",
                      "and (_force_real3 or (self.real3_extra == 0 and random.random() < self.real3_prob))")

    # 4) index mapping before the first label_path lookup (train class)
    m = one(r"^([ \t]*)label_path = self\.labels_files\[index\][ \t]*\n", src, "label_path = self.labels_files[index]")[0]
    val_pos = src.find("class jerseyWithState_ValidationDataset")
    if 0 <= val_pos < m.start():
        sys.exit("ERROR: first label_path lookup is not in the training dataset. File not changed.")
    src = src[:m.start()] + indent(MAP_NEW, m.group(1)) + src[m.start():]

    # 3) __len__ of the training dataset (first one)
    m = one(r"^([ \t]*)def __len__\(self\):[ \t]*\n", src, "def __len__")[0]
    val_pos = src.find("class jerseyWithState_ValidationDataset")
    if 0 <= val_pos < m.start():
        sys.exit("ERROR: first __len__ is not in the training dataset. File not changed.")
    src = src[:m.start()] + indent(LEN_NEW, m.group(1)) + src[m.end():]

    # 2) helper method before _make_three_from_two
    m = one(r"^([ \t]*)def _make_three_from_two\(", src, "_make_three_from_two")[0]
    src = src[:m.start()] + indent(METHODS, m.group(1)) + src[m.start():]

    # 1) __init__ env
    m = one(r"^([ \t]*)# HCL real3: 3-digit samples built from real 2-digit crops[^\n]*\n", src, "real3 init comment")[0]
    src = src[:m.end()] + indent(INIT_ADD, m.group(1)) + src[m.end():]

    ast.parse(src)
    shutil.copy(TARGET, bak)
    open(TARGET, "w").write(src)
    print("patched OK. backup:", bak)
    print("use:  REAL3_EXTRA=1500 python -u jersey_training_state_whole_digit.py ...   (no REAL3_PROB)")


if __name__ == "__main__":
    main()
