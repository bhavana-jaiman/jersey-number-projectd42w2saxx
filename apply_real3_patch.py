"""Patch utils/jersey_new_whole_digit.py: 3-digit samples built from real 2-digit crops.

What it changes (3 places, all marked "HCL real3"):
  1. __init__            : reads REAL3_PROB and DIGIT_BOX_DIR from the environment.
  2. new method          : _make_three_from_two(...), placed before _paste_random_number.
  3. __getitem__         : if REAL3_PROB > 0 a 2-digit sample becomes a 3-digit sample
                           (state 2) with that probability, and the font sticker is skipped.
                           If REAL3_PROB is 0 / unset, behaviour is exactly as before.
Also copies three_digit_random.py (keep it next to this script) to utils/real3_digits.py.
The digit bank must exist first:  python three_digit_random.py --n 1   (builds digit_bank.pkl once)

Usage:
  python apply_real3_patch.py            # patches the file, writes <file>.bak3 first
  python apply_real3_patch.py --revert   # restores <file>.bak3
"""
import os
import re
import sys
import ast
import shutil

TARGET = os.environ.get('PATCH_TARGET') or os.path.expanduser('~/workspace/workspace_25_11_2026/utils/jersey_new_whole_digit.py')
MARK = "HCL real3"

INIT_ADD = '''\
# HCL real3: 3-digit samples built from real 2-digit crops (replaces the font sticker)
self.real3_prob = float(os.environ.get("REAL3_PROB", "0"))
self.digit_box_dir = os.environ.get(
    "DIGIT_BOX_DIR",
    os.path.expanduser(
        "~/workspace/jersey_number_recognition_20260626/datasets/training_dataset_Ying_V3/number_labels"
    ),
)
self.digit_bank_path = os.environ.get(
    "DIGIT_BANK", os.path.expanduser("~/workspace/workspace_25_11_2026/digit_bank.pkl")
)
self._real3_bank = None
'''

METHOD = '''\
def _make_three_from_two(self, crop, number_text, label_path, W, H, x_min, y_min):
    """HCL real3.
    crop: tensor (C, h, w) = the upper-body box already cut out of the full frame.
    Adds a RANDOM third digit (cut from another real jersey, recoloured to the ink of the
    last digit, same height, same gap) right after the last digit; the crop gets wider.
    Returns (new tensor, 3), or (None, 0) if the sample cannot be built.
    """
    import numpy as np
    import torch
    from PIL import Image
    try:
        from utils import real3_digits
    except ImportError:
        import real3_digits

    if self._real3_bank is None:
        if not os.path.exists(self.digit_bank_path):
            raise FileNotFoundError(
                f"digit bank not found: {self.digit_bank_path} (build it once with three_digit_random.py)"
            )
        self._real3_bank = real3_digits.load_bank(None, None, self.digit_bank_path)

    stem = os.path.splitext(os.path.basename(label_path))[0]
    dpath = os.path.join(self.digit_box_dir, stem + ".txt")
    if not os.path.exists(dpath):
        return None, 0
    _, ch, cw = crop.shape

    # digit boxes (normalised, full frame) -> crop pixels; keep only this player's digits
    mine = []
    with open(dpath) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 5:
                continue
            cx, cy, w, h = (float(v) for v in p[1:5])
            if x_min <= cx * W <= x_min + cw and y_min <= cy * H <= y_min + ch:
                mine.append((
                    p[0],
                    (cx - w / 2) * W - x_min, (cy - h / 2) * H - y_min,
                    (cx + w / 2) * W - x_min, (cy + h / 2) * H - y_min,
                ))
    mine.sort(key=lambda t: t[1] + t[3])                  # left -> right
    if len(mine) != 2 or [t[0] for t in mine] != list(str(number_text)):
        return None, 0

    arr = (crop.permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    out, info = real3_digits.compose_three(Image.fromarray(arr), mine, self._real3_bank, stem, random)
    if out is None:
        return None, 0
    out = torch.from_numpy(np.asarray(out, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
    return out.to(crop.dtype), 3
'''

BRANCH = '''\
# HCL real3: real 2-digit crop -> 3-digit sample (replaces the font sticker when REAL3_PROB > 0)
if self.real3_prob > 0:
    if (
        state == 1
        and len(str(number_text)) == 2
        and random.random() < self.real3_prob
    ):
        new_image, new_len = self._make_three_from_two(
            image, number_text, label_path, w_factor, h_factor, x_min, y_min
        )
        if new_image is not None:
            image = new_image
            state = 2
            jerseyNumber_len = new_len
            digit_number = [self.IGNORE_INDEX, self.IGNORE_INDEX]
            #hcl debug: save the new samples (only when SAVE_STICKER_DIR is set)
            _save_dir = os.environ.get("SAVE_STICKER_DIR")
            if _save_dir:
                os.makedirs(_save_dir, exist_ok=True)
                if len(os.listdir(_save_dir)) < int(os.environ.get("SAVE_STICKER_MAX", "50")):
                    import torchvision.utils as vutils
                    vutils.save_image(image, os.path.join(_save_dir, f"real3_{index}.png"))
'''


def indent(text, pre):
    return "".join((pre + ln if ln.strip() else ln) for ln in text.splitlines(True))


def one(pattern, src, what):
    found = list(re.finditer(pattern, src, re.M))
    if len(found) != 1:
        sys.exit(f"ERROR: expected exactly 1 match for {what}, found {len(found)}. File not changed.")
    return found[0]


def main():
    bak = TARGET + ".bak3"
    if "--revert" in sys.argv:
        shutil.copy(bak, TARGET)
        print("restored", TARGET, "from", bak)
        return
    with open(TARGET) as fh:
        src = fh.read()
    if MARK in src:
        sys.exit("Already patched (found 'HCL real3'). Nothing to do.")

    # 3) __getitem__ branch (do first: it is the lowest in the file)
    m = one(r"^([ \t]*)# sticker: empty jersey \(state 0\)[^\n]*\n\1if \(\n", src, "the sticker block in __getitem__")
    ind = m.group(1)
    comment = src[m.start():m.end()].split("\n")[0]
    new = indent(BRANCH, ind) + comment + "\n" + ind + "elif (\n"
    src = src[:m.start()] + new + src[m.end():]

    # 2) new method before _paste_random_number
    m = one(r"^([ \t]*)def _paste_random_number\(self, crop\):", src, "def _paste_random_number")
    src = src[:m.start()] + indent(METHOD, m.group(1)) + "\n" + src[m.start():]

    # 1) __init__
    m = one(r"^([ \t]*)self\.fonts = find_fonts\(fonts\)[ \t]*\n", src, "self.fonts = find_fonts(fonts)")
    src = src[:m.end()] + indent(INIT_ADD, m.group(1)) + src[m.end():]

    ast.parse(src)                                        # must still be valid python
    helper_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "three_digit_random.py")
    helper_dst = os.path.join(os.path.dirname(TARGET), "real3_digits.py")
    if not os.path.exists(helper_src):
        sys.exit("ERROR: three_digit_random.py must be in the same folder as this script. File not changed.")
    shutil.copy(helper_src, helper_dst)
    print("copied helper ->", helper_dst)
    shutil.copy(TARGET, bak)
    with open(TARGET, "w") as fh:
        fh.write(src)
    print("patched OK. backup:", bak)
    print("enable with:  REAL3_PROB=0.12 python -u jersey_training_state_whole_digit.py ...")


if __name__ == "__main__":
    main()
