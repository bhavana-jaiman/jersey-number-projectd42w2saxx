#!/usr/bin/env python
"""Body-like training crops (TRAINING ONLY, off by default).

Run in the training folder:   python apply_body_crop.py        (undo: python apply_body_crop.py --revert)

Writes utils/body_crop.py and patches utils/jersey_new_whole_digit.py:
  * with BODY_CROP=1 the label box of a non-empty sample is replaced by a random body-like box built
    around the real digits (digit boxes from DIGIT_BOX_DIR), so digits are as small relative to the crop
    as in the client test set (number h / box h: median 0.24, p5 0.16, p95 0.54).
  * samples without usable digit boxes keep the old crop; empty-jersey samples are never changed.
  * the real3 (3-digit) extras keep working: they only use the player's own digits.
Env: BODY_CROP=1  BODY_CROP_P=1.0  BODY_CROP_SAVE=<dir> (saves the first 60 crops)  BODY_R_MED=0.24  BODY_R_SIGMA=0.4
"""
import os, re, sys, ast, shutil

TARGET = "utils/jersey_new_whole_digit.py"
HELPER = "utils/body_crop.py"
MARK = "HCL body crop"

HELPER_SRC = '''"""HCL body crop helpers (training only). See apply_body_crop.py."""
import os
import random
import numpy as np

ENABLED = os.environ.get("BODY_CROP", "0") == "1"
P = float(os.environ.get("BODY_CROP_P", "1.0"))
SAVE_DIR = os.environ.get("BODY_CROP_SAVE", "")
SAVE_MAX = int(os.environ.get("BODY_CROP_SAVE_MAX", "60"))
R_MED = float(os.environ.get("BODY_R_MED", "0.24"))
R_SIGMA = float(os.environ.get("BODY_R_SIGMA", "0.4"))

# limits measured on the client test set (1997 images)
BODY_R = (0.14, 0.60)          # number height / body height (sampled log-normal around R_MED)
BODY_ASPECT = (0.57, 1.14)     # body width / body height
BODY_CX = (0.26, 0.71)         # number centre x inside the body
BODY_CY = (0.28, 0.71)         # number centre y inside the body

if ENABLED:
    print(f"[body-crop] ON: p={P}, ratio median {R_MED} sigma {R_SIGMA}, limits {BODY_R}")


def body_like_box(x1, y1, x2, y2, img_x0, img_y0, img_x1, img_y1, need_right=0.0):
    # x1..y2 = number box (pixels), img_* = real image area (without padding)
    # need_right > 0 (3-digit extras): resample until the box leaves need_right * number width free on the
    # right of the number; returns None if it never fits (caller keeps the old crop)
    if need_right > 0:
        for _ in range(15):
            b = body_like_box(x1, y1, x2, y2, img_x0, img_y0, img_x1, img_y1)
            if b[2] - x2 >= need_right * (x2 - x1):
                return b
        return None
    num_w, num_h = x2 - x1, y2 - y1
    r = float(np.clip(np.exp(random.gauss(np.log(R_MED), R_SIGMA)), BODY_R[0], BODY_R[1]))
    bh = num_h / r
    bw = max(bh * random.uniform(*BODY_ASPECT), num_w * 1.15)
    s = min(1.0, (img_x1 - img_x0) / bw, (img_y1 - img_y0) / bh)   # fit inside image
    bw, bh = max(bw * s, num_w), max(bh * s, num_h)
    ncx, ncy = (x1 + x2) / 2, (y1 + y2) / 2
    bx0 = ncx - random.uniform(*BODY_CX) * bw
    by0 = ncy - random.uniform(*BODY_CY) * bh
    bx0 = min(max(bx0, x2 - bw), x1)                                # keep the whole number inside
    by0 = min(max(by0, y2 - bh), y1)
    bx0 = min(max(bx0, img_x0), max(img_x0, img_x1 - bw))           # stay inside the real image
    by0 = min(max(by0, img_y0), max(img_y0, img_y1 - bh))
    return bx0, by0, bx0 + bw, by0 + bh


def number_box_px(label_path, digit_dir, W, H, own_box, number_text):
    """Union box (pixels) of this player's digits, or None if the digit boxes are missing/inconsistent."""
    stem = os.path.splitext(os.path.basename(str(label_path)))[0]
    dp = os.path.join(digit_dir, stem + ".txt")
    if not os.path.exists(dp):
        return None
    ox1, oy1, ox2, oy2 = own_box
    ds = []
    with open(dp) as fh:
        for line in fh:
            q = line.split()
            if len(q) < 5:
                continue
            cx, cy, w, h = (float(v) for v in q[1:5])
            if ox1 <= cx * W <= ox2 and oy1 <= cy * H <= oy2:
                ds.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    if not ds or len(ds) != len(str(number_text)):
        return None
    return (min(d[0] for d in ds), min(d[1] for d in ds), max(d[2] for d in ds), max(d[3] for d in ds))


def maybe_save(image, index):
    if not SAVE_DIR:
        return
    os.makedirs(SAVE_DIR, exist_ok=True)
    if len(os.listdir(SAVE_DIR)) < SAVE_MAX:
        import torchvision.utils as vutils
        vutils.save_image(image, os.path.join(SAVE_DIR, f"bodycrop_{index}.png"))
'''

IMPORT_ADD = '''\
# HCL body crop (training only, env BODY_CROP=1)
try:
    from utils import body_crop as _bc
except ImportError:
    import body_crop as _bc


'''

BLOCK = '''\
# HCL body crop (training only, env BODY_CROP=1): random body-like box around the real digits
_own_box = None
if _bc.ENABLED and state == 1 and random.random() < _bc.P:
    _nb = _bc.number_box_px(label_path, self.digit_box_dir, w_factor, h_factor, (x1, y1, x2, y2), number_text)
    if _nb is not None:
        _bb = _bc.body_like_box(*_nb, 0, 0, w_factor, h_factor, need_right=(0.75 if _force_real3 else 0.0))
        if _bb is not None:
            _bx0, _by0 = max(0, int(_bb[0])), max(0, int(_bb[1]))
            _bx1, _by1 = min(padded_w, int(_bb[2])), min(padded_h, int(_bb[3]))
            if _bx1 - _bx0 > 4 and _by1 - _by0 > 4:
                _own_box = (x1, y1, x2, y2)
                x_min, y_min, x_max, y_max = _bx0, _by0, _bx1, _by1
'''

OLD_COND = "if x_min <= cx * W <= x_min + cw and y_min <= cy * H <= y_min + ch:"
NEW_COND = ("if ((own_box is None and x_min <= cx * W <= x_min + cw and y_min <= cy * H <= y_min + ch) "
            "or (own_box is not None and own_box[0] <= cx * W <= own_box[2] and own_box[1] <= cy * H <= own_box[3])):")


def indent(text, pre):
    return "".join((pre + ln if ln.strip() else ln) for ln in text.splitlines(True))


def once(pattern, src, what):
    m = list(re.finditer(pattern, src, re.M))
    if len(m) != 1:
        sys.exit(f"ERROR: expected exactly 1 match for {what}, found {len(m)}. Nothing changed.")
    return m[0]


def main():
    bak = TARGET + ".bak_bc"
    if "--revert" in sys.argv:
        shutil.copy(bak, TARGET)
        print("restored", TARGET, "from", bak)
        return
    if not os.path.exists(TARGET):
        sys.exit(f"ERROR: {TARGET} not found - run this in the training folder.")
    src = open(TARGET).read()
    if MARK in src:
        sys.exit("Already patched. Nothing to do.")
    if "_make_three_from_two" not in src:
        sys.exit("ERROR: real3 patch not found in the dataset file. Nothing changed.")

    # 6) own-digit filter in the 3-digit builder
    once(re.escape(OLD_COND), src, "digit filter in _make_three_from_two")
    src = src.replace(OLD_COND, NEW_COND)
    # 5) signature
    sig = "def _make_three_from_two(self, crop, number_text, label_path, W, H, x_min, y_min):"
    once(re.escape(sig), src, "_make_three_from_two signature")
    src = src.replace(sig, sig[:-2] + ", own_box=None):")
    # 4) call site
    call = "image, number_text, label_path, w_factor, h_factor, x_min, y_min\n"
    once(re.escape(call), src, "_make_three_from_two call")
    src = src.replace(call, "image, number_text, label_path, w_factor, h_factor, x_min, y_min, own_box=_own_box\n")
    # 3) save hook after the crop line
    m = once(r"^([ \t]*)image = image\[:, y_min:y_max, x_min:x_max\][ \t]*\n", src, "crop line")
    src = src[:m.end()] + m.group(1) + "_bc.maybe_save(image, index)  # HCL body crop\n" + src[m.end():]
    # 2) the block before the crop comment
    m = once(r"^([ \t]*)# the box already covers the upper body[^\n]*\n", src, "crop comment")
    src = src[:m.start()] + indent(BLOCK, m.group(1)) + src[m.start():]
    # 1) import before the training class
    m = once(r"^class jerseyWithState_Dataset\b", src, "training dataset class")
    src = src[:m.start()] + IMPORT_ADD + src[m.start():]

    ast.parse(src)
    shutil.copy(TARGET, bak)
    open(TARGET, "w").write(src)
    open(HELPER, "w").write(HELPER_SRC)
    print("patched OK:", TARGET, "(backup", bak + ")  +", HELPER)
    print("use: BODY_CROP=1 [BODY_CROP_SAVE=/tmp/bc_check] python -u jersey_training_state_whole_digit.py ...")


if __name__ == "__main__":
    main()
