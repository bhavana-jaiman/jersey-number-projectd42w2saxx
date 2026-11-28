"""Build 3-digit jersey crops from real 2-digit training crops (preview + reusable function).

Idea: take an image whose jersey number has 2 digits, copy the pixels of the
first or last digit (random), and paste the copy directly to the right of the
last digit with the same size, same height and the same gap as between the
two real digits.  The result looks like a real 3-digit number.

Inputs (all YOLO-normalised, relative to the FULL image):
  upper label : <number> cx cy w h        (Training_HCL/labels or upper_labels)
  digit boxes : <digit> cx cy w h per row (training_dataset_Ying_V3/number_labels)

Usage (preview only, writes side-by-side PNGs, changes nothing else):
  python three_digit_from_two.py --n 40
"""
import os
import random
import argparse
from collections import Counter

import numpy as np
from PIL import Image

B = os.path.expanduser("~/workspace/jersey_number_recognition_20260626/datasets")
HCL_DEFAULT = B + "/Dataset_Modified/Bhavana_Dataset/Training_HCL"
V3_DEFAULT = B + "/training_dataset_Ying_V3"
OUT_DEFAULT = os.path.expanduser("~/workspace/workspace_25_11_2026/three_digit_preview")


def read_rows(path):
    """[(first_token, cx, cy, w, h), ...] for every row with 5 columns."""
    rows = []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 5:
                rows.append((p[0],) + tuple(float(v) for v in p[1:5]))
    return rows


def find_image(folder, stem):
    for ext in (".jpg", ".jpeg", ".png"):
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None


def to_xyxy(cx, cy, w, h, W, H):
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def feather_mask(w, h, f):
    """Soft-edged mask so the pasted patch blends with the jersey."""
    def ramp(n):
        a = np.arange(n)
        return np.clip((np.minimum(a, a[::-1]) + 1) / (f + 1), 0, 1)
    m = np.outer(ramp(h), ramp(w))
    return Image.fromarray((m * 255).astype("uint8"), "L")


def make_three_from_two(img, upper, digit_rows, number, rng=random):
    """
    img        : PIL image (full frame)
    upper      : (cx, cy, w, h) normalised upper-body box of the player
    digit_rows : [(digit, cx, cy, w, h), ...] from number_labels (may hold other players)
    number     : jersey number string, e.g. "18"
    returns (new_crop, info)  or  (None, reason)
    """
    W, H = img.size
    ux1, uy1, ux2, uy2 = (int(round(v)) for v in to_xyxy(*upper, W, H))
    ux1, uy1, ux2, uy2 = max(0, ux1), max(0, uy1), min(W, ux2), min(H, uy2)
    if ux2 - ux1 < 32 or uy2 - uy1 < 32:
        return None, "small_crop"
    crop = img.crop((ux1, uy1, ux2, uy2)).convert("RGB")
    cw, ch = crop.size

    # keep only the digits of THIS player (centre inside the upper-body box)
    mine = []
    for d, cx, cy, w, h in digit_rows:
        if ux1 <= cx * W <= ux2 and uy1 <= cy * H <= uy2:
            x1, y1, x2, y2 = to_xyxy(cx, cy, w, h, W, H)
            mine.append((d, x1 - ux1, y1 - uy1, x2 - ux1, y2 - uy1))
    mine.sort(key=lambda t: (t[1] + t[3]) / 2)          # left -> right
    if len(mine) != 2:
        return None, "wrong_digit_box_count"
    if [t[0] for t in mine] != list(number):
        return None, "digit_class_mismatch"

    first, last = mine
    gap = max(1, int(round(last[1] - first[3])))        # real gap between the 2 digits
    src_name, src = rng.choice((("first", first), ("last", last)))
    sx1, sy1, sx2, sy2 = (int(round(v)) for v in src[1:])
    sw, sh = sx2 - sx1, sy2 - sy1
    if sw < 2 or sh < 2:
        return None, "tiny_digit"

    # source patch with a small margin so edges blend
    m = max(1, int(round(0.1 * sh)))                    # vertical margin
    mx = max(0, min(m, gap // 2 - 1))                   # horizontal margin: never reach the neighbour digit
    px1, py1 = max(0, sx1 - mx), max(0, sy1 - m)
    px2, py2 = min(cw, sx2 + mx), min(ch, sy2 + m)
    patch = crop.crop((px1, py1, px2, py2))

    # destination: right after the last digit, vertically centred on it
    dst_x1 = int(round(last[3])) + gap
    dst_y1 = int(round((last[2] + last[4]) / 2 - sh / 2))
    if dst_x1 + sw > cw - 1 or dst_y1 < 0 or dst_y1 + sh > ch:
        return None, "no_room_on_the_right"

    dx = dst_x1 - (sx1 - px1)
    dy = dst_y1 - (sy1 - py1)
    f = max(1, int(0.08 * min(patch.size)))
    out = crop.copy()
    out.paste(patch, (dx, dy), feather_mask(patch.size[0], patch.size[1], f))
    return out, {"orig": crop, "source": src_name, "gap": gap, "digit_h": sh}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcl", default=HCL_DEFAULT)
    ap.add_argument("--v3", default=V3_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--n", type=int, default=40, help="how many previews to save")
    ap.add_argument("--scan", type=int, default=4000, help="how many label files to scan")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for f in os.listdir(a.hcl + "/labels") if f.endswith(".txt"))
    rng.shuffle(files)

    stats, saved = Counter(), 0
    for f in files[: a.scan]:
        stem = f[:-4]
        rows = read_rows(os.path.join(a.hcl, "labels", f))
        if not rows:
            stats["empty_label"] += 1
            continue
        number = rows[0][0]
        if not (number.isdigit() and len(number) == 2):
            stats["not_a_2_digit_number"] += 1
            continue
        dpath = os.path.join(a.v3, "number_labels", f)
        ipath = find_image(a.hcl + "/images", stem)
        if not os.path.exists(dpath) or ipath is None:
            stats["no_digit_file_or_image"] += 1
            continue
        stats["2_digit_candidates"] += 1
        res, info = make_three_from_two(Image.open(ipath), rows[0][1:], read_rows(dpath), number, rng)
        if res is None:
            stats[info] += 1
            continue
        stats["ok"] += 1
        if saved < a.n:
            o = info["orig"]
            sheet = Image.new("RGB", (o.width + res.width + 10, max(o.height, res.height)), (255, 255, 255))
            sheet.paste(o, (0, 0))
            sheet.paste(res, (o.width + 10, 0))
            sheet.save(os.path.join(a.out, f"{stem}_{number}_{info['source']}.png"))
            saved += 1

    print("scanned label files:", min(a.scan, len(files)))
    for k, v in stats.most_common():
        print(f"  {k}: {v}")
    print("saved previews:", saved, "->", a.out)


if __name__ == "__main__":
    main()
