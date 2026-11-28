"""3-digit jersey crops from REAL 2-digit crops: copy the first or last digit of the SAME image
and paste it directly after the last digit (same pixels, same size, same height, same gap).

No other jersey is used and nothing is recoloured, so the new digit looks exactly like the two
that are already there.  Only the digit's own pixels are pasted (soft edge), so no rectangle and
no seam is visible.  A crop with no room on its right is skipped (the crop is never stretched).

Inputs (YOLO-normalised, relative to the FULL image):
  upper label : <number> cx cy w h        (Training_HCL/labels)
  digit boxes : <digit> cx cy w h per row (training_dataset_Ying_V3/number_labels)

Preview only (writes original | generated side by side, changes nothing else):
  python three_digit_copy.py --n 40
"""
import os
import random
import argparse
from collections import Counter

import numpy as np
from PIL import Image, ImageFilter

B = os.path.expanduser("~/workspace/jersey_number_recognition_20260626/datasets")
HCL_DEFAULT = B + "/Dataset_Modified/Bhavana_Dataset/Training_HCL"
V3_DEFAULT = B + "/training_dataset_Ying_V3"
OUT_DEFAULT = os.path.expanduser("~/workspace/workspace_25_11_2026/three_digit_preview_copy")


def read_rows(path):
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
    def ramp(n):
        a = np.arange(n)
        return np.clip((np.minimum(a, a[::-1]) + 1) / (f + 1), 0, 1)
    return Image.fromarray((np.outer(ramp(h), ramp(w)) * 255).astype("uint8"), "L")


def digit_mask(patch):
    """Soft mask that is 1 on the digit (and its outline) and 0 on the plain jersey around it.
    Background colour = median of the four corners of the patch (a digit box rarely has ink there).
    Returns None when the digit has too little contrast to be separated."""
    a = patch.astype(np.float32)
    h, w = a.shape[:2]
    ch, cw = max(1, h // 6), max(1, w // 6)
    corners = np.concatenate([a[:ch, :cw].reshape(-1, 3), a[:ch, -cw:].reshape(-1, 3),
                              a[-ch:, :cw].reshape(-1, 3), a[-ch:, -cw:].reshape(-1, 3)], 0)
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(a - bg, axis=2)
    top = np.percentile(dist, 90)
    if top < 30.0:
        return None
    m = np.clip((dist - 0.15 * top) / (0.45 * top), 0, 1)
    if m.mean() < 0.03:
        return None
    img = Image.fromarray((m * 255).astype("uint8"), "L").filter(ImageFilter.MaxFilter(3))
    return img.filter(ImageFilter.GaussianBlur(1.0))


def compose_three(crop, mine, rng=random):
    """crop: PIL RGB upper-body crop.  mine: [(digit, x1, y1, x2, y2)] of the 2 real digits in crop
    pixels, sorted left->right.  Returns (new_crop, info) or (None, reason).  Same size as crop."""
    cw, ch = crop.size
    first, last = mine
    gap = max(1, int(round(last[1] - first[3])))              # the real gap between the 2 digits
    src_name, src = rng.choice((("first", first), ("last", last)))
    sx1, sy1, sx2, sy2 = (int(round(v)) for v in src[1:])
    sx1, sy1, sx2, sy2 = max(0, sx1), max(0, sy1), min(cw, sx2), min(ch, sy2)
    sw, sh = sx2 - sx1, sy2 - sy1
    if sw < 2 or sh < 2:
        return None, "tiny_digit"

    # destination: right after the last digit, vertically centred on it
    dst_x1 = int(round(last[3])) + gap
    dst_y1 = int(round((last[2] + last[4]) / 2 - sh / 2))
    if dst_x1 + sw > cw - 1 or dst_y1 < 0 or dst_y1 + sh > ch:
        return None, "no_room_on_the_right"

    # small margin so the soft edge has something to blend; never reaches the neighbour digit
    m = max(1, int(round(0.1 * sh)))
    mx = max(0, min(m, gap // 2 - 1))
    px1, py1 = max(0, sx1 - mx), max(0, sy1 - m)
    px2, py2 = min(cw, sx2 + mx), min(ch, sy2 + m)
    arr = np.asarray(crop, dtype=np.uint8)
    patch = arr[py1:py2, px1:px2]
    pil_patch = Image.fromarray(patch)

    mask = digit_mask(patch)
    kind = "digit"
    if mask is None:                                          # low contrast: feathered rectangle
        mask = feather_mask(pil_patch.width, pil_patch.height, max(1, int(0.15 * min(pil_patch.size))))
        kind = "patch"
    dx, dy = dst_x1 - (sx1 - px1), dst_y1 - (sy1 - py1)
    out = crop.copy()
    out.paste(pil_patch, (dx, dy), mask)
    return out, {"source": src_name, "gap": gap, "mask": kind}


def make_three_from_two(img, upper, digit_rows, number, rng=random):
    """img: PIL full frame; upper: normalised (cx,cy,w,h); digit_rows from number_labels."""
    W, H = img.size
    ux1, uy1, ux2, uy2 = (int(round(v)) for v in to_xyxy(*upper, W, H))
    ux1, uy1, ux2, uy2 = max(0, ux1), max(0, uy1), min(W, ux2), min(H, uy2)
    if ux2 - ux1 < 32 or uy2 - uy1 < 32:
        return None, "small_crop"
    crop = img.crop((ux1, uy1, ux2, uy2)).convert("RGB")
    mine = []
    for d, cx, cy, w, h in digit_rows:
        if ux1 <= cx * W <= ux2 and uy1 <= cy * H <= uy2:
            x1, y1, x2, y2 = to_xyxy(cx, cy, w, h, W, H)
            mine.append((d, x1 - ux1, y1 - uy1, x2 - ux1, y2 - uy1))
    mine.sort(key=lambda t: (t[1] + t[3]) / 2)
    if len(mine) != 2:
        return None, "wrong_digit_box_count"
    if [t[0] for t in mine] != list(number):
        return None, "digit_class_mismatch"
    out, info = compose_three(crop, mine, rng)
    if out is not None:
        info["orig"] = crop
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcl", default=HCL_DEFAULT)
    ap.add_argument("--v3", default=V3_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--scan", type=int, default=4000)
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
        stats["mask_" + info["mask"]] += 1
        if saved < a.n:
            o = info["orig"]
            sheet = Image.new("RGB", (o.width * 2 + 10, o.height), (255, 255, 255))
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
