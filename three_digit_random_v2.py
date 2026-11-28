"""3-digit jersey crops from real 2-digit crops, with a RANDOM third digit.

Differences from three_digit_from_two.py
  1. The third digit is a random digit 0-9, cut from another real jersey (a
     "digit bank" built from number_labels). The donor is chosen to have a
     similar colour and height to the digit it follows.
  2. Only the digit pixels are pasted (colour-distance mask), so no square patch
     is visible on the jersey.
  3. Crops with no room on the right are no longer skipped: the canvas is
     extended to the right with background taken from the gap between the two
     real digits, and the result is squeezed back to the original width, as a
     real 3-digit number looks in the same box. (default: keep it wider, --squeeze to shrink back)
  4. The donor digit is recoloured to the ink colour of the digit before it.

Usage (preview only):
  python three_digit_random.py --n 40
  (first run builds ~/workspace/workspace_25_11_2026/digit_bank.pkl, then reuses it)
"""
import os
import math
import pickle
import random
import argparse
from collections import Counter

import numpy as np
from PIL import Image, ImageFilter

B = os.path.expanduser("~/workspace/jersey_number_recognition_20260626/datasets")
HCL_DEFAULT = B + "/Dataset_Modified/Bhavana_Dataset/Training_HCL"
V3_DEFAULT = B + "/training_dataset_Ying_V3"
OUT_DEFAULT = os.path.expanduser("~/workspace/workspace_25_11_2026/three_digit_preview_random")
BANK_DEFAULT = os.path.expanduser("~/workspace/workspace_25_11_2026/digit_bank.pkl")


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


# --------------------------------------------------------------------------- bank
def build_bank(hcl, v3, path, n_images=3000, seed=0, min_h=20):
    """Cut single-digit crops (class 0-9) out of real images using number_labels."""
    rng = random.Random(seed)
    files = sorted(f for f in os.listdir(v3 + "/number_labels") if f.endswith(".txt"))
    rng.shuffle(files)
    digits, crops, refs, stems = [], [], [], []
    used = 0
    for f in files:
        if used >= n_images:
            break
        stem = f[:-4]
        ip = find_image(hcl + "/images", stem)
        if ip is None:
            continue
        rows = read_rows(os.path.join(v3, "number_labels", f))
        if not rows:
            continue
        img = Image.open(ip).convert("RGB")
        W, H = img.size
        used += 1
        for d, cx, cy, w, h in rows:
            if not d.isdigit():
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in to_xyxy(cx, cy, w, h, W, H))
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            bw, bh = x2 - x1, y2 - y1
            if bh < min_h or bw < 5 or not (0.08 <= bw / bh <= 1.2):
                continue
            a = np.asarray(img.crop((x1, y1, x2, y2)), dtype=np.uint8)
            digits.append(int(d))
            crops.append(a)
            refs.append(a.reshape(-1, 3).mean(0))
            stems.append(stem)
    bank = {"digit": np.array(digits), "crop": crops,
            "ref": np.array(refs, dtype=np.float32), "h": np.array([c.shape[0] for c in crops]),
            "stem": np.array(stems)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(bank, fh)
    return bank


def load_bank(hcl, v3, path):
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    print("building digit bank (one time) ->", path)
    b = build_bank(hcl, v3, path)
    print("  bank size:", len(b["digit"]), "per digit:", dict(sorted(Counter(b["digit"].tolist()).items())))
    return b


def pick_donor(bank, want_h, ref_colour, stem, rng, max_colour=90.0, top=8):
    """Random digit class; among its crops take one near in colour and height.
    A class whose best crop is too different in colour is skipped (another class is tried)."""
    ref = np.asarray(ref_colour, dtype=np.float32)
    classes = list(range(10))
    rng.shuffle(classes)
    for d in classes:
        idx = np.where((bank["digit"] == d) & (bank["stem"] != stem))[0]
        if len(idx) == 0:
            continue
        col = np.linalg.norm(bank["ref"][idx] - ref, axis=1)
        ok = np.where(col < max_colour)[0]
        if len(ok) == 0:
            continue
        hp = 150.0 * np.abs(np.log(want_h / bank["h"][idx[ok]]))
        order = ok[np.argsort(col[ok] + hp)[:top]]
        j = idx[rng.choice(order.tolist())]
        return d, bank["crop"][j]
    return None


# ------------------------------------------------------------------------ compose
def digit_alpha(patch, lo=30.0, hi=90.0):
    """1 on digit pixels, 0 on the donor's own background (colour distance from its border)."""
    a = patch.astype(np.float32)
    ring = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]], 0)
    bg = np.median(ring, axis=0)
    dist = np.linalg.norm(a - bg, axis=2)
    al = np.clip((dist - lo) / (hi - lo), 0, 1)
    return Image.fromarray((al * 255).astype("uint8"), "L").filter(ImageFilter.GaussianBlur(0.6))


def ink_colour(a):
    """Typical colour of the digit strokes: the pixels farthest from the border (background) colour."""
    a = a.astype(np.float32)
    ring = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]], 0)
    bg = np.median(ring, axis=0)
    dist = np.linalg.norm(a - bg, axis=2)
    thr = np.percentile(dist, 75)
    return np.median(a[dist >= thr], axis=0)


def make_three_random(img, upper, digit_rows, number, bank, stem="", rng=random, squeeze=False):
    """returns (new_crop, info) or (None, reason). new_crop has the same size as the 2-digit crop."""
    W, H = img.size
    ux1, uy1, ux2, uy2 = (int(round(v)) for v in to_xyxy(*upper, W, H))
    ux1, uy1, ux2, uy2 = max(0, ux1), max(0, uy1), min(W, ux2), min(H, uy2)
    if ux2 - ux1 < 32 or uy2 - uy1 < 32:
        return None, "small_crop"
    crop = img.crop((ux1, uy1, ux2, uy2)).convert("RGB")
    cw, ch = crop.size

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

    return compose_three(crop, mine, bank, stem, rng, squeeze)


def compose_three(crop, mine, bank, stem="", rng=random, squeeze=False):
    """crop: PIL RGB upper-body crop. mine: [(digit, x1, y1, x2, y2)] of the 2 real digits, in crop
    pixels, sorted left->right. Returns (new_crop, info) or (None, reason)."""
    cw, ch = crop.size
    first, last = mine
    gap = max(2, int(round(last[1] - first[3])))
    lx1, ly1, lx2, ly2 = (int(round(v)) for v in last[1:])
    lx1, ly1, lx2, ly2 = max(0, lx1), max(0, ly1), min(cw, lx2), min(ch, ly2)
    sh = ly2 - ly1
    if sh < 8 or lx2 - lx1 < 3:
        return None, "tiny_digit"

    arr = np.asarray(crop, dtype=np.uint8)
    ref = arr[ly1:ly2, lx1:lx2].reshape(-1, 3).mean(0)
    got = pick_donor(bank, sh, ref, stem, rng)
    if got is None:
        return None, "no_donor"
    dgt, dpatch = got

    # donor scaled to the same height, width keeps its own proportions ('1' stays thin)
    dh = sh
    dw = max(2, int(round(dpatch.shape[1] * sh / dpatch.shape[0])))
    donor = Image.fromarray(dpatch).resize((dw, dh), Image.LANCZOS)
    # Re-paint the donor with the ink colour of the digit it follows, using stroke coverage t (0..1):
    # t = how far a pixel lies between the donor's background colour and the donor's ink colour.
    # This removes the donor's background tint from anti-aliased edges (no coloured fringe) and
    # keeps a little of the donor's shading so the stroke is not flat.
    da = np.asarray(donor).astype(np.float32)
    ring = np.concatenate([da[0], da[-1], da[:, 0], da[:, -1]], 0)
    bg_d, ink_d = np.median(ring, axis=0), ink_colour(da.astype(np.uint8))
    v = ink_d - bg_d
    if float(v @ v) < 20.0 ** 2:                       # donor has no clear stroke/background contrast
        return None, "no_donor"
    t = np.clip(((da - bg_d) @ v) / float(v @ v), 0, 1)
    ink_last = ink_colour(arr[ly1:ly2, lx1:lx2])
    paint = ink_last + 0.5 * (da - ink_d) * t[..., None]
    donor = Image.fromarray(np.clip(paint, 0, 255).astype(np.uint8))
    alpha = Image.fromarray((np.clip((t - 0.1) / 0.8, 0, 1) * 255).astype("uint8"), "L").filter(ImageFilter.GaussianBlur(0.5))

    dst_x1 = lx2 + gap
    dst_y1 = int(round((ly1 + ly2) / 2 - dh / 2))
    right = max(2, int(0.15 * sh))
    new_w = max(cw, dst_x1 + dw + right)

    canvas = Image.new("RGB", (new_w, ch))
    canvas.paste(crop, (0, 0))
    if new_w > cw:
        # background for the new area: rows of the real gap between the two digits, repeated
        gx1, gx2 = int(round(first[3])), int(round(last[1]))
        strip = arr[:, max(0, gx1):max(gx1 + 1, min(cw, gx2))]
        row_bg = np.median(strip, axis=1).astype(np.uint8)             # (ch, 3)
        ext = np.repeat(row_bg[:, None, :], new_w - cw, axis=1)
        canvas.paste(Image.fromarray(ext), (cw, 0))
        # the strip may be 1-2 px wide and noisy: smooth the seam
        canvas.paste(canvas.crop((cw, 0, new_w, ch)).filter(ImageFilter.GaussianBlur(1.0)), (cw, 0))
    # clear the original right-hand side where the new digit lands is not needed:
    # the destination is background by construction (it is to the right of the last digit)
    canvas.paste(donor, (dst_x1, dst_y1), alpha)

    # default: keep the digits undistorted and let the crop be wider (a real 3-digit box is wider too)
    out = canvas.resize((cw, ch), Image.LANCZOS) if (squeeze and new_w > cw) else canvas
    return out, {"orig": crop, "digit": dgt, "gap": gap, "squeezed": new_w > cw}


# ---------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcl", default=HCL_DEFAULT)
    ap.add_argument("--v3", default=V3_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--bank", default=BANK_DEFAULT)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--scan", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--squeeze", action="store_true", help="squeeze the widened crop back to the old width")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    bank = load_bank(a.hcl, a.v3, a.bank)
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
        res, info = make_three_random(Image.open(ipath), rows[0][1:], read_rows(dpath), number, bank, stem, rng, a.squeeze)
        if res is None:
            stats[info] += 1
            continue
        stats["ok"] += 1
        stats["ok_squeezed" if info["squeezed"] else "ok_had_room"] += 1
        if saved < a.n:
            o = info["orig"]
            sheet = Image.new("RGB", (o.width + res.width + 10, max(o.height, res.height)), (255, 255, 255))
            sheet.paste(o, (0, 0))
            sheet.paste(res, (o.width + 10, 0))
            sheet.save(os.path.join(a.out, f"{stem}_{number}_add{info['digit']}.png"))
            saved += 1

    print("scanned label files:", min(a.scan, len(files)))
    for k, v in stats.most_common():
        print(f"  {k}: {v}")
    print("saved previews:", saved, "->", a.out)


if __name__ == "__main__":
    main()
