"""Small-digit oversampling via a WeightedRandomSampler (no dataset/model change).

Goes in utils/small_digit_sampler.py. Used by the training script only when
SD_OVERSAMPLE=1 is set; otherwise training is exactly as before.

Size of a sample = digit height in ORIGINAL pixels:
  * measured from DIGIT_BOX_DIR/<stem>.txt (digits whose centre is inside the
    label box) when that file exists,
  * otherwise estimated as  label_box_height_px * median(digit_h / label_box_h)
    measured on the images that have both.
Empty-label images (state0) keep weight 1.

weight = clip((ref / size) ** SD_POWER, 1, SD_MAX_W),  ref = SD_REF_PCT percentile

Env vars: SD_POWER (0.5), SD_MAX_W (3), SD_REF_PCT (50), DIGIT_BOX_DIR.

Dry run (prints the table, no training):
  python utils/small_digit_sampler.py --data <.../Training_HCL>
"""
import argparse
import glob
import os
import time

import numpy as np

BINS = [0, 12, 17, 24, 35, 50, 1e9]
DEFAULT_DIGIT_DIR = os.path.expanduser(
    "~/workspace/jersey_number_recognition_20260626/datasets/"
    "training_dataset_Ying_V3/number_labels"
)


def compute_weights(label_paths, image_paths, digit_dir, power=0.5, max_w=3.0, ref_pct=50.0):
    from PIL import Image

    n = len(label_paths)
    up_h = np.full(n, np.nan)
    dg_h = np.full(n, np.nan)
    for i, (lp, ip) in enumerate(zip(label_paths, image_paths)):
        try:
            with open(lp) as fh:
                parts = fh.readline().split()
            if len(parts) < 5:
                continue  # empty label -> state0
            cx, cy, w, h = (float(v) for v in parts[1:5])
            with Image.open(ip) as im:
                H = im.size[1]
        except Exception:
            continue
        up_h[i] = h * H
        dpath = os.path.join(digit_dir, os.path.splitext(os.path.basename(str(lp)))[0] + ".txt")
        if os.path.exists(dpath):
            x1, x2, y1, y2 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
            hs = []
            with open(dpath) as fh:
                for line in fh:
                    q = line.split()
                    if len(q) < 5:
                        continue
                    dcx, dcy, dh = float(q[1]), float(q[2]), float(q[4])
                    if x1 <= dcx <= x2 and y1 <= dcy <= y2:
                        hs.append(dh)
            if hs:
                dg_h[i] = float(np.median(hs)) * H

    have = ~np.isnan(dg_h)
    ratio = float(np.median(dg_h[have] / up_h[have])) if have.any() else 1.0
    size = dg_h.copy()
    est = ~have & ~np.isnan(up_h)
    size[est] = up_h[est] * ratio
    ok = ~np.isnan(size)
    ref = float(np.percentile(size[ok], ref_pct))
    w = np.ones(n)
    w[ok] = np.clip((ref / np.maximum(size[ok], 1.0)) ** power, 1.0, max_w)
    info = dict(n=n, measured=int(have.sum()), estimated=int(est.sum()),
                empty=int((~ok).sum()), ratio=ratio, ref=ref)
    return w, size, info


def print_table(w, size, info):
    ok = ~np.isnan(size)
    print(f"[small-digit] {info['n']} images: {info['measured']} with measured digit boxes, "
          f"{info['estimated']} estimated (digit/label-box ratio {info['ratio']:.3f}), "
          f"{info['empty']} empty/unsized")
    print(f"[small-digit] digit height px: p10 {np.percentile(size[ok],10):.0f}  "
          f"p25 {np.percentile(size[ok],25):.0f}  median {info['ref']:.0f}  "
          f"p75 {np.percentile(size[ok],75):.0f}  p90 {np.percentile(size[ok],90):.0f}")
    tot, totw = ok.sum(), w[ok].sum()
    print(f"[small-digit] {'height px':<11}{'images':>8}{'share now':>11}{'share after':>13}")
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = ok & (size >= lo) & (size < hi)
        hs = f"{int(hi)}" if hi < 1e8 else "+"
        print(f"[small-digit] {lo:>3}-{hs:<7}{m.sum():>8}{m.sum()/tot*100:>10.1f}%{w[m].sum()/totw*100:>12.1f}%")
    print(f"[small-digit] weights min {w.min():.2f} mean {w.mean():.2f} max {w.max():.2f}")


def build_sampler(train_dataset):
    import torch
    from torch.utils.data import WeightedRandomSampler

    power = float(os.environ.get("SD_POWER", "0.5"))
    max_w = float(os.environ.get("SD_MAX_W", "3"))
    ref_pct = float(os.environ.get("SD_REF_PCT", "50"))
    digit_dir = os.environ.get("DIGIT_BOX_DIR", DEFAULT_DIGIT_DIR)

    base, idx = train_dataset, None
    if hasattr(train_dataset, "indices") and hasattr(train_dataset, "dataset"):  # Subset
        base, idx = train_dataset.dataset, np.asarray(train_dataset.indices)

    t0 = time.time()
    w, size, info = compute_weights(list(base.labels_files), list(base.images_files),
                                    digit_dir, power, max_w, ref_pct)
    print(f"[small-digit] sampler ON (power={power}, max_w={max_w}, ref_pct={ref_pct}) "
          f"computed in {time.time()-t0:.0f}s")
    print_table(w, size, info)
    if info["measured"] == 0:
        print("[small-digit] WARNING: no digit boxes found in " + digit_dir +
              " -> sizes are the label-box height only")

    n_orig, n_total = len(w), len(base)
    if n_total > n_orig:  # extra real-copy 3-digit samples: neutral weight
        w = np.concatenate([w, np.full(n_total - n_orig, w.mean())])
        print(f"[small-digit] {n_total - n_orig} extra samples given neutral weight {w.mean():.2f}")
    if idx is not None:
        w = w[idx]
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                 num_samples=len(train_dataset), replacement=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with images/ and labels/")
    ap.add_argument("--digit_dir", default=os.environ.get("DIGIT_BOX_DIR", DEFAULT_DIGIT_DIR))
    ap.add_argument("--power", type=float, default=0.5)
    ap.add_argument("--max_w", type=float, default=3.0)
    ap.add_argument("--ref_pct", type=float, default=50.0)
    a = ap.parse_args()
    labs = sorted(glob.glob(os.path.join(a.data, "labels", "*.txt")))
    imgs = []
    for lp in labs:
        stem = os.path.splitext(os.path.basename(lp))[0]
        g = glob.glob(os.path.join(a.data, "images", stem + ".*"))
        imgs.append(g[0] if g else "")
    w, size, info = compute_weights(labs, imgs, a.digit_dir, a.power, a.max_w, a.ref_pct)
    print_table(w, size, info)
