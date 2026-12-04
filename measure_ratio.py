#!/usr/bin/env python
"""Compare crop geometry: CLIENT TEST (body box in JSON) vs TRAINING (label box in txt).
Same definition on both sides: number box = union of the digit boxes of one player.
  r      = number height / crop-box height
  aspect = crop-box width / crop-box height
  cx,cy  = number centre inside the crop box (0..1)
Usage:
  python measure_ratio.py --test  ~/workspace_bhavana/data/JerseyNumber_Validation_Dataset \
                          --train ~/workspace_bhavana/data/Training_HCL \
                          --digits ~/workspace_bhavana/data/number_labels
"""
import os, json, glob, argparse
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--test', required=True)
ap.add_argument('--train', required=True)
ap.add_argument('--digits', required=True)
ap.add_argument('--max_train', type=int, default=0, help='0 = all')
a = ap.parse_args()


def show(name, rows):
    if not rows:
        print(f'\n{name}: no samples'); return
    r = np.array(rows)
    print(f'\n{name}  (n={len(r)})      p5     median    p95')
    for i, lab in enumerate(['number h / box h', 'box w / box h   ', 'number cx in box', 'number cy in box']):
        p = np.percentile(r[:, i], [5, 50, 95])
        print(f'  {lab:18s}  {p[0]:6.2f}   {p[1]:6.2f}   {p[2]:6.2f}')


# ---------- client test: JSON ----------
rows = []
for jp in sorted(glob.glob(os.path.join(a.test, 'labels', '*.json'))):
    try:
        d = json.load(open(jp))['data']['jersey']
    except Exception:
        continue
    for pl in d:
        bx, by, bw, bh = pl['body']['rect']
        nums = pl.get('numbers') or []
        if not nums or bw <= 0 or bh <= 0:
            continue
        x1 = min(n['rect'][0] for n in nums); y1 = min(n['rect'][1] for n in nums)
        x2 = max(n['rect'][0] + n['rect'][2] for n in nums); y2 = max(n['rect'][1] + n['rect'][3] for n in nums)
        rows.append(((y2 - y1) / bh, bw / bh, ((x1 + x2) / 2 - bx) / bw, ((y1 + y2) / 2 - by) / bh))
show('TEST  (client body box)', rows)

# ---------- training: label box + digit boxes ----------
rows, miss = [], 0
labs = sorted(glob.glob(os.path.join(a.train, 'labels', '*.txt')))
if a.max_train:
    labs = labs[:a.max_train]
for lp in labs:
    stem = os.path.splitext(os.path.basename(lp))[0]
    dp = os.path.join(a.digits, stem + '.txt')
    try:
        p = open(lp).readline().split()
        if len(p) < 5 or p[0] == '10' or not os.path.exists(dp):
            miss += 1; continue
        cx, cy, w, h = (float(v) for v in p[1:5])
    except Exception:
        miss += 1; continue
    ip = next((q for e in ('.jpg', '.jpeg', '.png') for q in [os.path.join(a.train, 'images', stem + e)] if os.path.exists(q)), None)
    if ip is None:
        miss += 1; continue
    W, H = Image.open(ip).size
    bx1, bx2, by1, by2 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    ds = []
    for line in open(dp):
        q = line.split()
        if len(q) >= 5:
            dcx, dcy, dw, dh = (float(v) for v in q[1:5])
            if bx1 <= dcx <= bx2 and by1 <= dcy <= by2:
                ds.append((dcx - dw / 2, dcy - dh / 2, dcx + dw / 2, dcy + dh / 2))
    if not ds:
        miss += 1; continue
    nx1 = min(t[0] for t in ds); ny1 = min(t[1] for t in ds); nx2 = max(t[2] for t in ds); ny2 = max(t[3] for t in ds)
    rows.append(((ny2 - ny1) / h, (w * W) / (h * H), ((nx1 + nx2) / 2 - bx1) / w, ((ny1 + ny2) / 2 - by1) / h))
show('TRAIN (label box)', rows)
print(f'\n(train labels skipped: no digit box / empty / no image = {miss})')
