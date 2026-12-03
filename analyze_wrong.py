#!/usr/bin/env python
"""Group wrong-prediction images by confusion pair, print size/session stats,
and save one contact-sheet PNG per top pair.
Usage: python analyze_wrong.py --dir results/Test/wrong_predictions/<stamp> --out analysis
"""
import os, re, argparse, collections, statistics
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument('--dir', required=True)
ap.add_argument('--out', default='analysis')
ap.add_argument('--top', type=int, default=6, help='top pairs per type')
ap.add_argument('--per', type=int, default=48, help='images per sheet')
ap.add_argument('--cols', type=int, default=8)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

R = {'S': re.compile(r'_S(\d)to(\d)'), 'D1': re.compile(r'_D1_(\d)to(\d)'),
     'D2': re.compile(r'_D2_(\d)to(\d)')}
groups = collections.defaultdict(list)   # (type, act, pred) -> [(path,w,h)]
sess = collections.Counter(); allsz = []
files = sorted(f for f in os.listdir(a.dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
for f in files:
    p = os.path.join(a.dir, f)
    try:
        w, h = Image.open(p).size
    except Exception:
        continue
    stem = os.path.splitext(f)[0]
    sess[stem.split('_')[0]] += 1
    allsz.append(h)
    for t, rx in R.items():
        m = rx.search(stem)
        if m:
            groups[(t, int(m.group(1)), int(m.group(2)))].append((p, w, h))

out = []
def P(s=''):
    print(s); out.append(s)

P(f'{len(files)} wrong images in {a.dir}')
if allsz:
    q = sorted(allsz)
    P(f'image height px: min {q[0]}  p25 {q[len(q)//4]}  median {q[len(q)//2]}  p75 {q[3*len(q)//4]}  max {q[-1]}')
    P('size buckets (height): ' + '  '.join(
        f'{lo}-{hi}:{sum(lo <= x < hi for x in q)}' for lo, hi in
        [(0, 60), (60, 90), (90, 120), (120, 160), (160, 220), (220, 10**6)]))
P('\nerrors per session prefix: ' + ', '.join(f'{k}:{v}' for k, v in sess.most_common(10)))

names = {'S': 'STATE', 'D1': 'DIGIT1', 'D2': 'DIGIT2'}
for t in ('S', 'D1', 'D2'):
    items = sorted(((k, v) for k, v in groups.items() if k[0] == t), key=lambda kv: -len(kv[1]))
    P(f'\n=== {names[t]}: top confusion pairs (actual -> predicted) ===')
    for (tt, ac, pr), v in items[:a.top]:
        hs = [x[2] for x in v]
        P(f'  {ac}->{pr}: {len(v):4d} images   median height {int(statistics.median(hs))}px')
        # contact sheet
        cell_w, cell_h = 96, 118
        sel = v[:a.per]
        cols = min(a.cols, len(sel)); rows = (len(sel) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * cell_w, rows * cell_h), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for i, (p, w, h) in enumerate(sel):
            im = Image.open(p).convert('RGB'); im.thumbnail((cell_w - 4, 96))
            x, y = (i % cols) * cell_w, (i // cols) * cell_h
            sheet.paste(im, (x + 2, y + 2))
            tag = os.path.basename(p).split('_')[2] + f' {h}px'
            d.text((x + 3, y + 100), tag, fill=(255, 255, 0))
        sheet.save(os.path.join(a.out, f'{t}_{ac}to{pr}.png'))
open(os.path.join(a.out, 'summary.txt'), 'w').write('\n'.join(out))
P(f'\nsheets + summary.txt saved in {a.out}/')
