cd ~/workspace20261224
cat > utils/digit_occlusion.py << 'EOF'
# HCL Change: digit-box occlusion + stroke-thickness augmentation (training only).
# Off by default. Enable with DIGIT_OCC=1 and/or STROKE_AUG=1. Labels are NOT changed.
# v2: bar thickness capped; thin digits (e.g. "1") never get vertical bars or stroke thinning,
#     so a digit is never fully erased while its label stays.
import os
import random
import torch
import torch.nn.functional as F

OCC_ON = os.environ.get("DIGIT_OCC", "0") == "1"
OCC_P = float(os.environ.get("DIGIT_OCC_P", "0.3"))
OCC_MIN = float(os.environ.get("DIGIT_OCC_MIN", "0.15"))
OCC_MAX = float(os.environ.get("DIGIT_OCC_MAX", "0.35"))
BAR_MAX = float(os.environ.get("DIGIT_OCC_BAR_MAX", "0.25"))
THIN_MAX = float(os.environ.get("DIGIT_OCC_THIN_MAX", "0.30"))
STROKE_ON = os.environ.get("STROKE_AUG", "0") == "1"
STROKE_P = float(os.environ.get("STROKE_P", "0.15"))
SAVE_DIR = os.environ.get("DIGIT_OCC_SAVE", "")
SAVE_MAX = int(os.environ.get("DIGIT_OCC_SAVE_MAX", "60"))
ENABLED = OCC_ON or STROKE_ON
_saved = 0
if OCC_ON:
    print(f"[digit-occ] ON (v2): p={OCC_P}, cover {OCC_MIN}-{OCC_MAX}, bar<={BAR_MAX} of digit width, thin digits protected")
if STROKE_ON:
    print(f"[stroke-aug] ON (v2): p={STROKE_P}, thin digits skipped")


def digit_boxes_px(label_path, digit_dir, W, H, own_box, number_text):
    """[(box, digit_char), ...] in full-frame pixels, left to right.
    Same matching rule as body_crop.number_box_px; [] if missing or inconsistent."""
    if not digit_dir:
        return []
    stem = os.path.splitext(os.path.basename(str(label_path)))[0]
    dp = os.path.join(digit_dir, stem + ".txt")
    if not os.path.exists(dp):
        return []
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
    text = str(number_text)
    if len(ds) != len(text):
        return []
    ds.sort(key=lambda d: d[0])
    return list(zip(ds, text))


def _clip(b, W, H):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    return max(0, x1), max(0, y1), min(W, x2), min(H, y2)


def _color(img, box):
    # 70%: colour from just outside the digit (jersey/skin-like), 30%: random colour
    C, H, W = img.shape
    x1, y1, x2, y2 = box
    if random.random() < 0.7:
        y = random.choice([max(0, y1 - 3), min(H - 1, y2 + 2)])
        x = min(W - 1, random.randint(x1, max(x1, x2 - 1)))
        return img[:, y, x].clone()
    return torch.rand(C)


def _bar(img, box, cover, thin):
    # pole / arm crossing the digit; thickness capped so a stroke is never fully hidden
    x1, y1, x2, y2 = box
    bw = x2 - x1
    t = max(1, int(bw * min(cover, BAR_MAX)))
    if thin:
        t = max(1, t // 2)
    c = _color(img, box)
    if not thin and random.random() < 0.5:
        cx = random.randint(x1, max(x1, x2 - t))
        img[:, y1:y2, cx:cx + t] = c.view(-1, 1, 1)
        return
    if thin:
        # strongly slanted, so it crosses the "1" instead of running along it
        ax, bx = x1 - bw, x2 + bw
        if random.random() < 0.5:
            ax, bx = bx, ax
    else:
        ax, bx = random.uniform(x1, x2), random.uniform(x1, x2)
    ys = torch.arange(y1, y2).view(-1, 1).float()
    xs = torch.arange(x1, x2).view(1, -1).float()
    xl = ax + (bx - ax) * (ys - y1) / max(1, y2 - y1)
    mask = (xs - xl).abs() <= t / 2
    region = img[:, y1:y2, x1:x2]
    region[:, mask] = c.view(-1, 1)


def _patch(img, box, cover, thin):
    # hand / another player covering part of the digit
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    c = _color(img, box).view(-1, 1, 1)
    if thin:
        # only a band across the top or bottom, so the stroke stays visible
        ph = max(1, int(bh * min(cover, THIN_MAX)))
        py = y1 if random.random() < 0.5 else y2 - ph
        img[:, py:py + ph, x1:x2] = c
        return
    area = cover * bw * bh
    pw = int(min(bw, max(1, (area * random.uniform(0.5, 2.0)) ** 0.5)))
    ph = int(min(bh, max(1, area / max(pw, 1))))
    px = random.choice([x1, x2 - pw, random.randint(x1, max(x1, x2 - pw))])
    py = random.choice([y1, y2 - ph, random.randint(y1, max(y1, y2 - ph))])
    img[:, py:py + ph, px:px + pw] = c


def _stroke(img, box, r):
    # thicken / thin strokes by about 1 px at the final 96x96 resolution
    x1, y1, x2, y2 = box
    k = 2 * r + 1
    if min(x2 - x1, y2 - y1) < 3 * k:
        return
    roi = img[:, y1:y2, x1:x2].unsqueeze(0)
    if random.random() < 0.5:
        out = F.max_pool2d(roi, k, 1, r)       # light regions grow
    else:
        out = -F.max_pool2d(-roi, k, 1, r)     # dark regions grow
    img[:, y1:y2, x1:x2] = out[0]


def apply_tensor(image, label_path, digit_dir, W, H, own_box, number_text, off_x, off_y):
    """image: CxHxW float tensor in [0,1], already cropped at (off_x, off_y) of the full frame."""
    global _saved
    do_stroke = STROKE_ON and random.random() < STROKE_P
    do_occ = OCC_ON and random.random() < OCC_P
    if not (do_stroke or do_occ):
        return image
    items = digit_boxes_px(label_path, digit_dir, W, H, own_box, number_text)
    if not items:
        return image
    C, h, w = image.shape
    boxes = []
    for b, ch in items:
        cb = _clip((b[0] - off_x, b[1] - off_y, b[2] - off_x, b[3] - off_y), w, h)
        if cb[2] - cb[0] >= 3 and cb[3] - cb[1] >= 3:
            thin = ch == "1" or (cb[2] - cb[0]) < 0.4 * (cb[3] - cb[1])
            boxes.append((cb, thin))
    if not boxes:
        return image
    img = image.clone()
    if do_stroke:
        r = max(1, round(w / 96))  # crop is later resized to 96 px wide
        for b, thin in boxes:
            if not thin:
                _stroke(img, b, r)
    if do_occ:
        b, thin = random.choice(boxes)   # occlude ONE digit only
        random.choice([_bar, _patch])(img, b, random.uniform(OCC_MIN, OCC_MAX), thin)
    if SAVE_DIR and _saved < SAVE_MAX:
        import torchvision.utils as vutils
        os.makedirs(SAVE_DIR, exist_ok=True)
        vutils.save_image(img, os.path.join(SAVE_DIR, f"occ_{os.getpid()}_{_saved}.png"))
        _saved += 1
    return img
EOF
python -c "import ast; ast.parse(open('utils/digit_occlusion.py').read()); print('OK')"
