#!/usr/bin/env python
"""Accuracy split for 1-digit and 2-digit numbers, client rule: 1-digit target is [digit, 10].
Same preprocessing as JerseyTesting_WithState.py.
Run inside the training folder:
    python split_acc_d10.py <checkpoint.pth> <dataset dir with images/ and labels/*.json>
"""
import sys, os, glob, json
sys.path.insert(0, os.getcwd())
import cv2, torch
import numpy as np
from collections import Counter
from subModules.backbone_model_drop import MultiTaskLearnerWithState

ck, root = sys.argv[1], sys.argv[2].rstrip("/")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultiTaskLearnerWithState().to(dev)
sd = torch.load(ck, map_location="cpu", weights_only=False)
if isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
print("load:", model.load_state_dict(sd, strict=True))
model.eval()

c = Counter()
d1_for_single = Counter()
d2_for_single = Counter()
with torch.no_grad():
    for lf in sorted(glob.glob(root + "/labels/*.json")):
        data = json.load(open(lf, encoding="utf8"))
        jer = data["data"]["jersey"]
        if not jer:
            continue
        img = cv2.imread(lf.replace("labels", "images").replace(".json", ".jpg"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for j in jer:
            digits = [int(v) for v in j["jersey_number"]]
            if not (1 <= len(digits) <= 2):
                continue
            x, y, w, h = j["body"]["rect"]
            crop = img[int(y):int(y + h), int(x):int(x + w)]
            crop = cv2.resize(crop, (96, 96))
            t = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            _, l1, l2, ls = model(t)
            p1, p2, ps = l1.argmax(1).item(), l2.argmax(1).item(), ls.argmax(1).item()
            if len(digits) == 1:
                c["n1"] += 1
                c["ok1_old"] += int(p2 == digits[0])             # old rule: digit_2 holds the digit
                c["ok1"] += int(p1 == digits[0] and p2 == 10)    # client rule: [digit, 10]
                d1_for_single[p1] += 1
                d2_for_single[p2] += 1
            else:
                c["n2"] += 1
                c["ok2"] += int(p1 == digits[0] and p2 == digits[1])
            c["state_ok"] += int(ps == 1)
n1, n2 = c["n1"], c["n2"]
N = n1 + n2
print(f"\n1-digit samples: {n1}   2-digit samples: {n2}   total (state1): {N}")
print(f"1-digit accuracy, client rule [digit, 10]: {c['ok1']/max(n1,1)*100:.2f}%")
print(f"2-digit accuracy (both digits):            {c['ok2']/max(n2,1)*100:.2f}%")
print(f"CLIENT '2 digit' number = (ok1+ok2)/N              = {(c['ok1']+c['ok2'])/max(N,1)*100:.2f}%")
print(f"(old rule, digit_2 only on 1-digit jerseys: {c['ok1_old']/max(n1,1)*100:.2f}%)")
print("predicted digit_2 on 1-digit samples (top 5):", d2_for_single.most_common(5), " <- should be mostly 10")
print("predicted digit_1 on 1-digit samples (top 5):", d1_for_single.most_common(5))
