"""Read-only inspection of the digit-box labels (number_labels / upper_labels)
and the Training_HCL folder. Prints what is needed to write the
"3-digit from 2-digit" augmentation.

Usage:  python inspect_labels.py
"""
import os
from PIL import Image

B = os.path.expanduser("~/workspace/jersey_number_recognition_20260626/datasets")
V3 = B + "/training_dataset_Ying_V3"
HCL = B + "/Dataset_Modified/Bhavana_Dataset/Training_HCL"


def stems(d):
    return {os.path.splitext(f)[0] for f in os.listdir(d)}


def rd(p):
    if not os.path.exists(p):
        return "<missing>"
    with open(p) as fh:
        return fh.read().strip()


v3_img = stems(V3 + "/images")
v3_num = stems(V3 + "/number_labels")
v3_up = stems(V3 + "/upper_labels")
h_img = stems(HCL + "/images")
h_lab = stems(HCL + "/labels")

print("V3  images / number_labels / upper_labels :", len(v3_img), len(v3_num), len(v3_up))
print("HCL images / labels                       :", len(h_img), len(h_lab))
print("HCL images also in V3 images              :", len(h_img & v3_img))
print("HCL images that have V3 digit boxes       :", len(h_img & v3_num))

# first example for each digit-box row count (1, 2, 3)
seen = {}
for s in sorted(v3_num)[:6000]:
    n = len(rd(f"{V3}/number_labels/{s}.txt").splitlines())
    if n in (1, 2, 3) and n not in seen:
        seen[n] = s
    if len(seen) == 3:
        break

for n, s in sorted(seen.items()):
    print(f"\n===== example with {n} digit-box row(s): {s}")
    print("number_labels:\n" + rd(f"{V3}/number_labels/{s}.txt"))
    print("upper_labels:\n" + rd(f"{V3}/upper_labels/{s}.txt"))
    print("HCL labels:\n" + rd(f"{HCL}/labels/{s}.txt"))
    for tag, d in (("V3", V3 + "/images"), ("HCL", HCL + "/images")):
        for ext in (".jpg", ".png", ".jpeg"):
            p = f"{d}/{s}{ext}"
            if os.path.exists(p):
                print(f"image in {tag}: size={Image.open(p).size}")
