"""Print every weight in a checkpoint with its shape, and parameter totals per prefix.
Usage:  python ckpt_shapes.py <checkpoint.pth>
Read-only.
"""
import sys
from collections import OrderedDict

import torch

path = sys.argv[1]
ck = torch.load(path, map_location="cpu", weights_only=False)

sd = ck
if isinstance(ck, dict):
    for k in ("model", "state_dict", "model_state_dict", "net", "pretrained_dict"):
        if k in ck and isinstance(ck[k], dict):
            sd = ck[k]
            print("using key:", k)
            break
print("top-level keys:", list(ck.keys())[:10] if isinstance(ck, dict) else type(ck))

total = 0
groups = OrderedDict()
print("\n%-60s %-22s %s" % ("name", "shape", "params"))
for name, t in sd.items():
    if not hasattr(t, "shape"):
        continue
    n = t.numel()
    if "num_batches_tracked" in name or "running_" in name:
        continue
    total += n
    pre = ".".join(name.split(".")[:2])
    groups[pre] = groups.get(pre, 0) + n
    print("%-60s %-22s %d" % (name[:60], str(tuple(t.shape)), n))

print("\nTOTAL params (weights only): %d  (%.3fM)" % (total, total / 1e6))
print("\nParams per block prefix:")
for k, v in groups.items():
    print("  %-40s %9d  %5.1f%%" % (k, v, 100.0 * v / max(total, 1)))
