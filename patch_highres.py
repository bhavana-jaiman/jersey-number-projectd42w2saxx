"""Adds a high_res flag (teacher, 12x12) to subModules/backbone_ying.py.
Default high_res=False keeps the shipped 6x6 student unchanged. Makes a .bak first."""
import re, shutil, sys
P = "subModules/backbone_ying.py"
s = open(P).read()
if "high_res" in s:
    sys.exit("already patched")
shutil.copy(P, P + ".bak_before_highres")

# 1) featureExtractor_Ying (not _Small)
a = s.index("class featureExtractor_Ying(nn.Module):")
b = s.index("class featureExtractor_Ying_Small")
fe = s[a:b]
def sub1(pat, rep, txt):
    new, n = re.subn(pat, rep, txt)
    assert n == 1, (pat, n)
    return new
fe = sub1(r"def __init__\(self, out_channels=256\) -> None:",
          "def __init__(self, out_channels=256, high_res=False) -> None:  # HCL Change: high_res = 12x12 teacher (training only)", fe)
fe = sub1(r"self\.block4_1 = block\(64, 96, 2, 4, 0, 1\)",
          "self.block4_1 = block(64, 96, 1 if high_res else 2, 4, 0, 1)  # HCL Change", fe)
fe = sub1(r"self\.block5 = block\(96, 96, 1, 2, 0, 0\)",
          "self.block5 = block(96, 96, 1, 2, 0, 0, dilation=2 if high_res else 1)  # HCL Change", fe)
fe = sub1(r"self\.block5_1 = block\(96, 96, 1, 2, 0, 0\)",
          "self.block5_1 = block(96, 96, 1, 2, 0, 0, dilation=2 if high_res else 1)  # HCL Change", fe)
s = s[:a] + fe + s[b:]

# 2) MultiTaskLearnerWithState
c = s.index("class MultiTaskLearnerWithState(nn.Module):")
ms = s[c:]
ms = sub1(r"def __init__\(self, out_channels=256\):",
          "def __init__(self, out_channels=256, high_res=False):  # HCL Change", ms)
ms = sub1(r"featureExtractor_Ying\(out_channels\)",
          "featureExtractor_Ying(out_channels, high_res=high_res)  # HCL Change", ms)
s = s[:c] + ms
open(P, "w").write(s)
print("patched OK, backup:", P + ".bak_before_highres")
