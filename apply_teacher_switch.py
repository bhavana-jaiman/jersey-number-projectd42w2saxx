"""Add an env switch TEACHER=1 to MultiTaskLearnerWithState so its backbone keeps a 12x12 map.

Run from the workspace folder:
    python apply_teacher_switch.py            # apply (backup: <file>.bak_teacher)
    python apply_teacher_switch.py --revert

Effect: with TEACHER=1 the layer block4_1 uses stride 1 instead of 2, so the final
feature map is 12x12 instead of 6x6. Weight shapes do not change, so best.pth loads
unchanged. Without TEACHER=1 nothing changes. Both the training and the test script
build the model from this class, so TEACHER=1 works for both.
"""
import os
import re
import shutil
import sys

TARGET = os.environ.get("PATCH_TARGET", os.path.join("subModules", "backbone_model_drop.py"))
BAK = TARGET + ".bak_teacher"
MARK = "HCL teacher switch"

ADD = (
    "{ind}# HCL teacher switch: TEACHER=1 -> 12x12 final map (block4_1 stride 1)\n"
    "{ind}if os.environ.get(\"TEACHER\", \"0\") == \"1\":\n"
    "{ind}    self.feature_extractor.block4_1 = block(64, 96, 1, 4, 0, 1)\n"
)


def main():
    if "--revert" in sys.argv:
        if not os.path.exists(BAK):
            sys.exit("no backup: " + BAK)
        shutil.copy(BAK, TARGET)
        print("reverted", TARGET)
        return
    src = open(TARGET).read()
    if MARK in src:
        sys.exit("already patched")
    head = "class MultiTaskLearnerWithState"
    pos = src.find(head)
    if pos < 0:
        sys.exit("class MultiTaskLearnerWithState not found")
    pat = re.compile(r"^([ \t]*)self\.feature_extractor\s*=\s*featureExtractor_Ying\(out_channels\)[ \t]*\n", re.M)
    m = pat.search(src, pos)
    if not m:
        sys.exit("feature_extractor line not found inside MultiTaskLearnerWithState")
    if not re.search(r"^import os\b", src, re.M):
        sys.exit("'import os' not found at top of file")
    shutil.copy(TARGET, BAK)
    new = src[:m.end()] + ADD.format(ind=m.group(1)) + src[m.end():]
    open(TARGET, "w").write(new)
    print("patched", TARGET, "(backup", BAK + ")")


if __name__ == "__main__":
    main()
