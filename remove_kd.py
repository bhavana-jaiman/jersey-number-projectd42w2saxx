"""Remove the HCL teacher/student (KD) changes. Run in the training folder:

    python remove_kd.py            # applies the removal
    python remove_kd.py --dry      # only shows what would be removed

Touches two files:
  jersey_training_state_whole_digit.py : KD block, KD call in the train loop
  subModules/backbone_model_drop.py    : TEACHER / TEACHER_DIL switch
Nothing else (body crop, low-res, DistillationLoss classes in utils/) is touched.
Aborts without writing if any expected marker is not found exactly as expected.
"""
import sys, py_compile

DRY = "--dry" in sys.argv
TRAIN = "jersey_training_state_whole_digit.py"
BACK = "subModules/backbone_model_drop.py"


def die(msg):
    print("ABORT:", msg)
    sys.exit(1)


def read(p):
    with open(p) as f:
        return f.read().split("\n")


def write(p, lines):
    with open(p, "w") as f:
        f.write("\n".join(lines))


# ---------------- training file ----------------
L = read(TRAIN)

# 1) the KD block: from "# ===== HCL KD:" to "# ===== end HCL KD ====="
s = [i for i, l in enumerate(L) if l.strip().startswith("# ===== HCL KD:")]
e = [i for i, l in enumerate(L) if l.strip().startswith("# ===== end HCL KD")]
if len(s) != 1 or len(e) != 1 or e[0] < s[0]:
    die("KD block markers not found exactly once (start=%s end=%s)" % (s, e))
s, e = s[0], e[0]
print("[train] KD block: lines %d-%d (%d lines)" % (s + 1, e + 1, e - s + 1))
# also drop one blank line right after the block, if any
end_cut = e + 1
if end_cut < len(L) and L[end_cut].strip() == "":
    end_cut += 1
L = L[:s] + L[end_cut:]

# 2) the call in the training loop: "if _KD_ENABLED:" + next line (loss = loss + _kd_extra_loss(...))
k = [i for i, l in enumerate(L) if l.strip().startswith("if _KD_ENABLED:")]
if len(k) != 1:
    die("'if _KD_ENABLED:' not found exactly once: %s" % k)
k = k[0]
if "_kd_extra_loss" not in L[k + 1]:
    die("line after 'if _KD_ENABLED:' is not the _kd_extra_loss call:\n" + L[k + 1])
print("[train] loop call: lines %d-%d" % (k + 1, k + 2))
L = L[:k] + L[k + 2:]

# 3) "_kd_feat" in the forward call becomes "_"
f = [i for i, l in enumerate(L) if "_kd_feat" in l]
if len(f) != 1 or "model(images)" not in L[f[0]]:
    die("'_kd_feat' not found exactly once in the model(images) line: %s" % f)
print("[train] forward line before:", L[f[0]].strip())
L[f[0]] = L[f[0]].replace("_kd_feat", "_").replace("  # HCL change", "")
print("[train] forward line after :", L[f[0]].strip())

left = [i + 1 for i, l in enumerate(L) if "_kd" in l.lower() or "KD_" in l]
if left:
    die("KD text still present on lines %s, not writing" % left)
train_new = L

# ---------------- backbone ----------------
B = read(BACK)
s = [i for i, l in enumerate(B) if "HCL teacher switch" in l]
e = [i for i, l in enumerate(B) if "block5_1 = block(" in l and "dilation" in l]
if len(s) != 1 or len(e) != 1 or e[0] < s[0] or e[0] - s[0] > 8:
    die("backbone TEACHER switch not found as expected (start=%s end=%s)" % (s, e))
print("[backbone] TEACHER switch: lines %d-%d" % (s[0] + 1, e[0] + 1))
B = B[:s[0]] + B[e[0] + 1:]
left = [i + 1 for i, l in enumerate(B) if "TEACHER" in l]
if left:
    die("TEACHER text still present on backbone lines %s, not writing" % left)

if DRY:
    print("dry run: nothing written")
    sys.exit(0)

write(TRAIN, train_new)
write(BACK, B)
py_compile.compile(TRAIN, doraise=True)
py_compile.compile(BACK, doraise=True)
print("done: both files written and compile OK")
