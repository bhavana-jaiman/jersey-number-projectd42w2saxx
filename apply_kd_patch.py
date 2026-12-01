#!/usr/bin/env python3
"""Adds teacher->student knowledge distillation to jersey_training_state_whole_digit.py.
Inert unless env KD_TEACHER=<teacher checkpoint> is set.
Usage: python apply_kd_patch.py [path/to/jersey_training_state_whole_digit.py]
       python apply_kd_patch.py --revert [path]
"""
import re, sys, shutil, os

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else "jersey_training_state_whole_digit.py"
bak = path + ".bak_kd"

if "--revert" in sys.argv:
    shutil.copy(bak, path); print("reverted from", bak); sys.exit(0)

src = open(path).read()
if "HCL KD" in src:
    print("already patched"); sys.exit(0)

HELPER = '''# ===== HCL KD: teacher->student distillation (inert unless KD_TEACHER is set) =====
import os as _kd_os, copy as _kd_copy
import torch.nn.functional as _kd_F
_KD_PATH = _kd_os.environ.get("KD_TEACHER", "")
_KD_ENABLED = bool(_KD_PATH)
_KD_T = float(_kd_os.environ.get("KD_T", "2.0"))
_KD_W_LOGIT = float(_kd_os.environ.get("KD_W_LOGIT", "1.0"))
_KD_W_FEAT = float(_kd_os.environ.get("KD_W_FEAT", "1.0"))
_KD_W_STATE = float(_kd_os.environ.get("KD_W_STATE", "0.3"))
_KD_TEACHER = None

def _kd_load_teacher(student, device):
    base = getattr(student, "module", student)
    t = _kd_copy.deepcopy(base)
    blk = t.feature_extractor.block4_1
    # same call as the TEACHER=1 switch in backbone_model_drop.py (stride 1 -> 12x12 map)
    t.feature_extractor.block4_1 = type(blk)(64, 96, 1, 4, 0, 1)
    ck = torch.load(_KD_PATH, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in ck and isinstance(ck[k], dict):
                ck = ck[k]; break
    ck = {(k[7:] if k.startswith("module.") else k): v for k, v in ck.items()}
    res = t.load_state_dict(ck, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError("KD teacher checkpoint mismatch: missing=%s unexpected=%s" % (res.missing_keys[:5], res.unexpected_keys[:5]))
    t.to(device).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    print("[KD] teacher loaded from", _KD_PATH, "| T=%.1f w_logit=%.2f w_feat=%.2f w_state=%.2f" % (_KD_T, _KD_W_LOGIT, _KD_W_FEAT, _KD_W_STATE), flush=True)
    return t

def _kd_kl(s_logits, t_logits, T):
    return _kd_F.kl_div(_kd_F.log_softmax(s_logits.float() / T, dim=1),
                        _kd_F.softmax(t_logits.float() / T, dim=1),
                        reduction="batchmean") * (T * T)

def _kd_extra_loss(student, images, s_feat, s_d1, s_d2, s_st, labels, device):
    global _KD_TEACHER
    if _KD_TEACHER is None:
        _KD_TEACHER = _kd_load_teacher(student, device)
    with torch.no_grad():
        with torch.autocast("cuda", enabled=True):
            t_feat, t_d1, t_d2, t_st = _KD_TEACHER(images)
    extra = s_feat.new_zeros(()).float()
    v1 = labels[:, 0] != -100
    v2 = labels[:, 1] != -100
    if v1.any():
        extra = extra + _KD_W_LOGIT * _kd_kl(s_d1[v1], t_d1[v1], _KD_T)
    if v2.any():
        extra = extra + _KD_W_LOGIT * _kd_kl(s_d2[v2], t_d2[v2], _KD_T)
    extra = extra + _KD_W_STATE * _KD_W_LOGIT * _kd_kl(s_st, t_st, _KD_T)
    if _KD_W_FEAT > 0:
        sf = s_feat.float().flatten(1); tf = t_feat.float().flatten(1)
        extra = extra + _KD_W_FEAT * (1.0 - _kd_F.cosine_similarity(sf, tf, dim=1)).mean()
    return extra
# ===== end HCL KD =====

'''

# 1) helpers before train_one_epoch
m = re.search(r'^def train_one_epoch\(', src, re.M)
assert m, "def train_one_epoch not found"
src = src[:m.start()] + HELPER + src[m.start():]

# 2) keep student feature instead of discarding it (train loop only; eval already uses 'feat')
pat = re.compile(r'^([ \t]*)_,\s*logits_digit1,\s*logits_digit2,\s*logits_state\s*=\s*model\(images\)', re.M)
assert len(pat.findall(src)) == 1, "student forward line: expected exactly 1 match, got %d" % len(pat.findall(src))
src = pat.sub(r'\1_kd_feat, logits_digit1, logits_digit2, logits_state = model(images)', src)

# 3) add KD loss just before backward
pat2 = re.compile(r'^([ \t]*)scaler\.scale\(loss\)\.backward\(\)', re.M)
assert len(pat2.findall(src)) == 1, "backward line: expected exactly 1 match, got %d" % len(pat2.findall(src))
def add(m):
    i = m.group(1)
    return (i + "if _KD_ENABLED:  # HCL KD\n" +
            i + "    loss = loss + _kd_extra_loss(model, images, _kd_feat, logits_digit1, logits_digit2, logits_state, digit_number_labels, device)\n\n" +
            m.group(0))
src = pat2.sub(add, src)

shutil.copy(path, bak)
open(path, "w").write(src)
print("patched", path, "| backup", bak)
