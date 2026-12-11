"""Run inside exp_kd:  python patch_kd.py
Adds (training only, all OFF by default, switched on by env vars):
  HIGH_RES=1        build the 12x12 teacher model
  TEACHER=<ckpt>    knowledge distillation from a frozen 12x12 teacher (KD_ALPHA, KD_T)
  EMA_DECAY=0.9995  keep EMA weights; validation + best checkpoint use the EMA weights
  BLANK_W=0.5       class weight of the digit_2 'no second digit' class (default 0.2 = unchanged)
Every added line is marked '# HCL Change'. Backups: *.bak_before_kd"""
import re, shutil, sys, py_compile

TRAIN = "jerseyNumberRecognitior_Training.py"
LOSS = "utils/lossWithState.py"

def once(s, pat, rep, flags=re.M):
    new, n = re.subn(pat, rep, s, flags=flags)
    if n != 1:
        sys.exit(f"ANCHOR PROBLEM ({n} matches) for: {pat}")
    return new

HELPERS = '''# HCL Change: optional knowledge distillation / EMA (training only; every switch is OFF by default)
import copy as _copy
import torch.nn.functional as _F
KD_ALPHA = float(os.environ.get("KD_ALPHA", "0.5"))   # HCL Change
KD_T = float(os.environ.get("KD_T", "4.0"))           # HCL Change
KD_TEACHER = None                                     # HCL Change: frozen 12x12 teacher, training only
EMA_MODEL = None                                      # HCL Change


class ModelEMA:  # HCL Change
    def __init__(self, model, decay):
        self.module = _copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                v.copy_(msd[k])


def _kl(s, t, T, mask=None):  # HCL Change
    if mask is not None:
        if not bool(mask.any()):
            return s.float().sum() * 0.0
        s, t = s[mask], t[mask]
    return _F.kl_div(_F.log_softmax(s.float() / T, dim=1), _F.softmax(t.float() / T, dim=1),
                     reduction="batchmean") * (T * T)


def kd_loss(student, teacher, digit_number_labels, T):  # HCL Change
    # digit terms only where the digit label is valid (empty / 3+ images have -100)
    s1, s2, ss = student
    t1, t2, ts = teacher
    return (_kl(s1, t1, T, digit_number_labels[:, 0] != -100)
            + _kl(s2, t2, T, digit_number_labels[:, 1] != -100)
            + _kl(ss, ts, T))


'''

s = open(TRAIN).read()
if "KD_TEACHER" in s:
    sys.exit("already patched")
shutil.copy(TRAIN, TRAIN + ".bak_before_kd")
l = open(LOSS).read()
shutil.copy(LOSS, LOSS + ".bak_before_kd")

# 1) helpers before is_milestone_epoch
s = once(s, r"^def is_milestone_epoch\(epoch\):", lambda m: HELPERS + m.group(0)) if False else \
    once(s, r"^def is_milestone_epoch\(epoch\):", HELPERS.replace("\\", "\\\\") + "def is_milestone_epoch(epoch):")

# 2) KD term before backward
s = once(s, r"^(\s*)scaler\.scale\(loss\)\.backward\(\)\s*$",
  lambda m: (f"{m.group(1)}if KD_TEACHER is not None:  # HCL Change: KD from frozen teacher\n"
             f"{m.group(1)}    with torch.no_grad(), autocast(\"cuda\", enabled=True):  # HCL Change\n"
             f"{m.group(1)}        _, t_d1, t_d2, t_st = KD_TEACHER(images)  # HCL Change\n"
             f"{m.group(1)}    kd = kd_loss((logits_digit1, logits_digit2, logits_state), (t_d1, t_d2, t_st),\n"
             f"{m.group(1)}                 digit_number_labels, KD_T)  # HCL Change\n"
             f"{m.group(1)}    loss = (1 - KD_ALPHA) * loss + KD_ALPHA * kd  # HCL Change\n"
             f"{m.group(0)}"))

# 3) EMA update after scaler.update()
s = once(s, r"^(\s*)scaler\.update\(\)\s*$",
  lambda m: (f"{m.group(0)}\n{m.group(1)}if EMA_MODEL is not None:  # HCL Change\n"
             f"{m.group(1)}    EMA_MODEL.update(model)  # HCL Change"))

# 4) model: optional 12x12 teacher architecture
if s.count("MultiTaskLearnerWithState().to(device)") != 1:
    sys.exit("ANCHOR PROBLEM model construction")
s = s.replace("MultiTaskLearnerWithState().to(device)",
              "MultiTaskLearnerWithState(high_res=os.environ.get(\"HIGH_RES\", \"0\") == \"1\").to(device)")

# 5) teacher + EMA objects, after the criterion1 weight print
s = once(s, r"^(\s*)print\(loss_fn\.criterion1\.weight\)\s*$",
  lambda m: (f"{m.group(0)}\n"
    f"{m.group(1)}if os.environ.get(\"TEACHER\"):  # HCL Change: frozen 12x12 teacher (training only)\n"
    f"{m.group(1)}    _t = MultiTaskLearnerWithState(high_res=True).to(device)\n"
    f"{m.group(1)}    _sd = torch.load(os.environ[\"TEACHER\"], map_location=device)\n"
    f"{m.group(1)}    _sd = _sd.get(\"state_dict\", _sd) if isinstance(_sd, dict) else _sd\n"
    f"{m.group(1)}    _t.load_state_dict(_sd, strict=True)\n"
    f"{m.group(1)}    _t.eval()\n"
    f"{m.group(1)}    for _p in _t.parameters():\n"
    f"{m.group(1)}        _p.requires_grad_(False)\n"
    f"{m.group(1)}    globals()[\"KD_TEACHER\"] = _t  # HCL Change\n"
    f"{m.group(1)}    print(f\"[KD] teacher loaded: {{os.environ['TEACHER']}} alpha={{KD_ALPHA}} T={{KD_T}}\")\n"
    f"{m.group(1)}if float(os.environ.get(\"EMA_DECAY\", \"0\")) > 0:  # HCL Change\n"
    f"{m.group(1)}    globals()[\"EMA_MODEL\"] = ModelEMA(model, float(os.environ[\"EMA_DECAY\"]))  # HCL Change\n"
    f"{m.group(1)}    print(f\"[EMA] decay={{os.environ['EMA_DECAY']}} (validation/best checkpoint use EMA weights)\")"))

# 6) validate + save best with EMA weights when enabled
if s.count("eval_one_epoch(model, val_loader, loss_fn, device, epoch)") != 1:
    sys.exit("ANCHOR PROBLEM eval call")
s = s.replace("eval_one_epoch(model, val_loader, loss_fn, device, epoch)",
              "eval_one_epoch(EMA_MODEL.module if EMA_MODEL is not None else model, val_loader, loss_fn, device, epoch)  # HCL Change")
if s.count("torch.save(model.state_dict(), best_ckpt_path)") != 1:
    sys.exit("ANCHOR PROBLEM best save")
s = s.replace("torch.save(model.state_dict(), best_ckpt_path)",
              "torch.save((EMA_MODEL.module if EMA_MODEL is not None else model).state_dict(), best_ckpt_path)  # HCL Change")

# 7) loss file: blank weight from env (default unchanged)
l = once(l, r"^(\s*)weights_d2\[10\] = 0\.2\s*$",
  lambda m: f"{m.group(1)}weights_d2[10] = float(__import__(\"os\").environ.get(\"BLANK_W\", \"0.2\"))  # HCL Change: env BLANK_W, default 0.2 unchanged")

open(TRAIN, "w").write(s)
open(LOSS, "w").write(l)
try:
    py_compile.compile(TRAIN, doraise=True); py_compile.compile(LOSS, doraise=True)
except Exception as e:
    shutil.copy(TRAIN + ".bak_before_kd", TRAIN); shutil.copy(LOSS + ".bak_before_kd", LOSS)
    sys.exit(f"compile failed, restored backups: {e}")
print("patched OK (backups *.bak_before_kd). Defaults unchanged: no env vars = same training as before.")
