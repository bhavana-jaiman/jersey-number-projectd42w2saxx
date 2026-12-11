"""Run from exp_kd:  python kd_check.py [ckpt ...]
Checks: 12x12 map shape, MACs of student/teacher, and whether each checkpoint loads (strict) into both."""
import glob, os, sys, torch
from subModules.backbone_ying import MultiTaskLearnerWithState as M
H = os.path.expanduser("~")
cands = sys.argv[1:] or (
    glob.glob(H + "/workspace_final/workspace_08_12_2026/checkpoints/08_12_2026/train_08122026_v1/*best.pth")
    + glob.glob(H + "/workspace_23_11_2026_teacher24/checkpoints/23_11_2026/exp2/*/*best.pth")
    + glob.glob(H + "/workspace_23_11_2026_teacher24/checkpoints/23_11_2026/exp2_v2/*/*best.pth"))
x = torch.zeros(1, 3, 96, 96)
for hr in (False, True):
    m = M(high_res=hr).eval()
    with torch.no_grad():
        fm = m.feature_extractor(x)
    try:
        from thop import profile
        macs = profile(m, inputs=(x,), verbose=False)[0] / 1e6
    except Exception as e:
        macs = float("nan")
    print(f"high_res={hr}: feature map {tuple(fm.shape)}  MACs(thop) {macs:.2f}M  params {sum(p.numel() for p in m.parameters())/1e6:.3f}M")
for c in cands:
    sd = torch.load(c, map_location="cpu")
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    for hr in (False, True):
        r = M(high_res=hr).load_state_dict(sd, strict=False)
        print(f"{'12x12' if hr else '6x6 '} <- {c[-70:]}  missing {len(r.missing_keys)} unexpected {len(r.unexpected_keys)}")
