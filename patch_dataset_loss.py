python - << 'EOF'
# --- dataset: imports + hook after the body-crop save ---
p = "utils/jersey_dataset.py"
lines = open(p).read().split("\n")
if any("digit_occlusion" in l for l in lines):
    print("dataset: already patched, skipped")
else:
    hooks = [i for i, l in enumerate(lines) if l.strip().startswith("_bc.maybe_save(image, index)")]
    if len(hooks) != 1:
        raise SystemExit(f"dataset: expected 1 maybe_save line, found {len(hooks)} - nothing changed")
    out = []
    for l in lines:
        out.append(l)
        st, ind = l.strip(), l[:len(l) - len(l.lstrip())]
        if st.startswith("from utils import body_crop as _bc"):
            out.append(ind + "from utils import digit_occlusion as _occ  # HCL Change")
        elif st.startswith("import body_crop as _bc"):
            out.append(ind + "import digit_occlusion as _occ  # HCL Change")
        elif st.startswith("_bc.maybe_save(image, index)"):
            out += [ind + "# HCL Change: digit-box occlusion / stroke aug (off unless DIGIT_OCC=1 or STROKE_AUG=1)",
                    ind + "if _occ.ENABLED and state == 1:",
                    ind + "    image = _occ.apply_tensor(image, label_path, self.digit_box_dir, w_factor, h_factor,",
                    ind + "                              (x1, y1, x2, y2), number_text, x_min, y_min)"]
    open(p, "w").write("\n".join(out))
    print("dataset: patched")

# --- loss: focal/label smoothing switch + STATE_W + DigitFocalCE class ---
p = "utils/lossWithState.py"
lines = open(p).read().split("\n")
if any("DigitFocalCE" in l for l in lines):
    print("loss: already patched, skipped")
else:
    idx = [i for i, l in enumerate(lines) if "self.criterion2" in l and "nn.CrossEntropyLoss" in l]
    if len(idx) != 1:
        raise SystemExit(f"loss: expected 1 criterion2 line, found {len(idx)} - nothing changed")
    i = idx[0]
    ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    lines[i + 1:i + 1] = [
        ind + "# HCL Change: optional focal loss / label smoothing on digit heads (default off = original CE)",
        ind + '_fg = float(__import__("os").environ.get("FOCAL_GAMMA", "0"))',
        ind + '_ls = float(__import__("os").environ.get("LABEL_SMOOTH", "0"))',
        ind + "if _fg > 0 or _ls > 0:",
        ind + "    self.criterion1 = DigitFocalCE(gamma=_fg, label_smoothing=_ls)",
        ind + "    self.criterion2 = DigitFocalCE(gamma=_fg, weight=weights_d2, label_smoothing=_ls)",
        ind + '    print(f"[digit-loss] focal gamma={_fg}, label_smoothing={_ls}")',
    ]
    old = "torch.tensor([1.0, 1.0, 1.5])"
    new = 'torch.tensor([float(x) for x in __import__("os").environ.get("STATE_W", "1.0,1.0,1.5").split(",")])'
    hit = False
    for j, l in enumerate(lines):
        if "state_weights =" in l and old in l and not l.lstrip().startswith("#"):
            lines[j] = l.replace(old, new)
            hit = True
    print("loss: STATE_W", "added" if hit else "not changed (already env-based?)")
    lines += [
        "",
        "",
        "# HCL Change: focal loss + label smoothing for digit heads.",
        "# Handles ignore_index (-100 for state0 / state2 samples) and class weights (BLANK_W).",
        "class DigitFocalCE(nn.Module):",
        "    def __init__(self, gamma=0.0, weight=None, label_smoothing=0.0, ignore_index=-100):",
        "        super().__init__()",
        "        self.gamma = gamma",
        "        self.weight = weight",
        "        self.label_smoothing = label_smoothing",
        "        self.ignore_index = ignore_index",
        "",
        "    def forward(self, logits, target):",
        "        valid = target != self.ignore_index",
        "        if not valid.any():",
        "            return logits.sum() * 0.0",
        "        logits, target = logits[valid], target[valid]",
        '        ce = F.cross_entropy(logits, target, reduction="none", label_smoothing=self.label_smoothing)',
        "        if self.gamma > 0:",
        "            pt = F.softmax(logits, dim=1).gather(1, target.unsqueeze(1)).squeeze(1)",
        "            ce = (1 - pt).pow(self.gamma) * ce",
        "        if self.weight is not None:",
        "            w = self.weight.to(logits.device)[target]",
        "            return (ce * w).sum() / w.sum()",
        "        return ce.mean()",
        "",
    ]
    open(p, "w").write("\n".join(lines))
    print("loss: patched")
EOF
python -c "import ast; [ast.parse(open(f).read()) for f in ['utils/jersey_dataset.py','utils/lossWithState.py']]; print('OK')"
grep -n "digit_occlusion\|_occ\." utils/jersey_dataset.py
grep -n "FOCAL_GAMMA\|STATE_W\|class DigitFocalCE" utils/lossWithState.py
