"""Add optional per-class digit weights to utils/lossWithState.py.

Run from the workspace folder:
    python apply_digit_weights.py            # apply (backup: lossWithState.py.bak_dw)
    python apply_digit_weights.py --revert   # restore backup

Weights are only used when the environment variable DIGIT_WEIGHTS=1 is set.
Without it the loss behaves exactly as before.
"""
import os
import re
import shutil
import sys

TARGET = os.environ.get("PATCH_TARGET", os.path.join("utils", "lossWithState.py"))
BAK = TARGET + ".bak_dw"
MARK = "HCL digit weights"

SNIPPET = '''{ind}# HCL digit weights (active only when env DIGIT_WEIGHTS=1)
{ind}if not getattr(self, "_dw_done", False):
{ind}    import os as _os
{ind}    self._dw_done = True
{ind}    if _os.environ.get("DIGIT_WEIGHTS", "0") == "1":
{ind}        _w1 = [1.34, 0.5, 0.57, 0.78, 1.16, 1.18, 1.08, 1.11, 1.05, 1.22]
{ind}        _w2 = [0.88, 1.25, 1.72, 0.98, 0.89, 0.9, 0.83, 0.84, 0.85, 0.85]
{ind}        _dev = digit1_logits.device
{ind}        _c1 = digit1_logits.shape[1]
{ind}        _t1 = torch.ones(_c1, device=_dev)
{ind}        for _i in range(min(10, _c1)):
{ind}            _t1[_i] = _w1[_i]
{ind}        _t2 = self.criterion2.weight.detach().clone().to(_dev)
{ind}        for _i in range(min(10, _t2.shape[0])):
{ind}            _t2[_i] = _t2[_i] * _w2[_i]
{ind}        self.criterion1.weight = _t1
{ind}        self.criterion2.weight = _t2
{ind}        print("digit class weights ON: head1", _t1.tolist(), "head2", _t2.tolist())
'''


def main():
    if "--revert" in sys.argv:
        if not os.path.exists(BAK):
            sys.exit("no backup found: " + BAK)
        shutil.copy(BAK, TARGET)
        print("reverted", TARGET)
        return
    src = open(TARGET).read()
    if MARK in src:
        sys.exit("already patched")
    pat = re.compile(r"^([ \t]*)digit1_loss\s*=\s*safe_ce_loss\(", re.M)
    m = pat.search(src)
    if not m:
        sys.exit("could not find 'digit1_loss = safe_ce_loss(' in " + TARGET)
    if len(pat.findall(src)) != 1:
        sys.exit("found more than one digit1_loss line, not patching")
    shutil.copy(TARGET, BAK)
    ind = m.group(1)
    new = src[:m.start()] + SNIPPET.format(ind=ind) + "\n" + src[m.start():]
    open(TARGET, "w").write(new)
    print("patched", TARGET, "(backup", BAK + ")")


if __name__ == "__main__":
    main()
