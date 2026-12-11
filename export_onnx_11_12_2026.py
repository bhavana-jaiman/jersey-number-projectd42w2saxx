#!/usr/bin/env python
"""Export the jersey-number checkpoint to ONNX, verify it, and report size/FLOPs.

Run on the server inside your code folder (the one that contains the training script):

    python export_onnx.py \
        --checkpoint checkpoints/.../jerseyNumberRecognitior_best.pth \
        --out release2/jersey_release2.onnx

What it does
  1. Finds `class MultiTaskLearnerWithState` by scanning --code_dir (no need to know the file).
  2. Builds the model (no-arg constructor first; use --ctor_kwargs '{"a":1}' if it needs arguments).
  3. Loads the checkpoint (plain state_dict, or a dict with model_state_dict / state_dict / model;
     'module.' prefixes are stripped) and prints missing / unexpected keys.
  4. Runs one forward pass and names the outputs by size: 10 -> digit_1, 11 -> digit_2, 3 -> state
     (override with --output_names a,b,c in the model's return order).
  5. Exports 1x3x96x96 (dynamic batch unless --fixed_batch), runs onnx.checker,
     and compares onnxruntime against PyTorch on random inputs.
  6. Reports parameters and MACs (thop if installed, otherwise a built-in counter)
     and checks them against --limit_macs (default 27.1e6 = 1.1 x 24.65M).
  7. Writes <out>.report.json (opset, sha256, output names/shapes, max diff, params, MACs).

Optional
  --softmax        append softmax to every output (client output format is probabilities 0..1).
                   Default is raw logits, exactly what the model returns. Check with --ref_onnx.
  --ref_onnx FILE  your Release 1 ONNX: prints its input/output names and shapes and tells you
                   whether its outputs are probabilities, so Release 2 can match it.
"""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import os
import sys

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)


def find_class_file(code_dir, class_name):
    hits = []
    for root, dirs, files in os.walk(code_dir):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "checkpoints", "results", "logs")]
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(root, f)
            try:
                tree = ast.parse(open(p, encoding="utf-8", errors="ignore").read())
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name == class_name:
                    hits.append(p)
    return hits


def load_class(path, class_name, code_dir):
    sys.path.insert(0, os.path.abspath(code_dir))
    spec = importlib.util.spec_from_file_location("_jersey_model_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, class_name)


def extract_state_dict(obj):
    import torch
    if isinstance(obj, torch.nn.Module):
        return obj.state_dict()
    if isinstance(obj, dict):
        for k in ("model_state_dict", "state_dict", "model", "net", "model_state"):
            if k in obj and isinstance(obj[k], (dict,)):
                return obj[k]
            if k in obj and isinstance(obj[k], torch.nn.Module):
                return obj[k].state_dict()
        if all(hasattr(v, "shape") for v in list(obj.values())[:5]):
            return obj
    raise SystemExit("STOP: cannot find a state_dict in the checkpoint; keys = %s"
                     % (list(obj.keys())[:15] if isinstance(obj, dict) else type(obj)))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs_builtin(model, x):
    """MACs of Conv2d + Linear (what thop reports for these layers; BN/ReLU ignored)."""
    import torch
    total = [0]
    hooks = []

    def conv_hook(m, i, o):
        k = m.kernel_size[0] * m.kernel_size[1]
        total[0] += o.numel() // o.shape[0] * (m.in_channels // m.groups) * k

    def lin_hook(m, i, o):
        total[0] += o.numel() // o.shape[0] * m.in_features

    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return total[0]


def count_macs_thop(model, x):
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(x,), verbose=False)
        return int(macs)
    except Exception:
        return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def name_outputs(shapes, override):
    if override:
        names = [n.strip() for n in override.split(",")]
        if len(names) != len(shapes):
            raise SystemExit("STOP: --output_names has %d names but the model returns %d outputs"
                             % (len(names), len(shapes)))
        return names
    by_size = {10: "digit_1", 11: "digit_2", 3: "state", 2: "state"}
    names, used = [], set()
    for i, s in enumerate(shapes):
        n = by_size.get(s[-1], "output_%d" % i)
        if n in used:
            n = "%s_%d" % (n, i)
        used.add(n)
        names.append(n)
    return names


class Wrapped:  # created lazily so torch is imported only when needed
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="release2/jersey_release2.onnx")
    ap.add_argument("--code_dir", default=".")
    ap.add_argument("--class_name", default="MultiTaskLearnerWithState")
    ap.add_argument("--ctor_kwargs", default="{}")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--fixed_batch", action="store_true")
    ap.add_argument("--softmax", action="store_true")
    ap.add_argument("--output_names", default="")
    ap.add_argument("--limit_macs", type=float, default=27.1e6)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--ref_onnx", default="")
    a = ap.parse_args()

    import torch
    import onnx
    import onnxruntime as ort

    # 1. class
    hits = find_class_file(a.code_dir, a.class_name)
    if not hits:
        raise SystemExit("STOP: class %s not found under %s (use --class_name / --code_dir)" % (a.class_name, a.code_dir))
    if len(hits) > 1:
        print("note: class found in several files, using the first:\n  " + "\n  ".join(hits))
    cls = load_class(hits[0], a.class_name, a.code_dir)
    print("model class:", a.class_name, "from", hits[0])

    # 2. build + load
    kwargs = json.loads(a.ctor_kwargs)
    try:
        model = cls(**kwargs)
    except TypeError as e:
        raise SystemExit("STOP: constructor needs arguments (%s)\n  signature: %s%s\n  pass them with --ctor_kwargs '{...}'"
                         % (e, a.class_name, inspect.signature(cls.__init__)))
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = extract_state_dict(ck)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    print("missing keys   :", list(res.missing_keys)[:10], "(%d)" % len(res.missing_keys))
    print("unexpected keys:", list(res.unexpected_keys)[:10], "(%d)" % len(res.unexpected_keys))
    if res.missing_keys:
        raise SystemExit("STOP: checkpoint does not match the model (missing keys above)")
    model.eval()

    x = torch.randn(1, 3, a.size, a.size)
    with torch.no_grad():
        out = model(x)
    if isinstance(out, dict):
        keys = list(out.keys())
        out = tuple(out[k] for k in keys)
    elif torch.is_tensor(out):
        out = (out,)
    shapes = [tuple(o.shape) for o in out]
    names = name_outputs(shapes, a.output_names)
    print("outputs        :", ", ".join("%s%s" % (n, s) for n, s in zip(names, shapes)))

    class Export(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, inp):
            o = self.m(inp)
            if isinstance(o, dict):
                o = tuple(o.values())
            elif torch.is_tensor(o):
                o = (o,)
            if a.softmax:
                o = tuple(torch.softmax(t, dim=-1) for t in o)
            return tuple(o)

    wrapper = Export(model).eval()

    # 3. params / MACs
    params = count_params(model)
    macs_b = count_macs_builtin(model, x)
    macs_t = count_macs_thop(model, x)
    macs = macs_t if macs_t else macs_b
    ok_macs = macs <= a.limit_macs
    print("params         : %.3f M" % (params / 1e6))
    print("MACs (built-in): %.3f M" % (macs_b / 1e6) + ("   thop: %.3f M" % (macs_t / 1e6) if macs_t else "   (thop not installed)"))
    print("limit          : %.2f M -> %s" % (a.limit_macs / 1e6, "PASS" if ok_macs else "FAIL (over limit)"))

    # 4. export
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    dyn = None if a.fixed_batch else {"input": {0: "batch"}, **{n: {0: "batch"} for n in names}}
    kw = dict(input_names=["input"], output_names=names, opset_version=a.opset, dynamic_axes=dyn)
    try:
        torch.onnx.export(wrapper, x, a.out, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(wrapper, x, a.out, **kw)
    m = onnx.load(a.out)
    onnx.checker.check_model(m)
    print("onnx.checker   : OK  (opset %d, %.1f KB)" % (a.opset, os.path.getsize(a.out) / 1024))

    # 5. compare with PyTorch
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    max_diff = 0.0
    rng = np.random.RandomState(0)
    for n in ((1,) if a.fixed_batch else (1, 4)):
        xb = rng.randn(n, 3, a.size, a.size).astype(np.float32)
        with torch.no_grad():
            ref = wrapper(torch.from_numpy(xb))
        got = sess.run(None, {"input": xb})
        for r, g in zip(ref, got):
            max_diff = max(max_diff, float(np.abs(r.numpy() - g).max()))
    ok_diff = max_diff <= a.tol
    print("torch vs ort   : max abs diff %.2e -> %s" % (max_diff, "PASS" if ok_diff else "FAIL"))

    # 6. compare to Release 1 ONNX (optional)
    ref_info = None
    if a.ref_onnx:
        rs = ort.InferenceSession(a.ref_onnx, providers=["CPUExecutionProvider"])
        ins = [(i.name, i.shape) for i in rs.get_inputs()]
        outs = [(o.name, o.shape) for o in rs.get_outputs()]
        shp = rs.get_inputs()[0].shape
        nb = shp[0] if isinstance(shp[0], int) else 2
        hh = shp[2] if len(shp) > 2 and isinstance(shp[2], int) else a.size
        ww = shp[3] if len(shp) > 3 and isinstance(shp[3], int) else a.size
        xb = rng.randn(nb, 3, hh, ww).astype(np.float32)
        vals = rs.run(None, {rs.get_inputs()[0].name: xb})
        prob = all((v.min() >= 0) and (v.max() <= 1.0001) for v in vals)
        print("Release 1 ONNX : inputs %s" % ins)
        print("                 outputs %s" % outs)
        print("                 outputs look like probabilities (0..1): %s -> %s"
              % (prob, "use --softmax" if prob and not a.softmax else "keep as is" if not prob and not a.softmax else "ok"))
        ref_info = {"inputs": [(n, str(s)) for n, s in ins], "outputs": [(n, str(s)) for n, s in outs],
                    "probabilities": bool(prob)}

    rep = {
        "onnx": os.path.abspath(a.out), "sha256": sha256(a.out), "opset": a.opset,
        "size_kb": round(os.path.getsize(a.out) / 1024, 1),
        "input": {"name": "input", "shape": ["batch" if not a.fixed_batch else 1, 3, a.size, a.size]},
        "outputs": [{"name": n, "shape": ["batch"] + list(s[1:])} for n, s in zip(names, shapes)],
        "softmax_in_graph": bool(a.softmax),
        "params_m": round(params / 1e6, 4), "macs_m": round(macs / 1e6, 4),
        "macs_limit_m": a.limit_macs / 1e6, "macs_ok": bool(ok_macs),
        "max_abs_diff_torch_vs_ort": max_diff, "diff_ok": bool(ok_diff),
        "checkpoint": os.path.abspath(a.checkpoint), "checkpoint_sha256": sha256(a.checkpoint),
        "reference_release1_onnx": ref_info,
    }
    with open(a.out + ".report.json", "w") as f:
        json.dump(rep, f, indent=2)
    print("report         : %s.report.json" % a.out)
    print("RESULT         :", "ALL PASS" if (ok_macs and ok_diff) else "CHECK FAILURES ABOVE")
    if not (ok_macs and ok_diff):
        sys.exit(1)


if __name__ == "__main__":
    main()
