#!/usr/bin/env python
"""Check the code folder for release problems, then assemble the Release 2 package.

    python release_pack.py check --root .
    python release_pack.py pack  --root . --out release2_package \
            --checkpoint ckpt_final.pth ckpt_fallback_scratch.pth \
            --onnx release2/jersey_release2.onnx \
            --plots results/Test --docs README.md changes.md

`check` only reads. It reports:
   - python files that do not compile
   - absolute paths (/home/..., ~/workspace...) and user names left in code
   - debug leftovers (pdb, breakpoint, SAVE_STICKER_*, 'hcl debug')
   - backup / scratch files (*.bak*, *.orig, *~, *.swp, nohup.out)
   - conda files (the client does not want any on the server / in the package)
   - files larger than 50 MB inside the code tree
`pack` runs the same check, then copies code / checkpoints / onnx / plots / docs into
<out>/{code,checkpoints,onnx,plots,docs}, writes requirements.txt from pip (no conda,
no 'file://' lines) and MANIFEST.md (size + sha256 of every file). --zip makes <out>.zip.
It never edits your source files.
"""
import argparse
import fnmatch
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

SKIP_DIRS = {".git", "__pycache__", "checkpoints", "results", "logs", "wandb", ".ipynb_checkpoints",
             "node_modules", "release2_package", "text_check", "text_only"}
JUNK_PATTERNS = ["*.bak*", "*.orig", "*~", "*.swp", "nohup.out", "*.pyc"]
CONDA_NAMES = {"environment.yml", "environment.yaml", "conda-meta", ".condarc"}
PATH_RE = re.compile(r"(/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|~/workspace\w*|eng_[A-Za-z0-9_]+|C:\\\\Users)")
DEBUG_RE = re.compile(r"(import pdb|pdb\.set_trace|breakpoint\(\)|SAVE_STICKER|hcl debug|#\s*TODO|#\s*FIXME|XXX)", re.I)


def walk_py(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            yield os.path.join(d, f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def check(root):
    issues = {"compile": [], "paths": [], "debug": [], "junk": [], "conda": [], "big": []}
    for p in walk_py(root):
        name = os.path.basename(p)
        rel = os.path.relpath(p, root)
        if any(fnmatch.fnmatch(name, pat) for pat in JUNK_PATTERNS):
            issues["junk"].append(rel)
            continue
        if name in CONDA_NAMES:
            issues["conda"].append(rel)
        try:
            if os.path.getsize(p) > 50 * 1024 * 1024:
                issues["big"].append(rel)
        except OSError:
            pass
        if not name.endswith(".py"):
            continue
        try:
            with open(p, "rb") as fh:
                compile(fh.read(), p, "exec")
        except (SyntaxError, ValueError) as e:
            issues["compile"].append("%s: %s" % (rel, e))
        try:
            lines = open(p, encoding="utf-8", errors="ignore").read().splitlines()
        except OSError:
            continue
        for n, line in enumerate(lines, 1):
            if PATH_RE.search(line):
                issues["paths"].append("%s:%d: %s" % (rel, n, line.strip()[:100]))
            if DEBUG_RE.search(line):
                issues["debug"].append("%s:%d: %s" % (rel, n, line.strip()[:100]))
    if os.path.isdir(os.path.join(root, "conda-meta")) and "conda-meta" not in issues["conda"]:
        issues["conda"].append("conda-meta/")
    return issues


def report(issues, limit=25):
    titles = {
        "compile": "FILES THAT DO NOT COMPILE (must fix)",
        "paths": "ABSOLUTE PATHS / USER NAMES (replace with arguments or relative paths)",
        "debug": "DEBUG / TODO LEFTOVERS (review; env-gated debug saves are fine if documented)",
        "junk": "BACKUP / SCRATCH FILES (do not ship)",
        "conda": "CONDA FILES (client does not want these)",
        "big": "FILES > 50 MB IN THE CODE TREE",
    }
    bad = 0
    for k in ("compile", "paths", "debug", "junk", "conda", "big"):
        items = issues[k]
        print("\n[%s] %d  %s" % ("OK" if not items else ("!!" if k in ("compile", "conda") else "??"), len(items), titles[k]))
        for it in items[:limit]:
            print("    " + it)
        if len(items) > limit:
            print("    ... %d more" % (len(items) - limit))
        if k in ("compile", "conda") and items:
            bad += len(items)
    return bad


def copy_tree(src_root, dst, files):
    for rel in files:
        s = os.path.join(src_root, rel)
        d = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(s, d)


def code_files(root, extra_ext=(".py", ".txt", ".md", ".json", ".yaml", ".sh", ".cfg", ".ttf")):
    out = []
    for p in walk_py(root):
        name = os.path.basename(p)
        if any(fnmatch.fnmatch(name, pat) for pat in JUNK_PATTERNS) or name in CONDA_NAMES:
            continue
        if p.endswith(".py") or (name in ("requirements.txt", "README.md")):
            out.append(os.path.relpath(p, root))
    return sorted(out)


def pip_requirements():
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120)
        lines = [l for l in r.stdout.splitlines() if l and "@ file://" not in l and not l.startswith("-e ")]
        return "\n".join(sorted(lines, key=str.lower)) + "\n"
    except Exception as e:
        return "# pip freeze failed: %s\n" % e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "pack"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="release2_package")
    ap.add_argument("--checkpoint", nargs="*", default=[])
    ap.add_argument("--onnx", nargs="*", default=[])
    ap.add_argument("--plots", nargs="*", default=[])
    ap.add_argument("--docs", nargs="*", default=[])
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--force", action="store_true", help="pack even if compile/conda problems exist")
    a = ap.parse_args()

    issues = check(a.root)
    bad = report(issues)
    if a.mode == "check":
        print("\nRESULT: %s" % ("fix the [!!] items before packing" if bad else "no blocking problems"))
        sys.exit(1 if bad else 0)
    if bad and not a.force:
        print("\nSTOP: blocking problems above (use --force to pack anyway). Nothing was written.")
        sys.exit(1)

    missing = [p for p in a.checkpoint + a.onnx + a.docs if not os.path.isfile(p)]
    missing += [p for p in a.plots if not os.path.exists(p)]
    if missing:
        print("\nSTOP: these inputs do not exist:\n  " + "\n  ".join(missing))
        sys.exit(1)
    if os.path.exists(a.out):
        print("\nSTOP: %s already exists; remove it or choose another --out" % a.out)
        sys.exit(1)

    code = code_files(a.root)
    os.makedirs(a.out)
    copy_tree(a.root, os.path.join(a.out, "code"), code)
    for sub, items in (("checkpoints", a.checkpoint), ("onnx", a.onnx), ("docs", a.docs)):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
        for p in items:
            shutil.copy2(p, os.path.join(a.out, sub, os.path.basename(p)))
            if sub == "onnx" and os.path.isfile(p + ".report.json"):
                shutil.copy2(p + ".report.json", os.path.join(a.out, sub, os.path.basename(p) + ".report.json"))
    for p in a.plots:
        dst = os.path.join(a.out, "plots")
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(dst, os.path.basename(os.path.normpath(p))))
        else:
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(p, dst)
    with open(os.path.join(a.out, "requirements.txt"), "w") as f:
        f.write(pip_requirements())

    rows = []
    for d, _, files in os.walk(a.out):
        for f in sorted(files):
            p = os.path.join(d, f)
            rows.append((os.path.relpath(p, a.out), os.path.getsize(p), sha256(p)))
    rows.sort()
    with open(os.path.join(a.out, "MANIFEST.md"), "w") as f:
        f.write("# Release 2 package manifest\n\nGenerated: %s\n\n| File | Size (bytes) | SHA-256 |\n|---|---:|---|\n" % time.strftime("%Y-%m-%d %H:%M"))
        for rel, size, h in rows:
            f.write("| %s | %d | %s |\n" % (rel, size, h))
    print("\npackage written to %s  (%d files, %d code files)" % (a.out, len(rows) + 1, len(code)))
    if a.zip:
        z = shutil.make_archive(a.out, "zip", a.out)
        print("zip: %s (%.1f MB)" % (z, os.path.getsize(z) / 1e6))
    print("Next: open %s/MANIFEST.md and confirm every checkpoint hash is the one you tested." % a.out)


if __name__ == "__main__":
    main()
