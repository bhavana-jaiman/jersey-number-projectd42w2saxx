#!/usr/bin/env python
"""Write a change log between the client's original scripts and ours, one entry per change,
with an empty 'Reason' line to fill in. Nikon does not like unexplained script changes.

    python diff_report.py --orig ../client_original_code --new . --out changes.md
    python diff_report.py --orig a.py --new b.py --out changes.md

Works on two files or two folders (compares .py files with the same relative path, and lists
files that exist on only one side). Skips checkpoints/results/logs/__pycache__/backups.
Also writes <out>.diff (the full unified diff) next to it.
"""
import argparse
import difflib
import fnmatch
import os

SKIP_DIRS = {".git", "__pycache__", "checkpoints", "results", "logs", "release2_package"}
SKIP_FILES = ["*.bak*", "*.orig", "*~", "*.pyc", "nohup.out"]


def py_files(root):
    out = {}
    if os.path.isfile(root):
        return {os.path.basename(root): root}
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if f.endswith(".py") and not any(fnmatch.fnmatch(f, p) for p in SKIP_FILES):
                p = os.path.join(d, f)
                out[os.path.relpath(p, root)] = p
    return out


def read(p):
    with open(p, encoding="utf-8", errors="ignore") as f:
        return f.read().splitlines()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", default="changes.md")
    ap.add_argument("--context", type=int, default=2)
    a = ap.parse_args()

    o, n = py_files(a.orig), py_files(a.new)
    if os.path.isfile(a.orig) and os.path.isfile(a.new):
        o = {"file": a.orig}
        n = {"file": a.new}
    both = sorted(set(o) & set(n))
    only_new = sorted(set(n) - set(o))
    only_old = sorted(set(o) - set(n))

    md = ["# Change log: client original vs HCL Release 2\n"]
    full = []
    summary = []
    body = []
    total = 0
    for rel in both:
        a_l, b_l = read(o[rel]), read(n[rel])
        if a_l == b_l:
            continue
        full.extend(difflib.unified_diff(a_l, b_l, "orig/" + rel, "new/" + rel, lineterm=""))
        sm = difflib.SequenceMatcher(None, a_l, b_l, autojunk=False)
        k = 0
        add = rem = 0
        entries = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            k += 1
            total += 1
            add += j2 - j1
            rem += i2 - i1
            old = a_l[i1:i2]
            new = b_l[j1:j2]
            kind = {"replace": "changed", "delete": "removed", "insert": "added"}[tag]
            e = ["#### %s change %d: %s (orig lines %d-%d -> new lines %d-%d)\n" % (rel, k, kind, i1 + 1, max(i2, i1 + 1), j1 + 1, max(j2, j1 + 1))]
            if old:
                e.append("```diff\n" + "\n".join("- " + l for l in old[:12]) + ("\n- ..." if len(old) > 12 else "") + "\n```")
            if new:
                e.append("```diff\n" + "\n".join("+ " + l for l in new[:12]) + ("\n+ ..." if len(new) > 12 else "") + "\n```")
            e.append("**Reason:** _TODO_\n\n**Effect on inference / model size / pipeline:** _TODO (usually: none, training only)_\n")
            entries.append("\n".join(e))
        summary.append("| %s | %d | +%d / -%d |" % (rel, k, add, rem))
        body.append("### %s\n\n%s" % (rel, "\n\n".join(entries)))

    md.append("## Summary\n\n| File | Changes | Lines |\n|---|---:|---|\n" + ("\n".join(summary) if summary else "| (no differences) | 0 | |"))
    md.append("\nNew files (not in the original): %s" % (", ".join(only_new) if only_new else "none"))
    md.append("Files only in the original: %s" % (", ".join(only_old) if only_old else "none"))
    md.append("\n## Changes\n\nFill in every **Reason**. Anything that only affects training should say so; anything touching "
              "model structure, preprocessing or the output format must be flagged to Nikon.\n")
    md.extend(body)
    with open(a.out, "w") as f:
        f.write("\n".join(md) + "\n")
    with open(a.out + ".diff", "w") as f:
        f.write("\n".join(full) + "\n")
    print("wrote %s (%d changes in %d files) and %s.diff; new files: %d, removed: %d"
          % (a.out, total, len(summary), a.out, len(only_new), len(only_old)))


if __name__ == "__main__":
    main()
