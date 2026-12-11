#!/usr/bin/env python3
"""Give the client's files back their ORIGINAL names.

1) Dry run (changes nothing, prints the proposed rename table):
     python restore_names.py --orig <client original folder> --new <your code folder>
2) Apply: writes a renamed COPY to --out (your folder is never edited):
     python restore_names.py --orig ... --new ... --out release2_renamed --apply

How it works
  * a file whose relative path already exists in --orig keeps its path;
  * every other file is matched to the most similar unmatched original (content
    similarity, one-to-one). Pairs under --min (default 0.55) are NOT renamed and
    are listed as 'new file' so you decide;
  * with --apply, module names are updated inside the copy: import / from-import lines,
    'name.py' mentions (shell scripts, README, strings) and dotted uses (utils.name);
  * afterwards it compiles every .py and lists any remaining mention of an old name
    for you to check by eye.
"""
import argparse
import ast
import difflib
import os
import re
import shutil
import sys

SKIP_DIRS = {"__pycache__", ".git", "_archive", "checkpoints", "logs", "results"}
TEXT_EXT = (".py", ".sh", ".md", ".txt", ".yaml", ".yml", ".cfg", ".json")


def files(root):
    out = []
    for d, dn, fn in os.walk(root):
        dn[:] = [x for x in dn if x not in SKIP_DIRS]
        for f in fn:
            if f.endswith((".py", ".sh")) and ".bak" not in f:
                out.append(os.path.relpath(os.path.join(d, f), root))
    return sorted(out)


def lines(root, rel):
    try:
        return [l.strip() for l in open(os.path.join(root, rel), errors="ignore") if l.strip()]
    except OSError:
        return []


def sim(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def build_map(orig, new, min_ratio):
    o_files, n_files = files(orig), files(new)
    mapping, used = {}, set()
    for n in n_files:
        if n in o_files:
            mapping[n] = (n, 1.0 if lines(orig, n) == lines(new, n) else sim(lines(orig, n), lines(new, n)), "same path")
            used.add(n)
    rest_n = [n for n in n_files if n not in mapping]
    rest_o = [o for o in o_files if o not in used]
    cache = {n: lines(new, n) for n in rest_n}
    ocache = {o: lines(orig, o) for o in rest_o}
    pairs = []
    for n in rest_n:
        for o in rest_o:
            pairs.append((sim(cache[n], ocache[o]), n, o))
    pairs.sort(reverse=True)
    done_n, done_o = set(), set()
    for r, n, o in pairs:
        if n in done_n or o in done_o:
            continue
        if r < min_ratio:
            break
        mapping[n] = (o, r, "renamed")
        done_n.add(n)
        done_o.add(o)
    for n in rest_n:
        if n not in mapping:
            mapping[n] = (None, 0.0, "new file")
    missing = [o for o in rest_o if o not in done_o]
    return mapping, missing


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def rewrite(text, old, new):
    n = 0

    def sub(pat, rep, s, flags=0):
        nonlocal n
        s2, k = re.subn(pat, rep, s, flags=flags)
        n += k
        return s2

    text = sub(r"(\bfrom\s+(?:[\w]+\.)*)%s(\s+import\b)" % re.escape(old), r"\g<1>%s\2" % new, text)
    text = sub(r"(\bimport\s+(?:[\w]+\.)*)%s\b" % re.escape(old), r"\g<1>%s" % new, text)
    out = []
    for line in text.split("\n"):
        m = re.match(r"^(\s*from\s+[\w.]+\s+import\s+)(.*)$", line)
        if m and re.search(r"\b%s\b" % re.escape(old), m.group(2)):
            tail, k = re.subn(r"\b%s\b" % re.escape(old), new, m.group(2))
            n += k
            line = m.group(1) + tail
        out.append(line)
    text = "\n".join(out)
    text = sub(r"\b%s\.py\b" % re.escape(old), "%s.py" % new, text)
    text = sub(r"(?<=\.)%s\b" % re.escape(old), new, text)
    return text, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True, help="folder with the client's original files")
    ap.add_argument("--new", required=True, help="your code folder (e.g. release2_code)")
    ap.add_argument("--out", help="where to write the renamed copy (needed with --apply)")
    ap.add_argument("--min", type=float, default=0.55, help="minimum similarity to rename (0..1)")
    ap.add_argument("--force", action="append", default=[], metavar="NEW=ORIG",
                    help="pair a file by hand, e.g. --force jersey_training_state_whole_digit.py=train.py (repeatable)")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    mapping, missing = build_map(a.orig, a.new, a.min)
    for pair in a.force:
        n, _, o = pair.partition("=")
        if n not in mapping or not os.path.exists(os.path.join(a.orig, o)):
            sys.exit("--force %s: file not found on one side" % pair)
        mapping[n] = (o, sim(lines(a.new, n), lines(a.orig, o)), "renamed")
        if o in missing:
            missing.remove(o)
    print("%-45s  %-45s  %6s  %s" % ("YOUR FILE", "CLIENT NAME", "SIM", "ACTION"))
    for n in sorted(mapping):
        o, r, why = mapping[n]
        act = why
        if why == "renamed":
            act = "RENAME" + (" (low confidence, check)" if r < 0.75 else "")
        elif why == "same path":
            act = "keep" if r > 0.999 else "keep (content differs from original)"
        print("%-45s  %-45s  %6.2f  %s" % (n, o or "-", r, act))
    if missing:
        print("\nClient files with no match in your folder:")
        for o in missing:
            print("   ", o)
    if not a.apply:
        print("\nDry run only. Check the table, then add --out DIR --apply.")
        return
    if not a.out:
        sys.exit("--apply needs --out")
    if os.path.exists(a.out):
        sys.exit("%s already exists; choose a new folder" % a.out)

    shutil.copytree(a.new, a.out, ignore=shutil.ignore_patterns(*SKIP_DIRS, "*.pyc", "*.bak*"))
    stem_map = {}
    for n, (o, r, why) in mapping.items():
        if why == "renamed":
            src = os.path.join(a.out, n)
            dst = os.path.join(a.out, o)
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            shutil.move(src, dst)
            if stem(n) != stem(o):
                stem_map[stem(n)] = stem(o)
    total = 0
    for d, dn, fn in os.walk(a.out):
        for f in fn:
            if not f.endswith(TEXT_EXT):
                continue
            p = os.path.join(d, f)
            s = open(p, errors="ignore").read()
            s0 = s
            for old, new in stem_map.items():
                s, k = rewrite(s, old, new)
                total += k
            if s != s0:
                open(p, "w").write(s)
    print("\nrenamed copy written to %s ; %d reference(s) updated" % (a.out, total))
    bad = 0
    for d, dn, fn in os.walk(a.out):
        for f in fn:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                try:
                    ast.parse(open(p).read())
                except SyntaxError as e:
                    bad += 1
                    print("DOES NOT PARSE:", p, e)
    print("syntax:", "OK" if not bad else "%d file(s) broken" % bad)
    left = 0
    for old in stem_map:
        pat = re.compile(r"\b%s\b" % re.escape(old))
        for d, dn, fn in os.walk(a.out):
            for f in fn:
                if f.endswith(TEXT_EXT):
                    for i, l in enumerate(open(os.path.join(d, f), errors="ignore"), 1):
                        if pat.search(l):
                            left += 1
                            print("check by eye: %s:%d: %s" % (os.path.relpath(os.path.join(d, f), a.out), i, l.strip()[:110]))
    if not left:
        print("no leftover mentions of old names")


if __name__ == "__main__":
    main()
