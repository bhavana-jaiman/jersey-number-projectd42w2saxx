#!/usr/bin/env python3
"""Make the default number_labels folder relative (../data/number_labels).

Run inside the code folder (release2_code):   python patch_paths.py

Only the DEFAULT changes. DIGIT_BOX_DIR (env) and --digit_dir still override it,
so a training run that sets DIGIT_BOX_DIR behaves exactly as before.
It stops with an error, without editing, if the text is not found exactly once.
Running it twice is harmless (second run reports 'already patched').
"""
import ast
import re
import sys

NEW = "../data/number_labels"

EDITS = [
    ("utils/small_digit_sampler.py",
     r'DEFAULT_DIGIT_DIR = os\.path\.expanduser\(.*?\)',
     'DEFAULT_DIGIT_DIR = "%s"' % NEW),
    ("utils/jersey_new_whole_digit.py",
     r'os\.path\.expanduser\(\s*"~/workspace/jersey_number_recognition_20260626/'
     r'datasets/training_dataset_Ying_V3/number_labels"\s*\)',
     '"%s"' % NEW),
]


def main():
    done = []
    for path, pat, rep in EDITS:
        try:
            s = open(path).read()
        except OSError as e:
            sys.exit("cannot open %s: %s (run this inside release2_code)" % (path, e))
        if rep in s and not re.search(pat, s, flags=re.S):
            print("already patched:", path)
            continue
        s2, n = re.subn(pat, rep, s, flags=re.S)
        if n != 1:
            sys.exit("STOP: %s matched %d times (expected 1). Nothing was written for it." % (path, n))
        ast.parse(s2)  # refuse to write a file that does not parse
        done.append((path, s2))
    for path, s2 in done:
        open(path, "w").write(s2)
        print("patched", path)
    for path, _, _ in EDITS:
        ast.parse(open(path).read())
    print("syntax OK")


if __name__ == "__main__":
    main()
