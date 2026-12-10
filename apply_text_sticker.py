#!/usr/bin/env python3
"""PATCH A - change the sticker augmentation: numbers -> random English letters.

OLD sticker : empty jersey (state 0) + random 3-digit number pasted on the chest
              -> label becomes state 2.   (switched off in our runs: --sticker_prob 0)
NEW sticker : empty jersey (state 0) + random English letters pasted ANYWHERE on the
              body (random size, rotation, position)  -> label STAYS state 0, [-100, -100].
              It teaches the model that text on clothing is not a jersey number.

Only the image changes, never the label. Training only. Model / FLOPs / test script untouched.
Still switched by --sticker_prob (0 = off). It also needs --fonts <.ttf> (as before).

Edits
  utils/jersey_new_whole_digit.py
    1. new method _paste_random_text (the 4 values at its top are the settings)
    2. __getitem__: call _paste_random_text instead of _paste_random_number
    3. __getitem__: remove "state = 2 / length / label" lines -> sample stays state 0
    4. debug image name (SAVE_STICKER_DIR) text_<index>.png, comment updated
  jersey_training_state_whole_digit.py
    5. the per-epoch count print (it assumed state 0 -> state 2)
    6. help text of --sticker_prob

Usage (run in the training folder):
    python apply_text_sticker.py --dry     # show what would change, write nothing
    python apply_text_sticker.py           # apply (backups: <file>.bak_text)
Undo: copy the .bak_text files back.
"""
import py_compile
import re
import shutil
import sys

DRY = "--dry" in sys.argv
U = "utils/jersey_new_whole_digit.py"
T = "jersey_training_state_whole_digit.py"

NEW_METHOD = '''# ---- HCL text sticker settings (training only) -------------------------------
TEXT_LENGTHS = (2, 3, 4, 5, 6)        # number of letters in one pasted word
TEXT_HEIGHT_RANGE = (0.05, 0.28)      # letter height as a fraction of the body-crop height
TEXT_ROTATE_DEG = 25                  # random rotation, +/- degrees
TEXT_LETTERS = "ABCDEFGHJKMNPQRSTUVWXYZ"  # O, I, L left out: they look like 0 and 1

def _paste_random_text(self, crop):
    """HCL text sticker.
    crop: tensor (C, H, W) of the upper-body box.
    Pastes random English letters at a random place on the body (size, rotation and
    position all random). The caller keeps state 0 and labels [-100, -100]:
    only the image changes.
    Returns (new tensor, number of letters), or (None, 0) if the crop is too small."""
    import string

    _, ch, cw = crop.shape
    if ch < 32 or cw < 32:
        return None, 0

    n = random.choice(self.TEXT_LENGTHS)
    pool = self.TEXT_LETTERS
    if random.random() < 0.3:                      # sometimes mixed with lower case
        pool = pool + string.ascii_lowercase.replace("o", "").replace("l", "").replace("i", "")
    text = "".join(random.choice(pool) for _ in range(n))

    base = Transforms.functional.to_pil_image(crop).convert("RGBA")
    target_h = max(8, int(random.uniform(*self.TEXT_HEIGHT_RANGE) * ch))
    try:
        label = self._render_number(text, target_h)    # same renderer as the old sticker
    except Exception:
        return None, 0

    if self.TEXT_ROTATE_DEG > 0:
        label = label.rotate(
            random.uniform(-self.TEXT_ROTATE_DEG, self.TEXT_ROTATE_DEG),
            expand=True, resample=Image.Resampling.BICUBIC,
        )
    if label.width > 0.8 * cw:                         # keep the text inside the crop
        s = 0.8 * cw / label.width
        label = label.resize(
            (max(1, int(label.width * s)), max(1, int(label.height * s))),
            Image.Resampling.LANCZOS,
        )
    nw, nh = label.size
    px = random.randint(0, max(0, cw - nw))            # anywhere on the body
    py = random.randint(0, max(0, ch - nh))
    base.alpha_composite(label, dest=(px, py))
    return Transforms.ToTensor()(base.convert("RGB")), n

'''


def indent_block(text, ind):
    out = []
    for line in text.split("\n"):
        out.append((ind + line) if line.strip() else line)
    return "\n".join(out)


def sub_once(src, pattern, repl, what, flags=re.M, soft=False):
    found = re.findall(pattern, src, flags)
    if len(found) != 1:
        msg = f"[{what}] expected exactly 1 match, found {len(found)}"
        if soft:
            print("  (skipped) " + msg)
            return src
        sys.exit("ABORT " + msg + ". Nothing was written.")
    print(f"  ok   {what}")
    return re.sub(pattern, repl, src, count=1, flags=flags)


def main():
    try:
        u = open(U).read()
        t = open(T).read()
    except FileNotFoundError as e:
        sys.exit(f"ABORT {e}. Run this in the training folder.")
    if "_paste_random_text" in u:
        sys.exit("Already applied (_paste_random_text exists). Nothing to do.")

    print(U)
    # 1. insert the new method before _paste_random_number
    m = re.search(r"^([ \t]*)def _paste_random_number\(self, crop\):", u, re.M)
    if not m or len(re.findall(r"^[ \t]*def _paste_random_number\(self, crop\):", u, re.M)) != 1:
        sys.exit("ABORT [method anchor] _paste_random_number not found exactly once.")
    ind = m.group(1)
    u = u[: m.start()] + indent_block(NEW_METHOD, ind) + u[m.start():]
    print("  ok   new method _paste_random_text inserted")

    # 2. call it
    u = sub_once(u, r"self\._paste_random_number\(image\)", "self._paste_random_text(image)",
                 "call _paste_random_text", flags=0)
    # 3. keep state 0 / labels unchanged
    u = sub_once(
        u,
        r"^([ \t]*)state = 2\n[ \t]*jerseyNumber_len = sticker_len\n"
        r"[ \t]*digit_number = \[self\.IGNORE_INDEX, self\.IGNORE_INDEX\]\n",
        r"\1# HCL text: letters on an empty jersey -> sample stays state 0, labels stay [-100, -100]\n",
        "sample stays state 0",
    )
    # 4. debug name + comment
    u = sub_once(u, r'f"state2_\{index\}_\{sticker_len\}d\.png"', 'f"text_{index}.png"',
                 "debug file name", flags=0)
    u = sub_once(
        u,
        r"# sticker: empty jersey \(state 0\) -> random number pasted, becomes state 2",
        "# sticker (HCL text): empty jersey (state 0) -> random letters pasted, stays state 0",
        "comment", flags=0, soft=True,
    )

    print(T)
    # 5. per-epoch count print
    t = sub_once(
        t,
        r'print\("Approx\. per epoch with sticker \[state0, state1, state2\]:",\s*'
        r"\[counts\[0\] - n_sticker, counts\[1\], counts\[2\] \+ n_sticker\]\)",
        'print("Approx. empty jerseys per epoch with random text pasted:", n_sticker, "of", counts[0])',
        "epoch count print",
    )
    # 6. help text
    t = sub_once(
        t,
        r"3-digit number \(state 2\); 0 turns the sticker off",
        "text on the shirt (stays state 0, labels unchanged); 0 turns it off",
        "--sticker_prob help text", flags=0, soft=True,
    )

    if DRY:
        print("\n--dry: no file written")
        return
    for f, new in ((U, u), (T, t)):
        shutil.copy(f, f + ".bak_text")
        open(f, "w").write(new)
    try:
        py_compile.compile(U, doraise=True)
        py_compile.compile(T, doraise=True)
    except py_compile.PyCompileError as e:
        for f in (U, T):
            shutil.copy(f + ".bak_text", f)
        sys.exit(f"Compile error, backups restored:\n{e}")
    print("\ndone: both files written and compile OK (backups *.bak_text)")


main()
