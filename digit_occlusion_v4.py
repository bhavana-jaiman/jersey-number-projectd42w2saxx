cd ~/workspace20261224
cp utils/digit_occlusion.py utils/digit_occlusion.py.bak_v3
python - << 'EOF'
p = "utils/digit_occlusion.py"
s = open(p).read()
edits = [
    ('img[:, y1:y2, cx:cx + t] = c.view(-1, 1, 1)',
     'ext = y2 - y1  # HCL Change v4: pole runs past the digit, so it is not mistaken for a "1"\n'
     '        img[:, max(0, y1 - ext):min(img.shape[1], y2 + ext), cx:cx + t] = c.view(-1, 1, 1)'),
    ('[digit-occ] ON (v3)', '[digit-occ] ON (v4)'),
]
for old, new in edits:
    if s.count(old) != 1:
        raise SystemExit(f"not found exactly once, nothing changed: {old}")
    s = s.replace(old, new)
open(p, "w").write(s)
print("patched to v4")
EOF
python -c "import ast; ast.parse(open('utils/digit_occlusion.py').read()); print('OK')"
sed -n '/def _bar/,/def _patch/p' utils/digit_occlusion.py | head -12
