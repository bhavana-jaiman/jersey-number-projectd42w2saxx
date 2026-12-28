cd ~/workspace20261224
cp utils/digit_occlusion.py utils/digit_occlusion.py.bak_v2
python - << 'EOF'
p = "utils/digit_occlusion.py"
s = open(p).read()
edits = [
    ('thin = ch == "1" or (cb[2] - cb[0]) < 0.4 * (cb[3] - cb[1])',
     'thin = ch in ("1", "7") or (cb[2] - cb[0]) < 0.4 * (cb[3] - cb[1])'),
    ('boxes.append((cb, thin))',
     'boxes.append((cb, "7" if ch == "7" else thin))  # HCL Change v3: 7 keeps its top bar'),
    ('py = y1 if random.random() < 0.5 else y2 - ph',
     'py = y1 if (thin != "7" and random.random() < 0.5) else y2 - ph'),
    ('[digit-occ] ON (v2)', '[digit-occ] ON (v3)'),
]
for old, new in edits:
    if s.count(old) != 1:
        raise SystemExit(f"not found exactly once, nothing changed: {old}")
    s = s.replace(old, new)
open(p, "w").write(s)
print("patched to v3")
EOF
python -c "import ast; ast.parse(open('utils/digit_occlusion.py').read()); print('OK')"
