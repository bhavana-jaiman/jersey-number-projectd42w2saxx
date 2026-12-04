#!/usr/bin/env python3
"""
Replace images in data/validation with the matching images from
Datasets/70_30_dataset_v3/validation_body_cropped_whole_9603.

- Match is done by filename stem (name without extension), searched recursively.
- Images in validation that have no match in the source are left untouched.
- Source images are COPIED (source folder stays intact).
- Use --dry-run first to see what would change.
- Use --backup to keep the originals of replaced files in a backup folder.

Usage:
    python replace_validation_images.py --dry-run
    python replace_validation_images.py
    python replace_validation_images.py --backup
"""
import argparse
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

HOME = Path.home()
DEFAULT_SRC = HOME / "workspace_bhavana/Datasets/70_30_dataset_v3/validation_body_cropped_whole_9603"
DEFAULT_DST = HOME / "workspace_bhavana/data/validation"
DEFAULT_BACKUP = HOME / "workspace_bhavana/data/validation_replaced_backup"


def index_images(root: Path):
    """Return {stem: [paths]} for all images under root (recursive)."""
    idx = defaultdict(list)
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            idx[p.stem].append(p)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help="folder with new images")
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST, help="validation folder to update")
    ap.add_argument("--backup", action="store_true", help="save replaced originals to a backup folder")
    ap.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP)
    ap.add_argument("--dry-run", action="store_true", help="only print what would happen")
    args = ap.parse_args()

    src, dst = args.src.expanduser(), args.dst.expanduser()
    for d in (src, dst):
        if not d.is_dir():
            raise SystemExit(f"Folder not found: {d}")

    src_idx = index_images(src)
    dst_idx = index_images(dst)

    replaced, skipped_ambiguous = 0, 0
    only_in_src = [s for s in src_idx if s not in dst_idx]
    untouched = [s for s in dst_idx if s not in src_idx]

    for stem, src_files in src_idx.items():
        if stem not in dst_idx:
            continue
        if len(src_files) > 1 or len(dst_idx[stem]) > 1:
            print(f"[SKIP ambiguous] '{stem}': {len(src_files)} in src, {len(dst_idx[stem])} in dst")
            skipped_ambiguous += 1
            continue

        s = src_files[0]
        d = dst_idx[stem][0]
        new_target = d.with_name(stem + s.suffix)  # keep dst folder, use src extension

        if args.dry_run:
            print(f"[DRY] {s.name} -> {d.relative_to(dst)}")
            replaced += 1
            continue

        if args.backup:
            b = args.backup_dir / d.relative_to(dst)
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(d, b)

        if new_target != d:  # extension differs (e.g. .png -> .jpg): remove old file
            d.unlink()
        shutil.copy2(s, new_target)
        replaced += 1

    print("\n===== Summary =====")
    print(f"Source images           : {sum(len(v) for v in src_idx.values())}")
    print(f"Validation images       : {sum(len(v) for v in dst_idx.values())}")
    print(f"{'Would replace' if args.dry_run else 'Replaced'}           : {replaced}")
    print(f"Skipped (ambiguous)     : {skipped_ambiguous}")
    print(f"Left untouched in dst   : {len(untouched)}")
    print(f"In src but not in dst   : {len(only_in_src)} (not copied)")


if __name__ == "__main__":
    main()
