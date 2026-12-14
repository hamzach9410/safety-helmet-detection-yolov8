"""Validate YOLO dataset structure, label normalization, class distribution, and duplicates."""

import collections
import hashlib
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VALID_CLASSES = {0: "person", 1: "helmet", 2: "no_helmet"}


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def verify_dataset(dataset_dir: Path) -> int:
    seen_hashes = {}
    duplicates = []
    errors = []
    split_counts = {}
    class_counts = collections.Counter()

    for split in ("train", "val", "test"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS) if img_dir.exists() else []
        split_counts[split] = len(imgs)

        for img in imgs:
            h = md5_file(img)
            if h in seen_hashes:
                duplicates.append((str(img), seen_hashes[h]))
            else:
                seen_hashes[h] = str(img)

            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                errors.append(f"Missing label file: {lbl}")
                continue

            for line_no, raw in enumerate(lbl.read_text(encoding="utf-8").splitlines(), 1):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{lbl}:{line_no} expected 5 fields, got {len(parts)}")
                    continue
                try:
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    errors.append(f"{lbl}:{line_no} non-numeric token: {line}")
                    continue
                if cls_id not in VALID_CLASSES:
                    errors.append(f"{lbl}:{line_no} invalid class_id {cls_id}")
                if not all(0.0 <= v <= 1.0 for v in coords):
                    errors.append(f"{lbl}:{line_no} normalized coordinates out of [0,1]: {coords}")
                if coords[2] <= 0 or coords[3] <= 0:
                    errors.append(f"{lbl}:{line_no} zero/negative box size: {coords}")
                class_counts[VALID_CLASSES.get(cls_id, str(cls_id))] += 1

    print("Split counts:", split_counts, "| Total images:", sum(split_counts.values()))
    print("Class box counts:", dict(class_counts))
    print("Duplicate images:", len(duplicates))
    for dup, orig in duplicates[:10]:
        print("  DUP:", dup, "==", orig)
    print("Errors:", len(errors))
    for err in errors[:20]:
        print("  ERR:", err)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(verify_dataset(Path(__file__).resolve().parents[1] / "dataset"))
