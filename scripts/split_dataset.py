"""Split annotated YOLO images and labels into train (70%), val (20%), and test (10%)."""

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def split_dataset(source_images: Path, source_labels: Path, project_dataset: Path, seed: int = 42) -> None:
    images = sorted(p for p in source_images.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    paired = [(img, source_labels / f"{img.stem}.txt") for img in images if (source_labels / f"{img.stem}.txt").exists()]
    if not paired:
        raise SystemExit(f"No matching image/label pairs found in {source_images} and {source_labels}")

    random.seed(seed)
    random.shuffle(paired)

    n = len(paired)
    n_train = int(n * 0.70)
    n_val = int(n * 0.20)
    splits = {
        "train": paired[:n_train],
        "val": paired[n_train : n_train + n_val],
        "test": paired[n_train + n_val :],
    }

    for split_name, items in splits.items():
        img_out = project_dataset / "images" / split_name
        lbl_out = project_dataset / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img_p, lbl_p in items:
            shutil.copy2(img_p, img_out / img_p.name)
            shutil.copy2(lbl_p, lbl_out / lbl_p.name)
        print(f"{split_name}: {len(items)} pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split YOLO dataset 70/20/10.")
    parser.add_argument("--images", type=Path, required=True, help="Folder containing raw images")
    parser.add_argument("--labels", type=Path, required=True, help="Folder containing YOLO .txt labels")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dataset",
        help="Target dataset folder",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_dataset(args.images, args.labels, args.out, args.seed)
