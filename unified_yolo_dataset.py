#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Create a YOLO dataset:
  images/train, images/val, annotations/train, annotations/val

Train set:
- Images copied from --images-root (using filenames from the table)
- Labels generated from center_x, center_y, radius (w=h=2r), YOLO normalized

Validation set:
- Images copied from --val-images-root
- Labels copied from --val-labels-root
- Any validation image (by basename) is REMOVED from training outputs
  (both images/train and annotations/train)

Also writes data.yaml with:
  nc: 1
  names: ["cricket-ball"]
"""

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd

try:
    import yaml
except Exception as e:
    raise SystemExit("PyYAML is required. Install with: pip install pyyaml") from e

try:
    from PIL import Image
except Exception as e:
    raise SystemExit("Pillow (PIL) is required. Install with: pip install pillow") from e


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def safe_copy(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def safe_remove(p: Path) -> None:
    try:
        if p.exists():
            p.unlink()
    except Exception:
        pass


def load_table(infile: Path) -> pd.DataFrame:
    if infile.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(infile)
    return pd.read_csv(infile)


def yolo_line(cls_id: int, cx: float, cy: float, r: float, W: int, H: int) -> str:
    cx_n = clamp(cx / W, 0.0, 1.0)
    cy_n = clamp(cy / H, 0.0, 1.0)
    w_n  = clamp((2.0 * r) / W, 0.0, 1.0)
    h_n  = clamp((2.0 * r) / H, 0.0, 1.0)
    return f"{int(cls_id)} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}"


def index_images_by_basename(root: Path) -> dict[str, Path]:
    """
    Recursively index image files by filename (basename -> full path).
    If duplicates exist, last one encountered wins.
    """
    m: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            m[p.name] = p
    return m


def index_labels_by_stem(root: Path) -> dict[str, Path]:
    """
    Recursively index txt label files by stem:
      /path/to/abc.txt -> key 'abc'
    """
    m: dict[str, Path] = {}
    for p in root.rglob("*.txt"):
        if p.is_file():
            m[p.stem] = p
    return m


def write_data_yaml(dataset_root: Path) -> None:
    data = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["cricket-ball"],
    }
    out = dataset_root / "data.yaml"
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Create YOLO dataset from center+radius table + separate validation images/labels folders."
    )
    ap.add_argument("--infile", required=True, help="Input Excel/CSV")
    ap.add_argument("--images-root", required=True, help="Root folder containing training/source images")
    ap.add_argument("--dataset-root", required=True, help="Output dataset root")

    # validation inputs (two folders)
    ap.add_argument("--val-images-root", required=True, help="Validation images folder (source)")
    ap.add_argument("--val-labels-root", required=True, help="Validation labels folder (source, .txt YOLO labels)")

    # columns in table
    ap.add_argument("--image-col", default="image_name", help="Column with image filename")
    ap.add_argument("--cx-col", default="center_x", help="Center X column name (pixels)")
    ap.add_argument("--cy-col", default="center_y", help="Center Y column name (pixels)")
    ap.add_argument("--radius-col", default="avg_radius_px", help="Radius column name")
    ap.add_argument("--class-col", default=None, help="Optional per-row class id column; else --ball-class-id")
    ap.add_argument("--ball-class-id", type=int, default=0, help="Fallback class id if class-col not present")

    ap.add_argument("--strict", action="store_true",
                    help="If set, error out when a referenced train image is missing.")
    ap.add_argument("--copy-only-val", action="store_true",
                    help="If set, only copies val images/labels; still generates train from table.")
    args = ap.parse_args()

    infile = Path(args.infile)
    images_root = Path(args.images_root)
    dataset_root = Path(args.dataset_root)

    val_images_root = Path(args.val_images_root)
    val_labels_root = Path(args.val_labels_root)

    # output dirs
    out_img_train = dataset_root / "images" / "train"
    out_img_val   = dataset_root / "images" / "val"
    out_lbl_train = dataset_root / "annotations" / "train"
    out_lbl_val   = dataset_root / "annotations" / "val"

    ensure_dir(out_img_train)
    ensure_dir(out_img_val)
    ensure_dir(out_lbl_train)
    ensure_dir(out_lbl_val)

    # write data.yaml (cricket-ball, class 0)
    write_data_yaml(dataset_root)

    # index validation images and labels
    val_img_index = index_images_by_basename(val_images_root)
    val_label_index = index_labels_by_stem(val_labels_root)

    # basenames that belong to validation (by filename)
    val_basenames = set(val_img_index.keys())
    val_stems = {Path(b).stem for b in val_basenames}

    # 1) Copy validation set first (images + labels)
    copied_val_images = 0
    copied_val_labels = 0
    missing_val_labels = 0

    for base_name, src_img in val_img_index.items():
        safe_copy(src_img, out_img_val / base_name)
        copied_val_images += 1

        stem = Path(base_name).stem
        src_lbl = val_label_index.get(stem)
        if src_lbl and src_lbl.exists():
            safe_copy(src_lbl, out_lbl_val / f"{stem}.txt")
            copied_val_labels += 1
        else:
            missing_val_labels += 1
            print(f"[WARN] Missing val label for: {base_name} (expected {stem}.txt in {val_labels_root})")

        # Ensure removed from train outputs if present
        safe_remove(out_img_train / base_name)
        safe_remove(out_lbl_train / f"{stem}.txt")

    # 2) Build training set from table, excluding anything in validation
    df = load_table(infile)
    needed = [args.image_col, args.cx_col, args.cy_col, args.radius_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    # group rows by image filename from table
    rows_by_image = defaultdict(list)
    for _, row in df.iterrows():
        img_name = str(row[args.image_col])
        rows_by_image[Path(img_name).name].append(row)  # normalize to basename

    # index all source images by basename
    all_img_index = index_images_by_basename(images_root)

    num_train_written = 0
    num_skipped_val = 0
    num_missing_train_images = 0

    for base_name, rows in rows_by_image.items():
        # exclude validation images from training
        if base_name in val_basenames:
            num_skipped_val += 1
            continue

        src_img = all_img_index.get(base_name)
        if not src_img or not src_img.exists():
            msg = f"[WARN] Train image not found: {base_name} (looked under {images_root})"
            if args.strict:
                raise SystemExit(msg)
            print(msg)
            num_missing_train_images += 1
            continue

        # copy train image
        safe_copy(src_img, out_img_train / base_name)

        # compute labels
        with Image.open(src_img) as im:
            W, H = im.size

        yolo_lines = []
        for row in rows:
            cx = float(row[args.cx_col])
            cy = float(row[args.cy_col])
            r  = float(row[args.radius_col])

            if args.class_col and args.class_col in df.columns:
                cls_id = int(row[args.class_col])
            else:
                cls_id = int(args.ball_class_id)

            yolo_lines.append(yolo_line(cls_id, cx, cy, r, W, H))

        stem = Path(base_name).stem
        out_lbl = out_lbl_train / f"{stem}.txt"
        ensure_dir(out_lbl.parent)
        out_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        num_train_written += 1

    print("\n=== Done ===")
    print(f"Dataset root: {dataset_root.resolve()}")
    print("\n[VAL]")
    print(f"  Images copied:          {copied_val_images}")
    print(f"  Labels copied:          {copied_val_labels}")
    print(f"  Missing val labels:     {missing_val_labels}")
    print("\n[TRAIN]")
    print(f"  Train images/labels:    {num_train_written}")
    print(f"  Skipped (in val set):   {num_skipped_val}")
    print(f"  Missing train images:   {num_missing_train_images}")
    print(f"\nWrote data.yaml: {(dataset_root / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()