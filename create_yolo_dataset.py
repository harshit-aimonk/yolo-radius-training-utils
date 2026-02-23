#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Make YOLO txt annotations from center+radius and draw overlays on the ORIGINAL (already-cropped) images.
No additional cropping is performed.

Expected columns (rename via flags if different):
  - image_name
  - center_x        (pixels, in the given image coords)
  - center_y        (pixels)
  - avg_radius_px   (or tb_radius_px)

Optional:
  - cls_id          (per-row class id; otherwise --ball-class-id is used)

Outputs:
  - annotations/<image_name>.txt        (YOLO normalized lines: class cx cy w h with w=h=2r)
  - ann_ovl/<image_name>_ovl.png        (original image with square bbox and circle drawn)

Example:
  python make_yolo_from_radius_fullimg.py \
    --infile radius_from_masks.xlsx \
    --images-root /path/to/images \
    --radius-col avg_radius_px \
    --ball-class-id 0 \
    --annotations-dir annotations \
    --overlay-dir ann_ovl
"""

import argparse
import os
from collections import defaultdict

import pandas as pd

try:
    from PIL import Image, ImageDraw
except Exception as e:
    raise SystemExit("Pillow (PIL) is required. Install with: pip install pillow") from e


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def yolo_line(cls_id, cx, cy, r, W, H):
    """YOLO normalized line (class cx cy w h) using w=h=2r, clamped to [0,1]."""
    cx_n = clamp(cx / W, 0.0, 1.0)
    cy_n = clamp(cy / H, 0.0, 1.0)
    w_n  = clamp((2.0 * r) / W, 0.0, 1.0)
    h_n  = clamp((2.0 * r) / H, 0.0, 1.0)
    return f"{int(cls_id)} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}"


def draw_overlay_fullimg(img_path, objects, out_path):
    """
    Draw square bbox and circle for a list of objects on the FULL image.
    objects: list of dicts with keys cx, cy, r
    """
    with Image.open(img_path).convert("RGB") as im:
        W, H = im.size
        draw = ImageDraw.Draw(im)
        for obj in objects:
            cx, cy, r = obj["cx"], obj["cy"], obj["r"]

            # square bbox
            x1 = cx - r
            y1 = cy - r
            x2 = cx + r
            y2 = cy + r

            # clamp to image bounds for drawing (optional)
            x1c = clamp(x1, 0, W - 1)
            y1c = clamp(y1, 0, H - 1)
            x2c = clamp(x2, 1, W)
            y2c = clamp(y2, 1, H)

            # draw square box (yellow) and circle (green)
            draw.rectangle([x1c, y1c, x2c, y2c], outline=(255, 255, 0), width=2)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(0, 255, 0), width=2)

        im.save(out_path, format="PNG")


def main():
    ap = argparse.ArgumentParser(description="Make YOLO txt annotations from center+radius and draw full-image overlays.")
    ap.add_argument("--infile", required=True, help="Input Excel/CSV")
    ap.add_argument("--images-root", required=True, help="Folder containing the images referenced by image_name")
    ap.add_argument("--image-col", default="image_name", help="Column with image filename")
    ap.add_argument("--cx-col", default="center_x", help="Center X column name (pixels)")
    ap.add_argument("--cy-col", default="center_y", help="Center Y column name (pixels)")
    ap.add_argument("--radius-col", default="avg_radius_px", help="Radius column (e.g., avg_radius_px or tb_radius_px)")
    ap.add_argument("--class-col", default=None, help="Optional class id column; else use --ball-class-id")
    ap.add_argument("--ball-class-id", type=int, default=0, help="Fallback class id if class-col not present")
    ap.add_argument("--annotations-dir", default="annotations", help="Output folder for YOLO .txt files")
    ap.add_argument("--overlay-dir", default="ann_ovl", help="Output folder for overlay PNGs")
    args = ap.parse_args()

    # load table
    if args.infile.lower().endswith(".xlsx"):
        df = pd.read_excel(args.infile)
    else:
        df = pd.read_csv(args.infile)

    # check columns
    needed = [args.image_col, args.cx_col, args.cy_col, args.radius_col]
    miss = [c for c in needed if c not in df.columns]
    if miss:
        raise SystemExit(f"Missing required columns: {miss}")

    ensure_dir(args.annotations_dir)
    ensure_dir(args.overlay_dir)

    # aggregate per image (so multiple rows per image produce one .txt and one overlay)
    rows_by_image = defaultdict(list)
    for _, row in df.iterrows():
        rows_by_image[row[args.image_col]].append(row)

    num_written = 0
    for img_name, rows in rows_by_image.items():
        img_path = os.path.join(args.images_root, str(img_name))
        if not os.path.isfile(img_path):
            print(f"[WARN] Image not found: {img_path} — skipping.")
            continue

        # read image dims once
        with Image.open(img_path) as im:
            W, H = im.size

        # build YOLO lines & overlay objects
        yolo_lines = []
        overlay_objs = []
        for row in rows:
            cx = float(row[args.cx_col]); cy = float(row[args.cy_col]); r = float(row[args.radius_col])

            # optional class id per-row
            if args.class_col and args.class_col in df.columns:
                cls_id = int(row[args.class_col])
            else:
                cls_id = args.ball_class_id

            # append YOLO line
            yolo_lines.append(yolo_line(cls_id, cx, cy, r, W, H))

            # overlay spec
            overlay_objs.append({"cx": cx, "cy": cy, "r": r})

        # write annotation file
        base = os.path.splitext(os.path.basename(str(img_name)))[0]
        out_txt = os.path.join(args.annotations_dir, base + ".txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))
        num_written += 1

        # write overlay image (draw on full image)
        out_png = os.path.join(args.overlay_dir, base + "_ovl.png")
        draw_overlay_fullimg(img_path, overlay_objs, out_png)

    print(f"Done. Wrote {num_written} annotation files to: {args.annotations_dir}")
    print(f"Overlays saved to: {args.overlay_dir}")


if __name__ == "__main__":
    main()
