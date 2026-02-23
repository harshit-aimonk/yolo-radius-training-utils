#!/usr/bin/env python3
import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---- SETTINGS (run from inside crop_radius_data) ----
CROPS_DIR = "total_data_manual_new/leftImg8bit/train"
MASKS_DIR = "total_data_manual_new/gtFine/train"
OVL_DIR   = "total_data_manual_new/ovl"
EXCEL_OUT = "total_data_manual_new/radius_from_masks_new.xlsx"
SUFFIX    = "_gtFine_labelIds"   # mask suffix to strip to get image basename
IMG_EXTS  = [".png", ".jpg", ".jpeg"]  # try in this order when finding crop

os.makedirs(OVL_DIR, exist_ok=True)

def to_gray_label(img):
    """
    Reads mask (could be 1/3/4 channels) and returns a SINGLE-channel label image.
    We expect label 1=ball, 0=background.
    """
    if img.ndim == 2:
        return img
    # 3 or 4 channel: take first channel (common for indexed/encoded PNGs),
    # if that's degenerate, fallback to cvtColor
    ch0 = img[..., 0]
    # Heuristic: if more than 2 unique values across channels, channel 0 is fine
    if np.unique(ch0).size >= 2:
        return ch0
    # fallback
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def find_crop_for(base_name):
    """
    Find a crop file that matches base_name with common extensions.
    Returns (path or None).
    """
    for ext in IMG_EXTS:
        p = os.path.join(CROPS_DIR, base_name + ext)
        if os.path.isfile(p):
            return p
    return None

# def compute_center_and_radii(ball_mask):
#     """
#     ball_mask: uint8 binary mask with 1 for ball, 0 for background
#     Returns:
#       center (cx, cy) in mask coords (float),
#       avg_radius (float or None),
#       tb_radius (float or None),
#       contour_pts (Nx2 int array) or None
#     """
#     # Moments center
#     M = cv2.moments(ball_mask, binaryImage=True)
#     if M["m00"] == 0:
#         return None, None, None, None
#     cx = M["m10"] / M["m00"]
#     cy = M["m01"] / M["m00"]

#     # Largest contour
#     contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
#     if not contours:
#         return (cx, cy), None, None, None
#     cnt = max(contours, key=cv2.contourArea)
#     contour_pts = cnt[:, 0, :].astype(np.float32)  # (N,2) x,y

#     # Average radius = median distance of boundary points to the center
#     dx = contour_pts[:, 0] - cx
#     dy = contour_pts[:, 1] - cy
#     radii = np.sqrt(dx * dx + dy * dy)
#     avg_radius = float(np.median(radii))

#     # Top-bottom radius along vertical through rounded cx
#     h, w = ball_mask.shape[:2]
#     col = int(np.clip(round(cx), 0, w - 1))
#     vertical_ys = np.where(ball_mask[:, col] == 1)[0]
#     if vertical_ys.size > 0:
#         top_y = int(vertical_ys.min())
#         bottom_y = int(vertical_ys.max())
#         tb_radius = 0.5 * float(np.hypot(col - col, bottom_y - top_y))
#     else:
#         # fallback: overall min/max ys across mask
#         ys, xs = np.where(ball_mask == 1)
#         if ys.size == 0:
#             tb_radius = None
#         else:
#             top_y = int(ys.min())
#             bottom_y = int(ys.max())
#             tb_radius = 0.5 * float(bottom_y - top_y)

#     return (cx, cy), avg_radius, tb_radius, contour_pts.astype(np.int32)

def compute_center_and_radii(ball_mask):
    """
    ball_mask: uint8 binary mask with 1 for ball, 0 for background

    Returns:
      center (cx, cy) in mask coords (float),
      shortest_radius (float or None),      # <-- min distance from center to boundary
      tb_radius (float or None),            # vertical top-bottom radius through cx
      contour_pts (Nx2 int array) or None
    """
    # Moments center
    M = cv2.moments(ball_mask, binaryImage=True)
    if M["m00"] == 0:
        return None, None, None, None
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]

    # Largest contour
    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return (cx, cy), None, None, None

    cnt = max(contours, key=cv2.contourArea)
    contour_pts = cnt[:, 0, :].astype(np.float32)  # (N, 2) as float

    # ---- shortest radius: min distance from center to any contour SEGMENT ----
    # Vectorized point-to-segment distance
    P = np.array([cx, cy], dtype=np.float32)              # (2,)
    A = contour_pts                                       # (N,2)
    B = np.roll(contour_pts, -1, axis=0)                  # next point, wrapping (N,2)
    AB = B - A                                            # (N,2)
    AP = P - A                                            # (N,2)
    ab2 = (AB[:, 0]**2 + AB[:, 1]**2)                     # (N,)
    # Handle degenerate segments (duplicate points): treat as point distance
    deg = ab2 <= 1e-12
    t = np.zeros_like(ab2, dtype=np.float32)
    t[~deg] = (AP[~deg, 0]*AB[~deg, 0] + AP[~deg, 1]*AB[~deg, 1]) / ab2[~deg]
    t = np.clip(t, 0.0, 1.0)                              # projection clamp
    closest = A + (AB * t[:, None])                       # (N,2)
    d2 = (P[0] - closest[:, 0])**2 + (P[1] - closest[:, 1])**2
    shortest_radius = float(np.sqrt(d2.min()))

    # ---- top-bottom radius along vertical through rounded cx ----
    h, w = ball_mask.shape[:2]
    col = int(np.clip(round(cx), 0, w - 1))
    vertical_ys = np.where(ball_mask[:, col] == 1)[0]
    if vertical_ys.size > 0:
        top_y = int(vertical_ys.min())
        bottom_y = int(vertical_ys.max())
        tb_radius = 0.5 * float(bottom_y - top_y)  # purely vertical distance / 2
    else:
        ys, xs = np.where(ball_mask == 1)
        if ys.size == 0:
            tb_radius = None
        else:
            top_y = int(ys.min())
            bottom_y = int(ys.max())
            tb_radius = 0.5 * float(bottom_y - top_y)

    return (cx, cy), shortest_radius, tb_radius, contour_pts.astype(np.int32)


def draw_overlay(crop_bgr, cx, cy, avg_radius, top, bottom, out_path):
    """Draw center, top/bottom, and avg-radius circle on the crop and save."""
    vis = crop_bgr.copy()
    # center
    cv2.circle(vis, (int(round(cx)), int(round(cy))), 4, (255, 255, 255), -1)
    # top/bottom if provided
    if top is not None:
        cv2.circle(vis, (int(top[0]), int(top[1])), 4, (0, 255, 255), -1)
    if bottom is not None:
        cv2.circle(vis, (int(bottom[0]), int(bottom[1])), 4, (255, 255, 0), -1)
    # radius circle
    if avg_radius is not None and np.isfinite(avg_radius):
        cv2.circle(vis, (int(round(cx)), int(round(cy))), int(round(avg_radius)), (0, 0, 255), 2)
        cv2.putText(vis, f"avg R={avg_radius:.2f}px",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, vis)

def main():
    mask_files = [f for f in os.listdir(MASKS_DIR)
                  if f.lower().endswith(".png") and not f.startswith(".")]
    rows = []

    for mf in tqdm(mask_files, desc="Processing masks"):
        mask_path = os.path.join(MASKS_DIR, mf)
        mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask_img is None:
            print(f"⚠️ Could not read mask: {mask_path}")
            continue

        label = to_gray_label(mask_img)

        # Build binary ball mask (1=ball, 0=bg); accept masks where ball is value 1
        ball_mask = (label == 1).astype(np.uint8)

        if np.count_nonzero(ball_mask) == 0:
            # Try a fallback: if it's not strictly 0/1 but has other labels, pick the max label
            uniq = np.unique(label)
            if uniq.size > 1:
                # choose the most frequent non-zero as "ball"
                vals, counts = np.unique(label[label > 0], return_counts=True)
                if vals.size > 0:
                    ball_val = int(vals[np.argmax(counts)])
                    ball_mask = (label == ball_val).astype(np.uint8)

        center, avg_r, tb_r, contour_pts = compute_center_and_radii(ball_mask)
        if center is None:
            # nothing found; still record a row
            base = os.path.splitext(mf)[0]
            image_base = base.replace(SUFFIX, "")
            rows.append({
                "image_name": image_base + ".png",
                "mask_name": mf,
                "center_x": np.nan,
                "center_y": np.nan,
                "avg_radius_px": np.nan,
                "tb_radius_px": np.nan,
            })
            continue

        cx, cy = center

        # derive top/bottom for overlay (best-effort)
        h, w = ball_mask.shape[:2]
        col = int(np.clip(round(cx), 0, w - 1))
        v_ys = np.where(ball_mask[:, col] == 1)[0]
        top = bottom = None
        if v_ys.size > 0:
            top = (col, int(v_ys.min()))
            bottom = (col, int(v_ys.max()))

        # Save overlay on the corresponding crop if we find it
        base = os.path.splitext(mf)[0]
        image_base = base.replace(SUFFIX, "")   # the crop's basename (without extension)
        crop_path = find_crop_for(image_base)
        if crop_path is not None:
            crop_bgr = cv2.imread(crop_path, cv2.IMREAD_COLOR)
            if crop_bgr is not None:
                # NOTE: mask coordinates must align with crop dimensions.
                # If your mask and crop shapes differ, you may need to resize or
                # adjust offsets here. Assuming they match 1:1.
                out_path = os.path.join(OVL_DIR, f"{image_base}_ovl.jpg")
                draw_overlay(crop_bgr, cx, cy, avg_r, top, bottom, out_path)
            else:
                print(f"⚠️ Could not read crop image: {crop_path}")
        else:
            # fall back: visualize on mask itself (converted to 3-channel)
            mask_vis = cv2.cvtColor((ball_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            out_path = os.path.join(OVL_DIR, f"{image_base}_ovl.jpg")
            draw_overlay(mask_vis, cx, cy, avg_r, top, bottom, out_path)

        # Record a row
        rows.append({
            "image_name": image_base + ".png",
            "mask_name": mf,
            "center_x": float(cx),
            "center_y": float(cy),
            "avg_radius_px": float(avg_r) if avg_r is not None else np.nan,
            "tb_radius_px": float(tb_r) if tb_r is not None else np.nan,
        })

    # Save Excel
    df = pd.DataFrame(rows,
                      columns=["image_name","mask_name","center_x","center_y","avg_radius_px","tb_radius_px"])
    df.to_excel(EXCEL_OUT, index=False)
    print(f"✅ Done. Saved {len(df)} rows to {EXCEL_OUT}")
    print(f"🖼️ Overlays saved to: {OVL_DIR}/")

if __name__ == "__main__":
    main()

