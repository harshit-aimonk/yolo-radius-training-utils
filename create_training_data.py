import os
import shutil
from pathlib import Path
from collections import defaultdict

def find_images_and_masks(folder_path):
    images = dict()
    masks = dict()

    for dirpath, _, filenames in os.walk(folder_path):
        for file in filenames:
            file_path = Path(dirpath) / file
            fname = file.lower()

            if fname.endswith("_ball_0.png") and "_gtfine_labelids" not in fname:
                key = fname.replace("_ball_0.png", "")
                images[key] = file_path

            elif fname.endswith("_ball_0_gtfine_labelids.png"):
                key = fname.replace("_ball_0_gtfine_labelids.png", "")
                masks[key] = file_path

    return images, masks

def find_valid_pairs(images_dict, masks_dict):
    valid_pairs = []

    for key in images_dict:
        if key in masks_dict:
            valid_pairs.append((images_dict[key], masks_dict[key]))

    return valid_pairs

def move_valid_pairs(pairs, output_root):
    leftImg_dir = Path(output_root) / "leftImg8bit" / "train"
    gtFine_dir = Path(output_root) / "gtFine" / "train"
    leftImg_dir.mkdir(parents=True, exist_ok=True)
    gtFine_dir.mkdir(parents=True, exist_ok=True)

    for img_path, mask_path in pairs:
        shutil.copy(img_path, leftImg_dir / img_path.name)
        shutil.copy(mask_path, gtFine_dir / mask_path.name)

def main():
    top_dir = "/Users/harshit/Desktop/All Data Recieved"  # 🔁 Replace with your parent folder path
    output_dir = "total_data_manual_new"
    all_valid_pairs = []

    for item in os.listdir(top_dir):
        full_path = Path(top_dir) / item
        if full_path.is_dir():
            print(f"\n📂 Scanning: {full_path}")
            images, masks = find_images_and_masks(full_path)
            valid_pairs = find_valid_pairs(images, masks)

            print(f"   ➤ Found {len(valid_pairs)} valid pairs in {item}")
            all_valid_pairs.extend(valid_pairs)

    print(f"\n✅ Total valid image-mask pairs across all folders: {len(all_valid_pairs)}")
    move_valid_pairs(all_valid_pairs, output_dir)
    print(f"\n📦 Output written to: {output_dir}")

if __name__ == "__main__":
    main()
