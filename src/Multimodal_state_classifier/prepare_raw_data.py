"""
Prepare raw data from the robotic grasping data collection platform.

Reads the original dataset directory structure:
    {source_dir}/{object_name}/initial/        -> GelSight pre-contact images
    {source_dir}/{object_name}/{0,1,2}/{ts}/   -> vision + GelSight post-contact

Outputs a unified sample directory:
    {target_dir}/sample_XXXX/
        vision_state.png    (256x256, center-cropped from camera ROI)
        left_gel_pre.png    (256x256, resize-then-crop)
        left_gel_post.png   (256x256)
        right_gel_pre.png   (256x256)
        right_gel_post.png  (256x256)
        label.txt           (0=Tighten, 1=Hold, 2=Loosen)
        prior_info.txt      (mass friction)
        source_obj.txt      (original object name)
"""

import os
import sys
import time
import random
import shutil
import pandas as pd
from PIL import Image

# === Configuration ===
SOURCE_DIR = r'D:\Desktop\src\Multimodal_state_classifier\dataset_collection'
TARGET_DIR = r'D:\Desktop\src\Multimodal_state_classifier\raw_data'
PRIOR_INFO_FILE = r'D:\Desktop\src\Multimodal_state_classifier\prior_info.xlsx'

# Objects with special physical properties (no-load / slip), assigned random priors
SPECIAL_OBJECTS = ['no_load']


def _load_prior_info(excel_path):
    """Load physical priors (mass, friction) from Excel. Returns mapping and value list."""
    if not os.path.exists(excel_path):
        print(f"Error: {excel_path} not found")
        return None, []
    df = pd.read_excel(excel_path, header=0)
    info_map = {}
    valid_values = []
    for _, row in df.iterrows():
        obj_name = str(row[0]).strip()
        val_str = f"{row[1]} {row[2]}"
        info_map[obj_name] = val_str
        valid_values.append(val_str)
    return info_map, valid_values


def _process_gelsight(src_path, dst_path):
    """Resize GelSight image to 256x256 (aspect-preserving resize then center crop)."""
    try:
        with Image.open(src_path) as img:
            w, h = img.size
            short = 256
            if w < h:
                nw, nh = short, int(h * (short / w))
            else:
                nw, nh = int(w * (short / h)), short
            img = img.resize((nw, nh), Image.LANCZOS)
            left = (nw - 256) // 2
            top = (nh - 256) // 2
            img.crop((left, top, left + 256, top + 256)).save(dst_path)
    except Exception as e:
        print(f"\nError processing GelSight {src_path}: {e}")


def _process_vision(src_path, dst_path):
    """Crop vision image to the gripper ROI: (189,169) -> (445,425), yielding 256x256."""
    try:
        with Image.open(src_path) as img:
            img.crop((189, 169, 445, 425)).save(dst_path)
    except Exception as e:
        print(f"\nError processing vision {src_path}: {e}")


def main():
    prior_map, valid_priors = _load_prior_info(PRIOR_INFO_FILE)
    if prior_map is None:
        return

    if not os.path.exists(SOURCE_DIR):
        print(f"Error: source directory not found -> {SOURCE_DIR}")
        return

    # Reset target directory
    if os.path.exists(TARGET_DIR):
        shutil.rmtree(TARGET_DIR)
    os.makedirs(TARGET_DIR)

    object_list = sorted(d for d in os.listdir(SOURCE_DIR)
                         if os.path.isdir(os.path.join(SOURCE_DIR, d)))
    sample_count = 0
    t0 = time.time()

    for obj_name in object_list:
        obj_path = os.path.join(SOURCE_DIR, obj_name)

        # Determine prior info
        if obj_name in SPECIAL_OBJECTS:
            if not valid_priors:
                continue
            prior_content = None  # will be randomized per sample
        elif obj_name in prior_map:
            prior_content = prior_map[obj_name]
        else:
            continue

        initial_path = os.path.join(obj_path, "initial")
        left_pre_src = os.path.join(initial_path, "left_gel_pre.png")
        right_pre_src = os.path.join(initial_path, "right_gel_pre.png")
        if not (os.path.exists(left_pre_src) and os.path.exists(right_pre_src)):
            continue

        for label in ['0', '1', '2']:
            label_path = os.path.join(obj_path, label)
            if not os.path.exists(label_path):
                continue

            for ts_folder in sorted(os.listdir(label_path)):
                sample_src = os.path.join(label_path, ts_folder)
                vision_src = os.path.join(sample_src, "vision_state.png")
                left_post_src = os.path.join(sample_src, "left_gel_post.png")
                right_post_src = os.path.join(sample_src, "right_gel_post.png")

                if not all(os.path.exists(p) for p in [vision_src, left_post_src, right_post_src]):
                    continue

                sample_count += 1
                sample_dir = os.path.join(TARGET_DIR, f"sample_{sample_count:04d}")
                os.makedirs(sample_dir)

                _process_vision(vision_src, os.path.join(sample_dir, "vision_state.png"))
                _process_gelsight(left_post_src, os.path.join(sample_dir, "left_gel_post.png"))
                _process_gelsight(right_post_src, os.path.join(sample_dir, "right_gel_post.png"))
                _process_gelsight(left_pre_src, os.path.join(sample_dir, "left_gel_pre.png"))
                _process_gelsight(right_pre_src, os.path.join(sample_dir, "right_gel_pre.png"))

                with open(os.path.join(sample_dir, "label.txt"), "w") as f:
                    f.write(label)
                with open(os.path.join(sample_dir, "prior_info.txt"), "w") as f:
                    if obj_name in SPECIAL_OBJECTS:
                        f.write(random.choice(valid_priors))
                    else:
                        f.write(prior_content)
                with open(os.path.join(sample_dir, "source_obj.txt"), "w") as f:
                    f.write(obj_name)

                # Progress
                elapsed = time.time() - t0
                sys.stdout.write(f"\r  Processed {sample_count} samples | {obj_name}/{label} | {elapsed:.0f}s")
                sys.stdout.flush()

    print(f"\n  Done. Total samples: {sample_count}")


if __name__ == "__main__":
    main()
