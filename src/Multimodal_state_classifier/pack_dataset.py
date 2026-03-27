"""
Pack the prepared raw samples into NumPy arrays for efficient training.

Reads from: raw_data/sample_XXXX/
Outputs to: data/
    X_train_images.npy       (N, 5, 256, 256, 3)  uint8
    X_train_priors.npy       (N, 2)                float32, z-score normalized
    y_train.npy              (N,)                  int32
    X_train_special_mask.npy (N,)                  bool
    prior_stats.npz          {mean, std}           for inference denormalization

Image channels (axis=1):
    0: vision_state
    1: left_gel_pre   (background frame before contact)
    2: left_gel_post  (current contact frame)
    3: right_gel_pre
    4: right_gel_post
"""

import os
import glob
import numpy as np
import cv2
from tqdm import tqdm

# === Configuration ===
RAW_DATA_DIR = r'D:\Desktop\src\Multimodal_state_classifier\raw_data'
DATA_DIR = r'D:\Desktop\src\Multimodal_state_classifier\data'
IMG_SHAPE = (256, 256)

# Objects whose samples should not participate in Mixup augmentation
SPECIAL_OBJECTS = ['no_load', 'aluminum_alloy_cylinder', 'nylon']


def _load_image(path):
    """Load and resize an image to IMG_SHAPE."""
    img = cv2.imread(path)
    if img is None:
        return np.zeros((*IMG_SHAPE, 3), dtype=np.uint8)
    return cv2.resize(img, IMG_SHAPE, interpolation=cv2.INTER_AREA)


def main():
    sample_folders = sorted(glob.glob(os.path.join(RAW_DATA_DIR, 'sample_*')))
    if not sample_folders:
        print(f"Error: no sample folders found in {RAW_DATA_DIR}")
        return

    print(f"[Pack] Found {len(sample_folders)} sample folders")

    images_list, priors_list, labels_list, special_flags = [], [], [], []

    for folder in tqdm(sample_folders, desc="Packing"):
        try:
            # Check if this sample is from a special object
            is_special = False
            obj_file = os.path.join(folder, 'source_obj.txt')
            if os.path.exists(obj_file):
                with open(obj_file, 'r') as f:
                    if f.read().strip() in SPECIAL_OBJECTS:
                        is_special = True

            # Load 5 images and stack
            stacked = np.stack([
                _load_image(os.path.join(folder, 'vision_state.png')),
                _load_image(os.path.join(folder, 'left_gel_pre.png')),
                _load_image(os.path.join(folder, 'left_gel_post.png')),
                _load_image(os.path.join(folder, 'right_gel_pre.png')),
                _load_image(os.path.join(folder, 'right_gel_post.png')),
            ], axis=0)

            prior = np.loadtxt(os.path.join(folder, 'prior_info.txt'), ndmin=1)
            if prior.shape != (2,):
                continue
            label = np.loadtxt(os.path.join(folder, 'label.txt'), dtype=np.int32)

            images_list.append(stacked)
            priors_list.append(prior)
            labels_list.append(label)
            special_flags.append(is_special)

        except Exception as e:
            print(f"  Skipping {folder}: {e}")

    if not images_list:
        print("Error: no valid samples")
        return

    X_images = np.array(images_list, dtype=np.uint8)
    X_priors = np.array(priors_list, dtype=np.float32)
    y_labels = np.array(labels_list, dtype=np.int32)
    special_mask = np.array(special_flags, dtype=bool)

    # Z-score normalization on physical priors
    prior_mean = X_priors.mean(axis=0)
    prior_std = X_priors.std(axis=0)
    prior_std[prior_std < 1e-6] = 1e-6
    X_priors_norm = (X_priors - prior_mean) / prior_std

    os.makedirs(DATA_DIR, exist_ok=True)
    np.save(os.path.join(DATA_DIR, 'X_train_images.npy'), X_images)
    np.save(os.path.join(DATA_DIR, 'X_train_priors.npy'), X_priors_norm)
    np.save(os.path.join(DATA_DIR, 'y_train.npy'), y_labels)
    np.save(os.path.join(DATA_DIR, 'X_train_special_mask.npy'), special_mask)
    np.savez(os.path.join(DATA_DIR, 'prior_stats.npz'), mean=prior_mean, std=prior_std)

    print(f"  Done. Total: {len(y_labels)} | Special: {special_mask.sum()} | Normal: {len(y_labels) - special_mask.sum()}")


if __name__ == "__main__":
    main()
