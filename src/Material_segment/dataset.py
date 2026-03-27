"""
PyTorch Dataset for material semantic segmentation.

Loads image-mask pairs from a directory structure:
    root_dir/{split}/images/*.jpg
    root_dir/{split}/masks/*.png

Masks use class indices 0-7:
  0: Background, 1: Wood, 2: Metal, 3: Ceramic,
  4: Plastic, 5: Glass, 6: Fabric, 7: Paper

Background pixels in images are zeroed out to force the network
to focus on foreground material textures.
"""

import os
import concurrent.futures
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class MaterialSegmentationDataset(Dataset):
    def __init__(self, root_dir, split='train', target_size=(512, 512),
                 cache_to_ram=True):
        self.root_dir = root_dir
        self.split = split
        self.target_size = target_size
        self.cache_to_ram = cache_to_ram

        self.img_dir = os.path.join(root_dir, split, 'images')
        self.mask_dir = os.path.join(root_dir, split, 'masks')
        self.images = sorted(f for f in os.listdir(self.img_dir) if f.endswith('.jpg'))

        # Data augmentation
        if split == 'train':
            self.transform = A.Compose([
                # Geometric
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, p=0.5),
                A.RandomScale(scale_limit=0.1, p=0.5),
                # Photometric
                A.RandomBrightnessContrast(p=0.5),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.GaussianBlur(p=0.3),
                # Restore to fixed size after random scaling
                A.Resize(height=target_size[0], width=target_size[1]),
                # Normalize and convert
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ])

        # Optional RAM caching with multi-threaded loading
        self.cached_data = [None] * len(self.images)
        if self.cache_to_ram:
            print(f"[{split.upper()}] Preloading data to RAM...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
                future_map = {
                    executor.submit(self._load_item, name): i
                    for i, name in enumerate(self.images)
                }
                for future in tqdm(concurrent.futures.as_completed(future_map),
                                   total=len(self.images), desc=f"Loading {split}"):
                    self.cached_data[future_map[future]] = future.result()

    def _load_item(self, img_name):
        """Load and resize a single image-mask pair."""
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace('.jpg', '.png'))

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path)

        image = image.resize(self.target_size, Image.BILINEAR)
        mask = mask.resize(self.target_size, Image.NEAREST)

        return np.array(image), np.array(mask)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if self.cache_to_ram:
            image_np, mask_np = self.cached_data[idx]
        else:
            image_np, mask_np = self._load_item(self.images[idx])

        augmented = self.transform(image=image_np, mask=mask_np)
        img_tensor = augmented['image']
        mask_tensor = augmented['mask'].long()

        # Zero out background pixels in the image (class 0)
        bg_mask = (mask_tensor == 0).unsqueeze(0)  # [1, H, W]
        img_tensor.masked_fill_(bg_mask, 0.0)

        return img_tensor.contiguous(), mask_tensor.contiguous()
