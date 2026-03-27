# Vision-Based Friction Coefficient Estimation Framework

This module implements the Material Semantic Segmentation Network described
in **Section III** of the paper. It provides pixel-level material
classification, which serves as the foundation for the probabilistic mixture
model of the friction coefficient.


## File Descriptions

| File | Description |
|------|-------------|
| `download_opensurfaces.py` | Downloads images from the OpenSurfaces dataset and generates pixel-level material segmentation masks using triangle-mesh annotations. Applies a two-level blacklist strategy (global + per-class) to filter irrelevant objects. |
| `dataset.py` | PyTorch Dataset class for material segmentation. Implements data augmentation via Albumentations and zeros out background pixels to focus on foreground textures. |
| `train_segmentation.py` | Trains a DeepLabV3+ (ResNet50) network for 8-class material segmentation. Uses a composite loss (weighted CrossEntropy + Dice) with `ignore_index=0` to exclude background from training and evaluation. |

## Material Classes

| Index | Material | Description |
|-------|----------|-------------|
| 0 | Background | Ignored in loss and mIoU |
| 1 | Wood | |
| 2 | Metal | |
| 3 | Ceramic | Including tile |
| 4 | Plastic | Including clear, opaque, rubber/latex |
| 5 | Glass | |
| 6 | Fabric | Including leather |
| 7 | Paper | Including cardboard, tissue |


## Dataset

The training data is collected from the
[OpenSurfaces](http://opensurfaces.cs.cornell.edu/) Materials in Context
(MINC) dataset, supplemented with real-world experimental images. A total of
11,099 images covering 7 material classes are used.

## Environment Setup
 
```bash
conda create -n friction_estimation python=3.9 -y
conda activate friction_estimation
pip install -r requirements.txt
```


### Data Preparation

1. Download the OpenSurfaces JSON annotation files and place them in
   `opensurfaces/`:
   - `photos.photo.json`
   - `shapes.materialshape.json`
   - `shapes.shapesubstance.json`
   - `shapes.shapename.json`

2. Run the download script:
   ```bash
   python download_opensurfaces.py
   ```

3. Organize the data into train/val splits under `data_combined/`:
   ```
   data_combined/
   ├── train/
   │   ├── images/    (*.jpg)
   │   └── masks/     (*.png, pixel values = class index 0-7)
   └── val/
       ├── images/
       └── masks/
   ```

## Usage

### Train the Segmentation Network

```bash
python train_segmentation.py
```

### Output Files

| File | Description |
|------|-------------|
| `results/checkpoints/best_model.pth` | Best model weights (by foreground mIoU) |
| `results/checkpoints/final_model.pth` | Final epoch model weights |
| `results/training_log.csv` | Per-epoch training metrics |


