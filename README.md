# Human-Inspired Grasping State Regulation Strategy

Code and dataset for the letter: Human-Inspired Grasping State Regulation Strategy Based on Visual Feedforward and Tactile Gating Reflexes

---

## Multimedia Materials

### Video

File: `video.mp4`

This video provides an overview of the system architecture and its underlying logic, followed by a demonstration of the grasping experiments and fixed-object grasping experiment presented in Section VI.B of the paper. It offers visual context for the experimental procedures and results described in the text. Any standard media player supporting MP4 (e.g., VLC 3.0 or later) is sufficient.

---

## Source Code

Language: Python 3.x

The source code is organized into four modules, each corresponding to a core component of the system described in the paper.

---

## Module 1: Two-Stage Mass Estimation (`src/Mass_estimate/`)

This module implements the Two-Stage Mass Estimation Framework described in **Section II** of the paper. It estimates the mass of an object from a single monocular image by combining a ConvNeXt-Base visual backbone with parallel XGBoost density classifiers and a dynamic routing mechanism.

### File Descriptions

| File | Description |
|------|-------------|
| `freeze_dried_data.py` | Reader for the FDD file format used by the Amazon EMMa dataset. |
| `extract_metadata.py` | Extracts ASIN, mass, and material vectors from the EMMa FDD database. Filters for graspable objects under 3 kg. |
| `download_images.py` | Downloads product images from Amazon by ASIN. Supports multi-threaded incremental downloading. |
| `fetch_dimensions.py` | Extracts 3D bounding box dimensions (L, W, H in cm) from the EMMa FDD database and computes approximate volume. |
| `train_convnext.py` | Trains the multi-task ConvNeXt-Base backbone that outputs visual mass estimate `m_vis` and 182-dim material feature vector `P_mat`. |
| `train_xgb_full.py` | Trains the full-feature density classifier (XGBoost). Input: `{m_vis, P_mat, V}`. Output: 3-class density probabilities. |
| `train_xgb_material.py` | Trains the pure-material density classifier (XGBoost). Input: `P_mat` only. Output: 3-class density probabilities. |

### Dataset

This module uses the [Amazon EMMa v1.1](https://emma.stanford.edu/downloads.html) dataset, which provides mass labels and material annotations for consumer products. Download `EMMa_v1.1.fdd` and `splits_v1.1.fdd` and place them in the working directory.

### Usage

**Step 1: Environment Setup**

```bash
conda create -n mass_estimation python=3.9 -y
conda activate mass_estimation
pip install -r requirements.txt
```

**Step 2: Data Preparation**

```bash
python extract_metadata.py
python download_images.py
python fetch_dimensions.py
```

**Step 3: Train ConvNeXt-Base Backbone**

```bash
python train_convnext.py
```

This produces `result_convnext/best_convnext_model.pth`, which is used by both XGBoost classifiers for feature extraction.

**Step 4: Train XGBoost Density Classifiers**

```bash
python train_xgb_full.py
python train_xgb_material.py
```

### Output Files

| File | Description |
|------|-------------|
| `result_convnext/best_convnext_model.pth` | Best ConvNeXt-Base model weights |
| `xgb_full_feature_classifier.json` | Full-feature XGBoost classifier |
| `xgb_pure_material_classifier.json` | Pure-material XGBoost classifier |

---

## Module 2: Vision-Based Friction Coefficient Estimation (`src/Material_segment/`)

This module implements the Material Semantic Segmentation Network described in **Section III** of the paper. It provides pixel-level material classification, which serves as the foundation for the probabilistic mixture model of the friction coefficient.

### File Descriptions

| File | Description |
|------|-------------|
| `download_opensurfaces.py` | Downloads images from the OpenSurfaces dataset and generates pixel-level material segmentation masks using triangle-mesh annotations. Applies a two-level blacklist strategy to filter irrelevant objects. |
| `dataset.py` | PyTorch Dataset class for material segmentation. Implements data augmentation via Albumentations and zeros out background pixels to focus on foreground textures. |
| `train_segmentation.py` | Trains a DeepLabV3+ (ResNet50) network for 8-class material segmentation. Uses a composite loss (weighted CrossEntropy + Dice) with `ignore_index=0` to exclude background from training and evaluation. |

### Material Classes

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

### Dataset

The training data is collected from the [OpenSurfaces](http://opensurfaces.cs.cornell.edu/) Materials in Context (MINC) dataset, supplemented with real-world experimental images. A total of 11,099 images covering 7 material classes are used.

### Usage

**Environment Setup**

```bash
conda create -n friction_estimation python=3.9 -y
conda activate friction_estimation
pip install -r requirements.txt
```

**Data Preparation**

Download the OpenSurfaces JSON annotation files and place them in `opensurfaces/`:
- `photos.photo.json`
- `shapes.materialshape.json`
- `shapes.shapesubstance.json`
- `shapes.shapename.json`

```bash
python download_opensurfaces.py
```

Organize the data into train/val splits under `data_combined/`:

```
data_combined/
├── train/
│   ├── images/    (*.jpg)
│   └── masks/     (*.png, pixel values = class index 0-7)
└── val/
    ├── images/
    └── masks/
```

**Train the Segmentation Network**

```bash
python train_segmentation.py
```

### Output Files

| File | Description |
|------|-------------|
| `results/checkpoints/best_model.pth` | Best model weights (by foreground mIoU) |
| `results/checkpoints/final_model.pth` | Final epoch model weights |
| `results/training_log.csv` | Per-epoch training metrics |

---

## Module 3: Multimodal State Classifier (`src/Multimodal_state_classifier/`)

This module implements the Multimodal State Classifier described in **Section IV** of the paper. It fuses physical priors, real-time tactile images, and global visual images to output discrete grasp regulation actions.

### File Descriptions

| File | Description |
|------|-------------|
| `prepare_raw_data.py` | Preprocesses raw grasping data from the collection platform. Crops vision images to the gripper ROI (256×256), resizes GelSight tactile images, and organizes samples with labels and physical priors. |
| `pack_dataset.py` | Packs all prepared samples into NumPy arrays (.npy) for efficient training. Performs z-score normalization on physical priors (mass, friction). |
| `model.py` | Defines the Multimodal State Classifier architecture: three-branch network (vision, tactile, prior) with concatenation fusion and a classification head. |
| `train_kfold.py` | Trains the classifier using 5-fold stratified cross-validation. Selects the best model per fold by weighted F1-score. Uses class-balanced loss, label smoothing, gradient clipping, and mixed-precision training. |

### Dataset Structure

The raw grasping data is collected using a Robotiq 2F-85 gripper equipped with Vision-Based Tactile Sensors (VBTS) and an Intel RealSense D435i wrist camera.

```
dataset_collection/
├── {object_name}/
│   ├── initial/
│   │   ├── left_gel_pre.png     (GelSight background frame)
│   │   └── right_gel_pre.png
│   ├── 0/                       (label: Tighten)
│   │   └── {timestamp}/
│   │       ├── vision_state.png (wrist camera image)
│   │       ├── left_gel_post.png
│   │       └── right_gel_post.png
│   ├── 1/                       (label: Hold)
│   └── 2/                       (label: Loosen)
```

A separate Excel file (`prior_info.xlsx`) maps each object name to its physical priors: estimated mass (g) and conservative friction coefficient.

### Usage

**Environment Setup**

```bash
conda create -n multimodal_classifier python=3.9 -y
conda activate multimodal_classifier
pip install -r requirements.txt
```

**Step 1: Prepare Raw Data**

```bash
python prepare_raw_data.py
```

Crops and resizes all images to 256×256 and organizes them into a unified `raw_data/sample_XXXX/` directory structure.

**Step 2: Pack into NumPy Arrays**

```bash
python pack_dataset.py
```

Generates `.npy` files under `data/` for efficient batch loading during training.

**Step 3: Train with 5-Fold Cross-Validation**

```bash
python train_kfold.py
```

### Output Files

| File | Description |
|------|-------------|
| `results_kfold/fold_{k}_best.pth` | Best model weights for fold k (by F1-score) |
| `results_kfold/training_log.csv` | Per-epoch metrics for all folds |

---

## Module 4: Gripper Control (`src/Robotiq_control/`)

This module contains the hardware control code for closed-loop grasping experiments.

### File Descriptions

| File | Description |
|------|-------------|
| `gripper_driver.py` | Robotiq 2F-85 gripper driver via Modbus RTU. Provides activation, position control, status readback, and feedback-based grasping with early braking. |
| `inference_server.py` | AI inference server. Manages RealSense and GelSight cameras, runs the Multimodal State Classifier, applies safety thresholds, and serves predictions over TCP socket. |
| `closed_loop_controller.py` | Closed-loop control client. Receives discrete actions from the inference server and maps them to incremental gripper position commands. Logs all actions with millisecond timestamps. |
| `capture_initial_frames.py` | Captures tactile sensor background frames (pre-contact) for computing difference images during inference. Run once before each grasping session. |

### Usage

**Environment Setup**

```bash
conda create -n gripper_control python=3.10 -y
conda activate gripper_control
pip install -r requirements.txt
```

**Closed-Loop Grasping Experiment**

```bash
# Step 1: Start the AI inference server (on the GPU machine)
python inference_server.py

# Step 2: Capture background frames (gripper must be empty)
python capture_initial_frames.py
# Press 's' to save, then 'q' to quit

# Step 3: Start the closed-loop controller
python closed_loop_controller.py
```

---

## Dataset and Pretrained Models

The dataset and pretrained model weights are available at: XXXXXX

---

## Contact

Available upon acceptance.