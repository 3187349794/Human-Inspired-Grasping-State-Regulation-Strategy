# Multimodal State Classifier

This module implements the Multimodal State Classifier described in
**Section IV** of the paper. It fuses physical priors, real-time tactile
images, and global visual images to output discrete grasp regulation actions.


## File Descriptions

| File | Description |
|------|-------------|
| `prepare_raw_data.py` | Preprocesses raw grasping data from the collection platform. Crops vision images to the gripper ROI (256×256), resizes GelSight tactile images, and organizes samples with labels and physical priors. |
| `pack_dataset.py` | Packs all prepared samples into NumPy arrays (.npy) for efficient training. Performs z-score normalization on physical priors (mass, friction). |
| `model.py` | Defines the Multimodal State Classifier architecture: three-branch network (vision, tactile, prior) with concatenation fusion and a classification head. |
| `train_kfold.py` | Trains the classifier using 5-fold stratified cross-validation. Selects the best model per fold by weighted F1-score. Uses class-balanced loss, label smoothing, gradient clipping, and mixed-precision training. |


## Dataset Structure

The raw grasping data is collected using a Robotiq 2F-85 gripper equipped with
Vision-Based Tactile Sensors (VBTS) and an Intel RealSense D435i wrist camera.

### Raw Collection Structure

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

### Physical Priors

A separate Excel file (`prior_info.xlsx`) maps each object name to its
physical priors: estimated mass (g) and conservative friction coefficient.

## Usage

## Environment Setup
 
```bash
conda create -n multimodal_classifier python=3.9 -y
conda activate multimodal_classifier
pip install -r requirements.txt
```



### Step 1: Prepare Raw Data

```bash
python prepare_raw_data.py
```

Crops and resizes all images to 256×256 and organizes them into a unified
`raw_data/sample_XXXX/` directory structure.

### Step 2: Pack into NumPy Arrays

```bash
python pack_dataset.py
```

Generates `.npy` files under `data/` for efficient batch loading during training.

### Step 3: Train with 5-Fold Cross-Validation

```bash
python train_kfold.py
```

### Output Files

| File | Description |
|------|-------------|
| `results_kfold/fold_{k}_best.pth` | Best model weights for fold k (by F1-score) |
| `results_kfold/training_log.csv` | Per-epoch metrics for all folds |


