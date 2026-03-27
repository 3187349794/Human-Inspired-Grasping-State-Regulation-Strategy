# Two-Stage Mass Estimation Framework

This module implements the Two-Stage Mass Estimation Framework described in
**Section II** of the paper. It estimates the mass of an object from a single
monocular image by combining a ConvNeXt-Base visual backbone with parallel
XGBoost density classifiers and a dynamic routing mechanism.


## File Descriptions

| File | Description |
|------|-------------|
| `freeze_dried_data.py` | Reader for the FDD file format used by the Amazon EMMa dataset. |
| `extract_metadata.py` | Extracts ASIN, mass, and material vectors from the EMMa FDD database. Filters for graspable objects under 3 kg. |
| `download_images.py` | Downloads product images from Amazon by ASIN. Supports multi-threaded incremental downloading. |
| `fetch_dimensions.py` | Extracts 3D bounding box dimensions (L, W, H in cm) from the EMMa FDD database and computes approximate volume. |
| `train_convnext.py` | Trains the multi-task ConvNeXt-Base backbone that outputs visual mass estimate `m_vis` and 182-dim material feature vector `P_mat`. |
| `train_xgb_full.py` | Trains the **full-feature density classifier** (XGBoost). Input: `{m_vis, P_mat, V}`. Output: 3-class density probabilities. |
| `train_xgb_material.py` | Trains the **pure-material density classifier** (XGBoost). Input: `P_mat` only. Output: 3-class density probabilities. |


## Dataset

This project uses the [Amazon EMMa v1.1](https://emma.stanford.edu/downloads.html)
dataset, which provides mass labels and material annotations for consumer
products. Download the dataset files `EMMa_v1.1.fdd` and `splits_v1.1.fdd`
and place them in the working directory.

## Usage

### Step 1: Environment Setup
 
```bash
conda create -n mass_estimation python=3.9 -y
conda activate mass_estimation
pip install -r requirements.txt
```

### Step 2: Data Preparation

```bash
# Extract metadata (ASIN, mass, materials) from the EMMa dataset
python extract_metadata.py

# Download product images
python download_images.py

# Extract 3D bounding box dimensions
python fetch_dimensions.py
```

### Step 3: Train ConvNeXt-Base Backbone

```bash
python train_convnext.py
```

This produces `result_convnext/best_convnext_model.pth`, which is used by both
XGBoost classifiers for feature extraction.

### Step 4: Train XGBoost Density Classifiers

```bash
# Full-feature classifier (uses m_vis + P_mat + volume)
python train_xgb_full.py

# Pure-material classifier (uses P_mat only)
python train_xgb_material.py
```

### Output Files

| File | Description |
|------|-------------|
| `result_convnext/best_convnext_model.pth` | Best ConvNeXt-Base model weights |
| `xgb_full_feature_classifier.json` | Full-feature XGBoost classifier |
| `xgb_pure_material_classifier.json` | Pure-material XGBoost classifier |

