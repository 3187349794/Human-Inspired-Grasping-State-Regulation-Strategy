"""
Train the Full-Feature Density Classifier (XGBoost).
Input features: {m_vis, P_mat, V} plus derived physical features.
Output: 3-class density probability distribution [p_L, p_M, p_H].

This corresponds to the full-feature classifier in the Two-Stage Mass
Estimation Framework (Section II of the paper).
"""

import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")

# === Configuration ===
CSV_FILE = 'emma_with_dimensions.csv'
MODEL_PATH = 'result_convnext/best_convnext_model.pth'
IMAGE_DIR = 'images'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 128
OUTPUT_MODEL = 'xgb_full_feature_classifier.json'


# ---------------------------------------------------------------------------
# Shared model/dataset classes (identical to train_convnext.py)
# ---------------------------------------------------------------------------
class LetterboxResize:
    def __init__(self, size, fill_color=(255, 255, 255)):
        self.size = (size, size) if isinstance(size, int) else size
        self.fill_color = fill_color

    def __call__(self, img):
        w, h = img.size
        tw, th = self.size
        scale = min(tw / w, th / h)
        nw, nh = int(w * scale), int(h * scale)
        img = img.resize((nw, nh), Image.BICUBIC)
        new_img = Image.new("RGB", (tw, th), self.fill_color)
        new_img.paste(img, ((tw - nw) // 2, (th - nh) // 2))
        return new_img


class MultiTaskConvNeXT(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.convnext_base(weights=None)
        dummy = models.convnext_base(weights=None)
        num_ftrs = dummy.classifier[2].in_features
        del dummy
        self.backbone.classifier = nn.Identity()
        self.shared_fc = nn.Sequential(
            nn.Flatten(), nn.LayerNorm(num_ftrs),
            nn.Linear(num_ftrs, 1024), nn.GELU(), nn.Dropout(0.2),
        )
        self.mass_head = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(), nn.Linear(256, 1), nn.Softplus(),
        )
        self.material_head = nn.Sequential(
            nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, 182), nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.backbone(x)
        feat = self.shared_fc(x)
        return self.mass_head(feat).squeeze(), self.material_head(feat)


class InferenceDataset(Dataset):
    def __init__(self, df, root_dir):
        self.df = df
        self.root_dir = root_dir
        self.transform = transforms.Compose([
            LetterboxResize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        asin = self.df.iloc[idx]['asin']
        path = os.path.join(self.root_dir, f"{asin}.jpg")
        try:
            image = Image.open(path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        return self.transform(image)


# ---------------------------------------------------------------------------
# Density label assignment
# ---------------------------------------------------------------------------
def assign_density_label(density):
    """
    3-class density level:
      0 (Low):    density < 0.6  (paper, foam)
      1 (Medium): 0.6 <= density < 3.0  (plastic, wood, water)
      2 (High):   density >= 3.0  (metal, stone)
    """
    if density < 0.6:
        return 0
    elif density < 3.0:
        return 1
    else:
        return 2


def main():
    print("[XGB Full-Feature] Training density classifier")

    # --- Prepare data ---
    df = pd.read_csv(CSV_FILE)
    df['exists'] = df['asin'].apply(lambda x: os.path.exists(os.path.join(IMAGE_DIR, f"{x}.jpg")))
    df = df[df['exists']].reset_index(drop=True)

    df['real_mass_g'] = df['mass'] * 453.592
    df['volume'] = df['L_cm'] * df['W_cm'] * df['H_cm']
    df['density'] = df['real_mass_g'] / (df['volume'] + 1e-6)

    # Filter outliers
    mask = (df['density'] > 0.05) & (df['density'] < 20.0) & \
           (df['volume'] > 1.0) & (df['volume'] < 3000.0)
    df_clean = df[mask].copy()
    df_clean['label'] = df_clean['density'].apply(assign_density_label)
    print(f"  Samples: {len(df_clean)}")
    print(f"  Label distribution:\n{df_clean['label'].value_counts().sort_index().to_string()}")

    # --- Extract features via ConvNeXt ---
    print("  Extracting visual features...")
    model = MultiTaskConvNeXT().to(DEVICE)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE), strict=False)
    model.eval()

    dataset = InferenceDataset(df_clean, IMAGE_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=8, pin_memory=True)

    visual_mass_preds, material_preds = [], []
    with torch.no_grad():
        for imgs in tqdm(loader, desc="Feature extraction"):
            imgs = imgs.to(DEVICE)
            m_pred, mat_pred = model(imgs)
            visual_mass_preds.extend(m_pred.cpu().numpy())
            material_preds.extend(mat_pred.cpu().numpy())

    df_clean['visual_mass_g'] = visual_mass_preds
    material_preds = np.array(material_preds)

    # --- Build feature matrix: {m_vis, P_mat, V} + derived features ---
    df_clean['visual_density'] = df_clean['visual_mass_g'] / (df_clean['volume'] + 1e-6)
    df_clean['log_visual'] = np.log1p(df_clean['visual_mass_g'])
    df_clean['log_volume'] = np.log1p(df_clean['volume'])

    physics_feats = df_clean[['visual_mass_g', 'L_cm', 'W_cm', 'H_cm',
                              'volume', 'visual_density', 'log_visual', 'log_volume']].values
    X = np.hstack([physics_feats, material_preds])
    y = df_clean['label'].values

    # --- Train XGBoost ---
    print("  Training XGBoost classifier...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

    clf = xgb.XGBClassifier(
        n_estimators=3000, learning_rate=0.02, max_depth=8,
        subsample=0.8, colsample_bytree=0.6,
        objective='multi:softprob', num_class=3,
        early_stopping_rounds=100, n_jobs=-1,
    )
    clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"  Test accuracy: {acc:.2%}")

    clf.save_model(OUTPUT_MODEL)
    print(f"  Saved: {OUTPUT_MODEL}")


if __name__ == "__main__":
    main()
