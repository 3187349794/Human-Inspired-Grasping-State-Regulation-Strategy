"""
Train a multi-task ConvNeXt-Base network on the Amazon EMMa dataset.
Outputs:
  - m_vis: approximate visual mass estimate (grams)
  - P_mat: 182-dimensional material feature vector
"""

import os
import sys
import ast
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

# === Configuration ===
CONFIG = {
    'csv_file': 'emma_ready.csv',
    'image_dir': 'images',
    'result_dir': 'result_convnext',
    'log_file': 'training_log.csv',
    'batch_size': 128,
    'lr': 5e-5,
    'num_epochs': 50,
    'num_workers': 8,
    'device': torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

os.makedirs(CONFIG['result_dir'], exist_ok=True)


# ---------------------------------------------------------------------------
# Letterbox Resize: scale image to fit target size while preserving aspect ratio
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


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class EMMaDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        # Keep only samples whose images exist on disk
        self.data['exists'] = self.data['asin'].apply(
            lambda x: os.path.exists(os.path.join(root_dir, f"{x}.jpg"))
        )
        self.data = self.data[self.data['exists']].reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.root_dir, f"{row['asin']}.jpg")
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (224, 224), (255, 255, 255))

        if self.transform:
            image = self.transform(image)

        # Convert mass from pounds to grams, cap at 3000 g
        mass_g = min(float(row['mass']) * 453.592, 3000.0)

        try:
            mat_list = ast.literal_eval(row['materials'])
            materials = torch.tensor(mat_list, dtype=torch.float32)
        except Exception:
            materials = torch.zeros(182, dtype=torch.float32)

        return image, torch.tensor(mass_g, dtype=torch.float32), materials


# ---------------------------------------------------------------------------
# Model: Multi-task ConvNeXt-Base
# ---------------------------------------------------------------------------
class MultiTaskConvNeXT(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.convnext_base(weights='DEFAULT')
        num_ftrs = self.backbone.classifier[2].in_features
        self.backbone.classifier = nn.Identity()

        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(num_ftrs),
            nn.Linear(num_ftrs, 1024),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        # Mass regression head
        self.mass_head = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(),
            nn.Linear(256, 1), nn.Softplus(),
        )
        # Material classification head (182-dim probability vector)
        self.material_head = nn.Sequential(
            nn.Linear(1024, 512), nn.GELU(),
            nn.Linear(512, 182), nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.backbone(x)
        feat = self.shared_fc(x)
        mass_pred = self.mass_head(feat).squeeze()
        mat_pred = self.material_head(feat)
        return mass_pred, mat_pred


# ---------------------------------------------------------------------------
# Loss: ALDE (mass) + BCE (materials)
# ---------------------------------------------------------------------------
class MultiTaskLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    @staticmethod
    def _alde(pred, target):
        """Absolute Log-Difference Error."""
        return torch.mean(torch.abs(torch.log(pred + 1e-6) - torch.log(target + 1e-6)))

    def forward(self, mass_pred, mass_target, mat_pred, mat_target):
        loss_mass = self._alde(mass_pred, mass_target)
        loss_mat = self.bce(mat_pred, mat_target)
        return loss_mass + 0.5 * loss_mat, loss_mass, loss_mat


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train():
    device = CONFIG['device']
    log_path = os.path.join(CONFIG['result_dir'], CONFIG['log_file'])
    print(f"[Train] Device: {device}")

    transform_train = transforms.Compose([
        LetterboxResize((256, 256)),
        transforms.RandomRotation(30, fill=(255, 255, 255)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    transform_val = transforms.Compose([
        LetterboxResize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # Split dataset (90% train, 10% val)
    full_ds = EMMaDataset(CONFIG['csv_file'], CONFIG['image_dir'], transform=transform_train)
    val_ds_full = EMMaDataset(CONFIG['csv_file'], CONFIG['image_dir'], transform=transform_val)
    gen = torch.Generator().manual_seed(42)
    train_size = int(0.9 * len(full_ds))
    val_size = len(full_ds) - train_size
    train_ds, _ = random_split(full_ds, [train_size, val_size], generator=gen)
    _, val_ds = random_split(val_ds_full, [train_size, val_size], generator=gen)

    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True,
                              num_workers=CONFIG['num_workers'], pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'], shuffle=False,
                            num_workers=CONFIG['num_workers'], pin_memory=True)

    model = MultiTaskConvNeXT().to(device)
    criterion = MultiTaskLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['num_epochs'])

    best_mae = float('inf')
    history = []

    for epoch in range(CONFIG['num_epochs']):
        # --- Train ---
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['num_epochs']}",
                    ncols=100, mininterval=1.0, file=sys.stdout)

        for imgs, masses, mats in pbar:
            imgs, masses, mats = imgs.to(device), masses.to(device), mats.to(device)
            optimizer.zero_grad()
            mass_pred, mat_pred = model(imgs)
            loss, l_mass, l_mat = criterion(mass_pred, masses, mat_pred, mats)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            pbar.set_postfix({'loss': f"{loss.item():.2f}"})

        scheduler.step()
        avg_train_loss = np.mean(train_losses)

        # --- Validate ---
        model.eval()
        errors = []
        with torch.no_grad():
            for imgs, masses, mats in val_loader:
                imgs, masses = imgs.to(device), masses.to(device)
                mass_pred, _ = model(imgs)
                errors.extend(torch.abs(mass_pred - masses).cpu().numpy())

        mae = np.mean(errors)
        median_err = np.median(errors)
        print(f"  MAE={mae:.2f}g | Median={median_err:.2f}g | Loss={avg_train_loss:.4f}")

        # Log
        history.append({
            'epoch': epoch + 1, 'train_loss': avg_train_loss,
            'val_mae': mae, 'val_median': median_err,
            'lr': optimizer.param_groups[0]['lr'],
        })
        pd.DataFrame(history).to_csv(log_path, index=False)

        # Save best model
        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), os.path.join(CONFIG['result_dir'], 'best_convnext_model.pth'))
            print(f"  * Saved best model (MAE={best_mae:.2f}g)")

        # Periodic checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(CONFIG['result_dir'], f'epoch_{epoch+1}.pth'))


if __name__ == "__main__":
    train()
