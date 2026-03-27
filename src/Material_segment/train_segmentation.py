"""
Train a DeepLabV3+ (ResNet50) material semantic segmentation network.

The network classifies each foreground pixel into one of 7 material classes.
Background (class 0) is ignored in both the loss function and mIoU evaluation.

Loss: 0.5 * Weighted_CrossEntropy + 0.5 * Dice  (both with ignore_index=0)

This corresponds to the Material Semantic Segmentation Network described
in Section III of the paper.
"""

import os
import time
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
import segmentation_models_pytorch as smp
import pandas as pd
from tqdm import tqdm

from dataset import MaterialSegmentationDataset

# === Configuration ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_combined")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 76
NUM_WORKERS = 4
EPOCHS = 100
LEARNING_RATE = 1.5e-4
WEIGHT_DECAY = 1e-4

CLASSES = ['Background', 'Wood', 'Metal', 'Ceramic', 'Plastic',
           'Glass', 'Fabric', 'Paper']
NUM_CLASSES = len(CLASSES)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model():
    return smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        in_channels=3,
        classes=NUM_CLASSES,
    )


# ---------------------------------------------------------------------------
# Loss: Weighted CE + Dice (background ignored)
# ---------------------------------------------------------------------------
# Log-smoothed class weights to handle class imbalance
CLASS_WEIGHTS = torch.tensor([
    0.0,  # Background (ignored)
    1.4,  # Wood
    1.4,  # Metal
    1.8,  # Ceramic
    1.0,  # Plastic (baseline)
    1.6,  # Glass
    1.5,  # Fabric
    2.0,  # Paper
]).to(DEVICE)

ce_loss_fn = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS, ignore_index=0)
dice_loss_fn = smp.losses.DiceLoss(mode='multiclass', from_logits=True,
                                   ignore_index=0)


def criterion(preds, targets):
    return 0.5 * ce_loss_fn(preds, targets) + 0.5 * dice_loss_fn(preds, targets)


# ---------------------------------------------------------------------------
# Training and validation
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, scaler):
    model.train()
    running_loss = 0.0

    for images, masks in tqdm(loader, desc="Train", leave=False):
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()
        with autocast('cuda'):
            outputs = model(images)
            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item()

    return running_loss / len(loader)


def validate(model, loader):
    model.eval()
    running_loss = 0.0
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, device=DEVICE)

    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Val", leave=False):
            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            with autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, masks)
            running_loss += loss.item()

            # Foreground-only confusion matrix
            preds = torch.argmax(outputs, dim=1).view(-1)
            targets = masks.view(-1)
            fg_mask = (targets != 0)

            if fg_mask.sum() > 0:
                fg_preds = preds[fg_mask]
                fg_targets = targets[fg_mask]
                idx = NUM_CLASSES * fg_targets.long() + fg_preds.long()
                counts = torch.bincount(idx, minlength=NUM_CLASSES ** 2)
                confusion += counts.view(NUM_CLASSES, NUM_CLASSES)

    # Foreground mIoU (classes 1-7)
    intersection = torch.diag(confusion)[1:]
    union = confusion.sum(1)[1:] + confusion.sum(0)[1:] - intersection
    iou = intersection / (union + 1e-6)
    miou = torch.mean(iou).item() * 100.0

    return running_loss / len(loader), miou


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"[Train] Device: {DEVICE} | Epochs: {EPOCHS}")

    train_ds = MaterialSegmentationDataset(DATA_DIR, split='train', cache_to_ram=True)
    val_ds = MaterialSegmentationDataset(DATA_DIR, split='val', cache_to_ram=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              persistent_workers=True, prefetch_factor=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True,
                            persistent_workers=True, prefetch_factor=2)

    model = build_model().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)
    scaler = GradScaler('cuda')
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                     factor=0.5, patience=10)

    log_history = []
    best_miou = 0.0
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        t_loss = train_one_epoch(model, train_loader, optimizer, scaler)
        v_loss, v_miou = validate(model, val_loader)

        lr = optimizer.param_groups[0]['lr']
        scheduler.step(v_miou)
        elapsed = str(datetime.timedelta(seconds=int(time.time() - t0)))

        print(f"Epoch {epoch}/{EPOCHS} [{elapsed}] "
              f"LR: {lr:.2e} | Train: {t_loss:.4f} | "
              f"Val: {v_loss:.4f} | FG mIoU: {v_miou:.2f}%")

        log_history.append({
            'epoch': epoch, 'lr': lr,
            'train_loss': t_loss, 'val_loss': v_loss, 'val_miou': v_miou,
        })
        pd.DataFrame(log_history).to_csv(
            os.path.join(RESULTS_DIR, "training_log.csv"), index=False)

        if v_miou > best_miou:
            best_miou = v_miou
            torch.save(model.state_dict(),
                       os.path.join(CKPT_DIR, "best_model.pth"))
            print(f"  * Best model saved (mIoU: {v_miou:.2f}%)")

        if epoch % 10 == 0:
            torch.save(model.state_dict(),
                       os.path.join(CKPT_DIR, f"epoch_{epoch}.pth"))

    torch.save(model.state_dict(), os.path.join(CKPT_DIR, "final_model.pth"))
    print(f"\nTraining complete. Best FG mIoU: {best_miou:.2f}%")


if __name__ == '__main__':
    main()
