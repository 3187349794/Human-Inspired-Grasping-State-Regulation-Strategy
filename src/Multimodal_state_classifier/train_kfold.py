"""
Train the Multimodal State Classifier using 5-fold stratified cross-validation.

The model with the highest weighted F1-score across folds is selected for
subsequent closed-loop inference (Section IV of the paper).

Training features:
  - Automatic class-balanced loss weights
  - Label smoothing (0.2)
  - Strong data augmentation (ColorJitter, GaussianBlur, RandomErasing)
  - Gradient clipping (max_norm=1.0)
  - Mixed-precision training (AMP)
  - ReduceLROnPlateau scheduler
  - Early stopping (patience=12)
"""

import os
import gc
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.amp
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix
from tqdm import tqdm
from multiprocessing import freeze_support

from model import MultimodalStateClassifier

# === Configuration ===
BASE_DIR = r'D:\Desktop\src\Multimodal_state_classifier'
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results_kfold')
LOG_FILE = os.path.join(RESULT_DIR, 'training_log.csv')

os.makedirs(RESULT_DIR, exist_ok=True)

K_FOLDS = 5
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3
EPOCHS = 50
NUM_WORKERS = 4
PATIENCE = 12
LABEL_SMOOTHING = 0.2

torch.set_float32_matmul_precision('medium')


# ---------------------------------------------------------------------------
# Dataset: loads pre-packed .npy arrays into RAM
# ---------------------------------------------------------------------------
class GraspDataset(Dataset):
    def __init__(self, data_dir, train_mode=True):
        raw_images = np.load(os.path.join(data_dir, 'X_train_images.npy'))
        raw_priors = np.load(os.path.join(data_dir, 'X_train_priors.npy'))
        raw_labels = np.load(os.path.join(data_dir, 'y_train.npy'))

        # (N, 5, H, W, 3) -> (N, 5, 3, H, W), normalized to [0, 1]
        self.images = torch.from_numpy(raw_images).permute(0, 1, 4, 2, 3).float().div(255.0)
        self.priors = torch.from_numpy(raw_priors).float()
        self.labels = torch.from_numpy(raw_labels).long()

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        if train_mode:
            self.aug = T.Compose([
                T.RandomCrop(224),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
                T.RandomApply([T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0))], p=0.2),
                T.RandomErasing(p=0.1, scale=(0.02, 0.15)),
            ])
        else:
            self.aug = T.CenterCrop(224)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        imgs = self.images[idx]
        imgs = (imgs - self.mean) / self.std
        imgs = self.aug(imgs)

        return {
            'vision': imgs[0],
            'l_pre': imgs[1], 'l_post': imgs[2],
            'r_pre': imgs[3], 'r_post': imgs[4],
            'prior': self.priors[idx],
            'label': self.labels[idx],
        }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_kfold():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Train] Loading data...")
    train_dataset = GraspDataset(DATA_DIR, train_mode=True)
    val_dataset = GraspDataset(DATA_DIR, train_mode=False)

    all_indices = np.arange(len(train_dataset))
    all_labels = train_dataset.labels.numpy()

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)

    # Initialize log
    headers = ['fold', 'epoch', 'train_loss', 'val_loss', 'val_acc',
               'f1_macro', 'recall_hold', 'lr']
    with open(LOG_FILE, 'w', newline='') as f:
        csv.writer(f).writerow(headers)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_indices, all_labels)):
        print(f"\n{'='*50}")
        print(f"Fold {fold+1}/{K_FOLDS} | Train: {len(train_idx)} | Val: {len(val_idx)}")

        # Compute class-balanced weights: total / (num_classes * count_per_class)
        train_labels = all_labels[train_idx]
        n = len(train_labels)
        counts = [max(np.sum(train_labels == c), 1) for c in range(3)]
        weights = torch.tensor([n / (3 * c) for c in counts], dtype=torch.float).to(device)
        print(f"  Class weights: {weights.cpu().numpy()}")

        train_loader = DataLoader(Subset(train_dataset, train_idx),
                                  batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=NUM_WORKERS)
        val_loader = DataLoader(Subset(val_dataset, val_idx),
                                batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=NUM_WORKERS)

        model = MultimodalStateClassifier(
            use_vision=True, use_tactile=True, use_prior=True
        ).to(device)

        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=4)
        scaler = torch.amp.GradScaler('cuda')

        best_f1 = 0.0
        early_stop_cnt = 0

        for epoch in range(EPOCHS):
            # --- Train ---
            model.train()
            train_loss_sum = 0.0

            for batch in tqdm(train_loader, desc=f"F{fold+1} E{epoch+1} Train",
                              leave=False, ncols=80):
                b_vis = batch['vision'].to(device)
                b_lp = batch['l_pre'].to(device)
                b_la = batch['l_post'].to(device)
                b_rp = batch['r_pre'].to(device)
                b_ra = batch['r_post'].to(device)
                b_pri = batch['prior'].to(device)
                b_lbl = batch['label'].to(device)

                optimizer.zero_grad()
                with torch.amp.autocast('cuda'):
                    out = model(b_vis, b_lp, b_la, b_rp, b_ra, b_pri)
                    loss = criterion(out, b_lbl)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                train_loss_sum += loss.item()

            # --- Validate ---
            model.eval()
            val_loss_sum = 0.0
            all_preds, all_gt = [], []

            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"F{fold+1} E{epoch+1} Val",
                                  leave=False, ncols=80):
                    b_vis = batch['vision'].to(device)
                    b_lp = batch['l_pre'].to(device)
                    b_la = batch['l_post'].to(device)
                    b_rp = batch['r_pre'].to(device)
                    b_ra = batch['r_post'].to(device)
                    b_pri = batch['prior'].to(device)
                    b_lbl = batch['label'].to(device)

                    with torch.amp.autocast('cuda'):
                        out = model(b_vis, b_lp, b_la, b_rp, b_ra, b_pri)
                        loss = criterion(out, b_lbl)

                    val_loss_sum += loss.item()
                    all_preds.extend(out.argmax(1).cpu().numpy())
                    all_gt.extend(b_lbl.cpu().numpy())

            avg_t_loss = train_loss_sum / len(train_loader)
            avg_v_loss = val_loss_sum / len(val_loader)
            f1 = f1_score(all_gt, all_preds, average='macro')
            acc = np.mean(np.array(all_preds) == np.array(all_gt)) * 100

            cm = confusion_matrix(all_gt, all_preds, labels=[0, 1, 2])
            recall_hold = cm[1, 1] / (cm[1, :].sum() + 1e-6)

            lr = optimizer.param_groups[0]['lr']
            scheduler.step(avg_v_loss)

            print(f"  E{epoch+1}: TL={avg_t_loss:.3f} VL={avg_v_loss:.3f} "
                  f"Acc={acc:.1f}% F1={f1:.3f} Hold_R={recall_hold:.2f}")

            with open(LOG_FILE, 'a', newline='') as f:
                csv.writer(f).writerow([fold+1, epoch+1, avg_t_loss,
                                        avg_v_loss, acc, f1, recall_hold, lr])

            # Save best model by F1 score
            if f1 > best_f1:
                best_f1 = f1
                torch.save(model.state_dict(),
                           os.path.join(RESULT_DIR, f"fold_{fold+1}_best.pth"))
                early_stop_cnt = 0
            else:
                early_stop_cnt += 1

            if early_stop_cnt >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        fold_results.append({'fold': fold+1, 'best_f1': best_f1})
        print(f"  Fold {fold+1} done. Best F1: {best_f1:.3f}")

        del model, optimizer, scaler
        torch.cuda.empty_cache()
        gc.collect()

    # Summary
    f1_scores = [r['best_f1'] for r in fold_results]
    print(f"\n{'='*50}")
    print(f"K-Fold complete ({K_FOLDS} folds)")
    print(f"  Avg F1: {np.mean(f1_scores):.3f} (+/- {np.std(f1_scores):.3f})")
    print(f"  Models saved to: {RESULT_DIR}")


if __name__ == '__main__':
    freeze_support()
    train_kfold()
