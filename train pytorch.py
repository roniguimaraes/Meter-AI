#!/usr/bin/env python3

# =============================================================================
# IMPORTS
# =============================================================================

import os
import cv2
import time
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from augmentations import apply_augmentations

# =============================================================================
# OTIMIZAÇÕES
# =============================================================================

torch.backends.cudnn.benchmark = True

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================

ROOT_DIR = "dataset"

TRAIN_METERS = ["2-6 generated", #"2-21 generated", "GT4 generated", 
                "3-6 spot generated", #"LNG 15 generated", "LNG 16 generated", 
                #"LNG atsu generated", "LNG 33 generated","LNG_ondo generated",
                ]
VAL_METERS   = ["3-6 spot real", #"2-21 real", "GT4 real", "LNG atsu real",
                "2-6 spot real", #"LNG real", "LNG ondo real"
                ]

LABELS_FILE = "labels.csv"

IMAGE_SIZE = (300, 300)
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-5

MODEL_LOAD = "models/EF303complete.pt"
MODEL_OUT  = "models/EF100spot3-6.pt"

SAVE_CRITERION = "val_max"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", "GPU" if torch.cuda.is_available() else "CPU")

PIVOT_X = IMAGE_SIZE[1] // 2
PIVOT_Y = IMAGE_SIZE[0] // 2

# =============================================================================
# PREPROCESS CONFIG
# =============================================================================

PREPROCESS_CONFIG = {
    'enabled': True,
    'clahe': {
        'clip_limit': 1.0,
        'grid_size': (8, 8)
    }
}

# =============================================================================
# GEOMETRIA
# =============================================================================

def angle_to_dxdy(angle_deg):
    theta = (495 - angle_deg) % 360
    theta_rad = np.deg2rad(theta)
    return np.array([np.cos(theta_rad), np.sin(theta_rad)], dtype=np.float32)

def dxdy_to_angle(dx, dy):
    theta = np.rad2deg(np.arctan2(dy, dx))
    theta = (theta + 360) % 360
    return (495 - theta) % 360

# =============================================================================
# PREPROCESS
# =============================================================================

def preprocess_gray_image(img):
    if not PREPROCESS_CONFIG['enabled']:
        return img

    clahe = cv2.createCLAHE(
        clipLimit=PREPROCESS_CONFIG['clahe']['clip_limit'],
        tileGridSize=PREPROCESS_CONFIG['clahe']['grid_size']
    )

    return clahe.apply(img)

# =============================================================================
# GEOMETRY MAPS
# =============================================================================

def create_geometry_maps():
    h, w = IMAGE_SIZE
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dx_map = (xs - PIVOT_X) / w
    dy_map = (ys - PIVOT_Y) / h
    geom = np.stack([dx_map, dy_map], axis=0).astype(np.float32)
    return geom

GEOM_MAPS = create_geometry_maps()

# =============================================================================
# DATASET
# =============================================================================

class MeterDataset(Dataset):

    def __init__(self, root_dir, meter_list, augment=False):
        self.root_dir = root_dir
        self.meter_list = meter_list
        self.augment = augment
        self.samples = []

        for meter_name in meter_list:
            meter_path = os.path.join(root_dir, meter_name)
            labels_path = os.path.join(meter_path, LABELS_FILE)

            if not os.path.exists(labels_path):
                raise RuntimeError(f"Labels não encontrado: {labels_path}")

            labels_df = pd.read_csv(labels_path)

            for _, row in labels_df.iterrows():
                self.samples.append({
                    "img_path": os.path.join(meter_path, row["image_name"]),
                    "angle": row["angle"]
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample["img_path"]
        angle = sample["angle"]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise RuntimeError(f"Imagem não encontrada: {img_path}")

        img = cv2.resize(img, IMAGE_SIZE)
        img = preprocess_gray_image(img)
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5

        img = np.expand_dims(img, axis=0)
        img = np.concatenate([img, GEOM_MAPS], axis=0)

        if self.augment:
            img = apply_augmentations(img)

        label = angle_to_dxdy(angle)

        return torch.tensor(img, dtype=torch.float32), \
               torch.tensor(label, dtype=torch.float32), \
               os.path.basename(img_path)

# =============================================================================
# MODEL
# =============================================================================

class MeterCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # EfficientNetV2-S 21k ft 1k
        self.backbone = timm.create_model(
            "tf_efficientnetv2_s.in21k_ft_in1k",
            pretrained=True,
            num_classes=0,   # remove classifier
            global_pool="avg"
        )

        # saída = 1280 features
        self.head = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 64),
            nn.ReLU(),

            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        x = nn.functional.normalize(x, dim=1)
        return x

# =============================================================================
# LOSS
# =============================================================================

def angular_loss(y_true, y_pred):
    y_true = nn.functional.normalize(y_true, dim=1)
    y_pred = nn.functional.normalize(y_pred, dim=1)

    dot = torch.sum(y_true * y_pred, dim=1)
    dot = torch.clamp(dot, -1.0 + 1e-6, 1.0 - 1e-6)

    angle_error = torch.acos(dot)
    return torch.mean(angle_error)

# =============================================================================
# MÉTRICA
# =============================================================================

def angular_error_per_sample(y_true, y_pred, deg_per_unit=2.7):
    y_true = nn.functional.normalize(y_true, dim=1)
    y_pred = nn.functional.normalize(y_pred, dim=1)

    dot = torch.sum(y_true * y_pred, dim=1)
    dot = torch.clamp(dot, -1.0 + 1e-6, 1.0 - 1e-6)

    angle_rad = torch.acos(dot)
    angle_deg = angle_rad * (180.0 / np.pi)

    return angle_deg / deg_per_unit

# =============================================================================
# TRAIN
# =============================================================================

def main():

    train_dataset = MeterDataset(ROOT_DIR, TRAIN_METERS, augment=True)
    train_eval_dataset = MeterDataset(ROOT_DIR, TRAIN_METERS, augment=False)
    val_dataset = MeterDataset(ROOT_DIR, VAL_METERS, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True
    )

    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True
    )

    model = MeterCNN().to(DEVICE)

    if os.path.exists(MODEL_LOAD):
        model.load_state_dict(torch.load(MODEL_LOAD, map_location=DEVICE))
        print("✅ Pesos carregados com sucesso.")
    else:
        print("⚠️ Nenhum modelo anterior encontrado. Treinando do zero.")
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_val_metric = float("inf")
    best_epoch = -1

    try:
        for epoch in range(EPOCHS):

            start_time = time.perf_counter()
            model.train()

            for X_batch, y_batch, _ in train_loader:

                X_batch = X_batch.to(DEVICE, non_blocking=True)
                y_batch = y_batch.to(DEVICE, non_blocking=True)

                optimizer.zero_grad()

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    preds = model(X_batch)
                    loss = angular_loss(y_batch, preds)

                scaler.scale(loss).backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                scaler.step(optimizer)
                scaler.update()

            scheduler.step()

            # =========================
            # TRAIN MÉTRICA REAL
            # =========================

            model.eval()
            train_preds = []
            train_true  = []

            with torch.no_grad():
                for X_batch, y_batch, _ in train_eval_loader:
                    X_batch = X_batch.to(DEVICE, non_blocking=True)
                    preds = model(X_batch)
                    train_preds.append(preds.cpu())
                    train_true.append(y_batch)

            train_preds = torch.cat(train_preds)
            train_true  = torch.cat(train_true)

            train_errors = angular_error_per_sample(train_true, train_preds).numpy()
            train_mean = np.mean(train_errors)
            train_max  = np.max(train_errors)

            # =========================
            # VAL MÉTRICA REAL
            # =========================

            val_preds = []
            val_true = []
            val_names = []

            with torch.no_grad():
                for X_batch, y_batch, names in val_loader:
                    X_batch = X_batch.to(DEVICE)
                    preds = model(X_batch)
                    val_preds.append(preds.cpu())
                    val_true.append(y_batch)
                    val_names.extend(names)

            val_preds = torch.cat(val_preds)
            val_true = torch.cat(val_true)

            val_errors = angular_error_per_sample(val_true, val_preds).numpy()

            val_mean = np.mean(val_errors)
            val_max  = np.max(val_errors)

            epoch_time = time.perf_counter() - start_time

            print(
                f"Epoch {epoch+1:03d} | "
                f"Train {train_mean:.4f} | "
                f"ValMean {val_mean:.4f} | "
                f"Max {val_max:.4f} | "
                f"Time {epoch_time:.2f}s"
            )

            current_metric = val_mean if SAVE_CRITERION == "val_mean" else val_max
            metric_name = "Mean" if SAVE_CRITERION == "val_mean" else "Max"

            if current_metric < best_val_metric:
                best_val_metric = current_metric
                best_epoch = epoch + 1
                torch.save(model.state_dict(), MODEL_OUT)

                print(
                    f"  ↳ ✅ Novo MELHOR modelo salvo "
                    f"(época {best_epoch}, {metric_name}={best_val_metric:.4f})"
                )
                    # ===== TOP 5 MAIORES ERROS =====
                # ===== TOP 5 MAIORES ERROS =====
                worst_indices = np.argsort(val_errors)[-5:][::-1]

                print("\n🔥 Top 5 maiores erros na VAL:")
                for idx in worst_indices:
                    dx_t, dy_t = val_true[idx]
                    dx_p, dy_p = val_preds[idx]

                    true_angle = dxdy_to_angle(dx_t.item(), dy_t.item())
                    pred_angle = dxdy_to_angle(dx_p.item(), dy_p.item())

                    print(
                        f"{val_names[idx]} | "
                        f"Erro: {val_errors[idx]:.4f} | "
                        f"Pred: {pred_angle:.2f}° | "
                        f"Real: {true_angle:.2f}°"
                    )
                print()

    except KeyboardInterrupt:
        print("\n⛔ Treino interrompido manualmente.")

    metric_name = "Mean" if SAVE_CRITERION == "val_mean" else "Max"
    print("\nTreino finalizado.")
    print(f"🏆 Melhor modelo: época {best_epoch}, {metric_name}={best_val_metric:.4f}")


if __name__ == "__main__":
    main()
