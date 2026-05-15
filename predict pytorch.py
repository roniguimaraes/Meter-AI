
#!/usr/bin/env python3
"""
Predição de ângulo e valor físico para medidores industriais
YOLO -> Crop -> Resize -> CLAHE -> CNN -> Ângulo -> Valor físico

ALINHADO COM TREINO:
- EfficientNetV2-S (timm)
- IMAGE_SIZE = 300x300
- Normalização: (img/255 - 0.5) / 0.5
- Geometry maps iguais ao treino
"""

# =============================================================================
# IMPORTS
# =============================================================================

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import timm

# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

IMAGE_SIZE = (300, 300)

FOLDER_PATH = r"2-6 spot all"

MODEL_PATH = r"models/EF100spot3-6.pt"
YOLO_MODEL_PATH = r"models/YOLO/meterKP n100.pt"

YOLO_OUTPUT_DIR = "output_yolo_visuals/2-6 spot all"
os.makedirs(YOLO_OUTPUT_DIR, exist_ok=True)

METER_ZERO_ANGLE = 49
METER_MAX_ANGLE = 313.0
METER_MIN_VALUE = -10
METER_MAX_VALUE = 10

CLAHE_CLIP = 1.0
CLAHE_GRID = (8, 8)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# GEOMETRIA
# =============================================================================

PIVOT_X = IMAGE_SIZE[1] // 2
PIVOT_Y = IMAGE_SIZE[0] // 2

def create_geometry_maps():
    h, w = IMAGE_SIZE
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dx_map = (xs - PIVOT_X) / w
    dy_map = (ys - PIVOT_Y) / h
    geom = np.stack([dx_map, dy_map], axis=0).astype(np.float32)
    return geom

GEOM_MAPS = create_geometry_maps()

def dxdy_to_meter_angle(dx, dy):
    theta = np.degrees(np.arctan2(dy, dx))
    theta = (theta + 360) % 360
    return (495 - theta) % 360

def angle_to_physical_value(angle_deg):
    span_angle = (METER_MAX_ANGLE - METER_ZERO_ANGLE) % 360
    relative_angle = angle_deg - METER_ZERO_ANGLE
    relative_angle = np.clip(relative_angle, 0, span_angle)
    normalized = relative_angle / span_angle
    return METER_MIN_VALUE + normalized * (METER_MAX_VALUE - METER_MIN_VALUE)

# =============================================================================
# MODEL (EFFNET)
# =============================================================================

class MeterCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "tf_efficientnetv2_s.in21k_ft_in1k",
            pretrained=False,
            num_classes=0,
            global_pool="avg"
        )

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
# LOAD MODELOS
# =============================================================================

def load_model(model_path):
    print(f"📦 Carregando CNN: {model_path}")
    model = MeterCNN().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model

def load_yolo_model(yolo_model_path):
    print(f"📦 Carregando YOLO: {yolo_model_path}")
    return YOLO(yolo_model_path)

# =============================================================================
# YOLO DETECTION
# =============================================================================

def detect_meter(yolo_model, image):

    results = yolo_model(image, conf=0.5, verbose=False)

    if len(results) == 0 or len(results[0].boxes) == 0:
        return None, None

    box = results[0].boxes[0]
    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

    cropped = image[y1:y2, x1:x2]

    return cropped, {'bbox': (x1, y1, x2, y2)}

# =============================================================================
# PREPROCESSAMENTO (ALINHADO COM TREINO)
# =============================================================================

clahe = cv2.createCLAHE(
    clipLimit=CLAHE_CLIP,
    tileGridSize=CLAHE_GRID
)

def preprocess_image(cropped):

    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMAGE_SIZE)
    gray = clahe.apply(gray)

    # NORMALIZAÇÃO CORRETA
    img = gray.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5

    # canais
    img = np.expand_dims(img, axis=0)
    img = np.concatenate([img, GEOM_MAPS], axis=0)

    tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    return tensor

# =============================================================================
# PREDIÇÃO
# =============================================================================

@torch.no_grad()
def predict(model, tensor):

    pred = model(tensor)[0]

    # já está normalizado pelo modelo
    dx = float(pred[0])
    dy = float(pred[1])

    angle = dxdy_to_meter_angle(dx, dy)
    value = angle_to_physical_value(angle)

    return angle, value

# =============================================================================
# VISUALIZAÇÃO
# =============================================================================

def save_visual(image_path, detection_info, value):

    img = cv2.imread(image_path)
    if img is None or detection_info is None:
        return

    x1, y1, x2, y2 = detection_info['bbox']
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    label = f"{value:.3f} / {METER_MAX_VALUE}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.2
    thickness = 3

    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    y_text = max(0, y1 - th - 12)

    cv2.rectangle(
        img,
        (x1, y_text),
        (x1 + tw + 10, y_text + th + 10),
        (0, 255, 0),
        -1
    )

    cv2.putText(
        img,
        label,
        (x1 + 5, y_text + th + 5),
        font,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA
    )

    out_path = os.path.join(YOLO_OUTPUT_DIR, Path(image_path).name)
    cv2.imwrite(out_path, img)

# =============================================================================
# PROCESSAMENTO
# =============================================================================

def process_folder(model, yolo_model, folder_path):

    files = sorted([
        f for f in os.listdir(folder_path)
        if Path(f).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    ])

    results = []

    for fname in files:

        img_path = os.path.join(folder_path, fname)
        img = cv2.imread(img_path)

        if img is None:
            continue

        cropped, info = detect_meter(yolo_model, img)

        if cropped is None:
            print(f"⚠️ Nenhum medidor detectado: {fname}")
            continue

        tensor = preprocess_image(cropped)
        angle, value = predict(model, tensor)

        save_visual(img_path, info, value)

        results.append({
            "image_name": fname,
            "predicted_angle_deg": round(angle, 3),
            "predicted_value": round(value, 3)
        })

        print(f"{fname} | Ângulo: {angle:.3f}° | Valor: {value:.3f}")

    return results

# =============================================================================
# MAIN
# =============================================================================

def main():

    model = load_model(MODEL_PATH)
    yolo_model = load_yolo_model(YOLO_MODEL_PATH)

    print("⚡ Warm-up...")
    dummy_tf = torch.zeros((1, 3, 300, 300)).to(DEVICE)
    model(dummy_tf)
    dummy_img = np.zeros((300, 300, 3), dtype=np.uint8)
    yolo_model(dummy_img, verbose=False)
    print("✅ Warm-up concluído\n")

    results = process_folder(model, yolo_model, FOLDER_PATH)

    df = pd.DataFrame(results)

    out_csv = os.path.join(
        FOLDER_PATH,
        f"predictions_{Path(MODEL_PATH).stem}.csv"
    )

    df.to_csv(out_csv, index=False)

    print(f"\n💾 Resultados salvos em: {out_csv}")
    print("✅ PREDIÇÃO CONCLUÍDA")


if __name__ == "__main__":
    main()