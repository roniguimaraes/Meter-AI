import cv2
from pathlib import Path
from ultralytics import YOLO

# =========== CONFIGURAÇÕES ===========
MODEL_PATH = 'models/YOLO/meterKP n100.pt'       # Caminho para o modelo YOLO
INPUT_DIR = 'crop'         # Pasta de entrada com imagens
OUTPUT_DIR = 'after crop'              # Pasta de saída para os recortes
CONFIDENCE_THRESHOLD = 0.6             # Limite de confiança (0.0 a 1.0)
# =====================================

def main():
    # Criar pasta de saída se não existir
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Carregar modelo
    model = YOLO(MODEL_PATH)
    
    # Processar imagens
    image_extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(Path(INPUT_DIR).glob(ext))
    
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        results = model.predict(img, conf=CONFIDENCE_THRESHOLD)
        
        # Para cada detecção
        for i, r in enumerate(results):
            boxes = r.boxes
            
            if len(boxes) == 0:
                continue
            
            # Selecionar o box com maior confiança
            confidences = boxes.conf.cpu().numpy()
            best_idx = confidences.argmax()
            
            # Obter coordenadas do melhor box
            x1, y1, x2, y2 = map(int, boxes.xyxy[best_idx])
            crop = img[y1:y2, x1:x2]
            
            # Definir nome do arquivo
            output_path = output_dir / f"{img_path.stem}{img_path.suffix}"
            
            cv2.imwrite(str(output_path), crop)
            print(f"Salvo: {output_path} (confiança: {confidences[best_idx]:.3f})")

if __name__ == "__main__":
    main()
