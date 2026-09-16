"""
COLLECT_LANDMARKS_FROM_DATASET.PY — Extrai Landmarks das Imagens do Kaggle
===========================================================================
Alternativa rápida ao collect_landmarks.py (webcam ao vivo).
Percorre todas as imagens do dataset de treino, detecta a mão com MediaPipe,
extrai os 21 landmarks normalizados e salva em CSV.

USO:
    python collect_landmarks_from_dataset.py

Isso gera o mesmo landmarks_dataset.csv que o coletor de webcam gera.
Depois é só rodar: python train_landmarks.py
"""

import cv2
import csv
import os
import numpy as np
import mediapipe as mp

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = str(PROJECT_ROOT / "dataset" / "train")
OUTPUT_CSV = str(PROJECT_ROOT / "landmarks_dataset.csv")
MAX_SAMPLES_PER_CLASS = None  # Usar TODAS as imagens (~1.650 por classe, ~34.000 total) para máxima acurácia

# ==========================================
# 2. MEDIAPIPE (modo foto)
# ==========================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.3,  # Limiar menor pois são fotos estáticas
)


def normalize_landmarks(hand_landmarks) -> list[float]:
    """
    Normaliza os 21 landmarks para serem invariantes a:
    - Posição da mão na imagem (translação)
    - Tamanho da mão / distância da câmera (escala)
    
    Método:
    1. Subtrai o ponto do pulso (landmark 0) de todos os pontos
    2. Divide pela distância pulso → base do dedo médio (landmark 9)
    """
    coords = []
    for lm in hand_landmarks.landmark:
        coords.append([lm.x, lm.y, lm.z])
    coords = np.array(coords)  # shape: (21, 3)

    # Translação: pulso como origem
    wrist = coords[0].copy()
    coords -= wrist

    # Escala: normalizar pela distância pulso → MCP do dedo médio
    palm_size = np.linalg.norm(coords[9])
    if palm_size > 0:
        coords /= palm_size

    return coords.flatten().tolist()  # 63 valores


def get_csv_header() -> list[str]:
    header = []
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.append("label")
    return header


# ==========================================
# 3. PROCESSAMENTO DO DATASET
# ==========================================
def main():
    if not os.path.exists(DATASET_PATH):
        print(f"[ERRO] Pasta '{DATASET_PATH}' não encontrada.")
        print("Certifique-se de ter o dataset extraído em dataset/train/")
        return

    classes = sorted([
        d for d in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, d))
    ])
    
    print(f"[INFO] Classes encontradas ({len(classes)}): {classes}")
    print(f"[INFO] Extraindo landmarks das fotos (amostragem inteligente de até {MAX_SAMPLES_PER_CLASS} por classe)...")
    print(f"[INFO] Isso garante alta diversidade angular em ~2 minutos.\n")

    all_data = []
    total_processed = 0
    total_failed = 0
    class_counts = {}

    for idx, class_name in enumerate(classes, 1):
        class_dir = os.path.join(DATASET_PATH, class_name)
        images = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        # Amostragem uniforme através de todas as fotos para capturar diferentes rotações e pessoas
        if MAX_SAMPLES_PER_CLASS and len(images) > MAX_SAMPLES_PER_CLASS:
            step = len(images) / MAX_SAMPLES_PER_CLASS
            sampled_images = [images[int(i * step)] for i in range(MAX_SAMPLES_PER_CLASS)]
        else:
            sampled_images = images

        class_success = 0

        for img_file in sampled_images:
            img_path = os.path.join(class_dir, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                normalized = normalize_landmarks(hand_landmarks)
                row = normalized + [class_name]
                all_data.append(row)
                class_success += 1
            else:
                total_failed += 1

            total_processed += 1

        class_counts[class_name] = class_success
        pct = (idx / len(classes)) * 100
        print(f"  [{idx:02d}/{len(classes)}] Letra '{class_name}': {class_success} amostras extraídas ({pct:.0f}% concluído)")

    # ==========================================
    # 4. SALVAR CSV
    # ==========================================
    if all_data:
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(get_csv_header())
            writer.writerows(all_data)

        print(f"\n{'=' * 55}")
        print(f"  EXTRAÇÃO FINALIZADA!")
        print(f"  {len(all_data)} amostras salvas em '{OUTPUT_CSV}'")
        print(f"  ({total_failed} imagens sem mão detectada foram ignoradas)")
        print(f"\n  Distribuição por classe:")
        for cls, count in sorted(class_counts.items()):
            print(f"    {cls}: {count} amostras")
        print(f"{'=' * 55}")
        print(f"\nPróximo passo: python train_landmarks.py")
    else:
        print("\n[ERRO] Nenhum landmark foi extraído. Verifique o dataset.")


if __name__ == "__main__":
    main()
