"""
COLLECT_LANDMARKS.PY — Coleta de Landmarks via Webcam ao Vivo
=============================================================
Este script abre a webcam e guia você para fazer cada letra de LIBRAS.
Ele captura os 21 pontos (x, y, z) da mão via MediaPipe, normaliza
as coordenadas e salva tudo em um CSV para treinar o classificador.

USO:
    python collect_landmarks.py

CONTROLES:
    - ESPAÇO: Começar/Pausar a gravação da letra atual
    - N: Próxima letra
    - P: Letra anterior
    - Q: Encerrar e salvar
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
OUTPUT_CSV = str(PROJECT_ROOT / "landmarks_dataset.csv")
LETTERS = ["A", "B", "C", "D", "E", "F", "G", "I", "K", "L", "M",
           "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y"]

SAMPLES_PER_LETTER = 200  # Meta de amostras por letra

# ==========================================
# 2. MEDIAPIPE
# ==========================================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)


def normalize_landmarks(hand_landmarks) -> list[float]:
    """
    Normaliza os 21 landmarks para serem invariantes a:
    - Posição da mão na tela (translação)
    - Distância da mão até a câmera (escala)
    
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
    """Gera o cabeçalho do CSV: x0, y0, z0, x1, y1, z1, ..., x20, y20, z20, label"""
    header = []
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.append("label")
    return header


# ==========================================
# 3. LOOP PRINCIPAL DE COLETA
# ==========================================
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERRO] Não foi possível abrir a webcam.")
        return

    # Carregar dados existentes se o CSV já existir
    existing_data = []
    existing_counts = {letter: 0 for letter in LETTERS}
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, "r") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for row in reader:
                existing_data.append(row)
                label = row[-1]
                if label in existing_counts:
                    existing_counts[label] += 1
        print(f"[INFO] CSV existente carregado com {len(existing_data)} amostras.")

    current_idx = 0
    recording = False
    collected_data = list(existing_data)  # Continuar de onde parou
    counts = dict(existing_counts)

    print("\n" + "=" * 55)
    print("   COLETOR DE LANDMARKS — LIBRAS")
    print("   ESPAÇO = Gravar/Pausar | N = Próxima | P = Anterior | Q = Sair")
    print("=" * 55 + "\n")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        current_letter = LETTERS[current_idx]
        count = counts.get(current_letter, 0)

        # Desenhar a mão se detectada
        hand_detected = False
        if results.multi_hand_landmarks:
            hand_detected = True
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Se estiver gravando, salvar os landmarks
                if recording and count < SAMPLES_PER_LETTER:
                    normalized = normalize_landmarks(hand_landmarks)
                    row = normalized + [current_letter]
                    collected_data.append(row)
                    counts[current_letter] = counts.get(current_letter, 0) + 1
                    count = counts[current_letter]

        # ---- UI na tela ----
        # Fundo do painel superior
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 110), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Letra atual
        cv2.putText(frame, f"Letra: {current_letter}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 210, 255), 3)

        # Contador
        color = (0, 255, 157) if count >= SAMPLES_PER_LETTER else (255, 255, 255)
        cv2.putText(frame, f"{count}/{SAMPLES_PER_LETTER}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # Status de gravação
        if recording:
            cv2.circle(frame, (w - 40, 40), 15, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (w - 100, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "PAUSADO", (w - 160, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)

        # Status da mão
        if not hand_detected:
            cv2.putText(frame, "Mostre a mao para a camera", (w // 2 - 220, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

        # Barra de progresso
        progress = min(1.0, count / SAMPLES_PER_LETTER)
        bar_w = w - 40
        cv2.rectangle(frame, (20, h - 15), (20 + bar_w, h - 5), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, h - 15), (20 + int(bar_w * progress), h - 5), (0, 255, 157), -1)

        # Progresso geral (quantas letras concluídas)
        completed = sum(1 for l in LETTERS if counts.get(l, 0) >= SAMPLES_PER_LETTER)
        cv2.putText(frame, f"Letras completas: {completed}/{len(LETTERS)}", (w - 350, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

        cv2.imshow("Coletor de Landmarks - LIBRAS", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):  # Espaço = toggle gravação
            recording = not recording
            state = "GRAVANDO" if recording else "PAUSADO"
            print(f"[{state}] Letra '{current_letter}' — {count} amostras")
        elif key == ord("n"):  # Próxima letra
            recording = False
            current_idx = min(current_idx + 1, len(LETTERS) - 1)
            print(f"[PRÓXIMA] Agora coletando: '{LETTERS[current_idx]}'")
        elif key == ord("p"):  # Letra anterior
            recording = False
            current_idx = max(current_idx - 1, 0)
            print(f"[ANTERIOR] Agora coletando: '{LETTERS[current_idx]}'")

    # ==========================================
    # 4. SALVAR CSV
    # ==========================================
    cap.release()
    cv2.destroyAllWindows()

    if collected_data:
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(get_csv_header())
            writer.writerows(collected_data)

        total = len(collected_data)
        print(f"\n{'=' * 55}")
        print(f"  COLETA FINALIZADA!")
        print(f"  {total} amostras salvas em '{OUTPUT_CSV}'")
        print(f"  Distribuição por letra:")
        for letter in LETTERS:
            c = counts.get(letter, 0)
            status = "✓" if c >= SAMPLES_PER_LETTER else "✗"
            print(f"    {status} {letter}: {c} amostras")
        print(f"{'=' * 55}")
        print(f"\nPróximo passo: python train_landmarks.py")
    else:
        print("\n[AVISO] Nenhuma amostra coletada.")


if __name__ == "__main__":
    main()
