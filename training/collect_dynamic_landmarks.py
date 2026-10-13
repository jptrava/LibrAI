"""
COLLECT_DYNAMIC_LANDMARKS.PY — Coleta de Sequências Temporais para Letras Dinâmicas
====================================================================================
Coleta sequências de landmarks (janelas de N frames) para letras que exigem movimento:
  - H: Desliza horizontalmente (parecido com U)
  - J: Arco descendente (parecido com I)
  - Z: Traça a letra Z no ar

Para cada gesto, grava uma sequência de 15 frames (~0.5s a 30fps),
calcula features de trajetória (velocidade, direção, curvatura) e salva em CSV.

USO:
    python collect_dynamic_landmarks.py

CONTROLES:
    - ESPAÇO: Começar/Parar gravação de uma sequência
    - N: Próxima letra
    - P: Letra anterior
    - Q: Encerrar e salvar
"""

import cv2
import csv
import os
import numpy as np
import mediapipe as mp
from pathlib import Path

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_CSV = str(PROJECT_ROOT / "dynamic_landmarks_dataset.csv")

DYNAMIC_LETTERS = ["H", "J", "K", "X", "Z"]
SEQUENCE_LENGTH = 15          # Frames por sequência (~0.5s a 30fps)
SAMPLES_PER_LETTER = 150      # Meta de sequências por letra
KEY_LANDMARKS = [0, 4, 8, 12, 16, 20]  # Pulso + pontas dos dedos (para trajetória)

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


def normalize_landmarks(hand_landmarks) -> np.ndarray:
    """Normaliza landmarks: pulso como origem, escala pela palma."""
    coords = []
    for lm in hand_landmarks.landmark:
        coords.append([lm.x, lm.y, lm.z])
    coords = np.array(coords)  # (21, 3)

    coords -= coords[0].copy()
    palm_size = np.linalg.norm(coords[9])
    if palm_size > 0:
        coords /= palm_size

    return coords


def extract_trajectory_features(sequence: list[np.ndarray]) -> list[float]:
    """
    Extrai features de trajetória de uma sequência de landmarks normalizados.
    
    Features extraídas:
    1. Pose estática média (63 features): média dos landmarks ao longo da sequência
    2. Velocidades dos key landmarks (6 pontos × 3 coords = 18 features): média do delta entre frames
    3. Direção dominante do indicador (3 features): vetor de deslocamento total do landmark 8
    4. Magnitude total de deslocamento por key landmark (6 features)
    5. Curvatura da trajetória do indicador (1 feature): razão entre distância total e deslocamento
    6. Variância posicional dos key landmarks (6 features): quanta "movimentação" cada ponta teve
    
    Total: 63 + 18 + 3 + 6 + 1 + 6 = 97 features
    """
    seq = np.array(sequence)  # (N, 21, 3)
    N = len(seq)
    
    features = []
    
    # 1. Pose média (63 features)
    mean_pose = seq.mean(axis=0).flatten()
    features.extend(mean_pose.tolist())
    
    # 2. Velocidade média dos key landmarks (18 features)
    for kl in KEY_LANDMARKS:
        if N > 1:
            deltas = np.diff(seq[:, kl, :], axis=0)  # (N-1, 3)
            mean_vel = deltas.mean(axis=0)
        else:
            mean_vel = np.zeros(3)
        features.extend(mean_vel.tolist())
    
    # 3. Direção dominante do indicador (landmark 8) (3 features)
    if N > 1:
        total_displacement = seq[-1, 8, :] - seq[0, 8, :]
    else:
        total_displacement = np.zeros(3)
    features.extend(total_displacement.tolist())
    
    # 4. Magnitude total de deslocamento por key landmark (6 features)
    for kl in KEY_LANDMARKS:
        if N > 1:
            total_dist = np.sum(np.linalg.norm(np.diff(seq[:, kl, :], axis=0), axis=1))
        else:
            total_dist = 0.0
        features.append(total_dist)
    
    # 5. Curvatura do indicador (1 feature)
    if N > 1:
        path_length = np.sum(np.linalg.norm(np.diff(seq[:, 8, :], axis=0), axis=1))
        direct_dist = np.linalg.norm(seq[-1, 8, :] - seq[0, 8, :])
        curvature = path_length / (direct_dist + 1e-8)
    else:
        curvature = 1.0
    features.append(curvature)
    
    # 6. Variância posicional dos key landmarks (6 features)
    for kl in KEY_LANDMARKS:
        variance = np.var(seq[:, kl, :])
        features.append(variance)
    
    return features


def get_csv_header() -> list[str]:
    """Gera o cabeçalho do CSV para features dinâmicas."""
    header = []
    
    # 1. Pose média (63)
    for i in range(21):
        header.extend([f"mean_x{i}", f"mean_y{i}", f"mean_z{i}"])
    
    # 2. Velocidade média dos key landmarks (18)
    for kl in KEY_LANDMARKS:
        header.extend([f"vel_x{kl}", f"vel_y{kl}", f"vel_z{kl}"])
    
    # 3. Direção dominante do indicador (3)
    header.extend(["dir_x8", "dir_y8", "dir_z8"])
    
    # 4. Magnitude de deslocamento (6)
    for kl in KEY_LANDMARKS:
        header.append(f"mag_{kl}")
    
    # 5. Curvatura (1)
    header.append("curvature_8")
    
    # 6. Variância posicional (6)
    for kl in KEY_LANDMARKS:
        header.append(f"var_{kl}")
    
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

    # Carregar dados existentes
    existing_data = []
    existing_counts = {letter: 0 for letter in DYNAMIC_LETTERS}
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, "r") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for row in reader:
                existing_data.append(row)
                label = row[-1]
                if label in existing_counts:
                    existing_counts[label] += 1
        print(f"[INFO] CSV existente carregado com {len(existing_data)} sequências.")

    current_idx = 0
    recording = False
    current_sequence = []  # Buffer de frames da sequência atual
    collected_data = list(existing_data)
    counts = dict(existing_counts)

    print("\n" + "=" * 60)
    print("   COLETOR DE GESTOS DINÂMICOS — LIBRAS")
    print("   Letras: H, J, Z (requerem movimento)")
    print(f"   Sequências de {SEQUENCE_LENGTH} frames cada")
    print("   ESPAÇO = Iniciar Gesto | N = Próxima | P = Anterior | Q = Sair")
    print("=" * 60 + "\n")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        current_letter = DYNAMIC_LETTERS[current_idx]
        count = counts.get(current_letter, 0)

        hand_detected = False
        if results.multi_hand_landmarks:
            hand_detected = True
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Se gravando, acumular frames na sequência
            if recording:
                normalized = normalize_landmarks(hand_landmarks)
                current_sequence.append(normalized)

                # Sequência completa!
                if len(current_sequence) >= SEQUENCE_LENGTH:
                    features = extract_trajectory_features(current_sequence)
                    row = [str(f) for f in features] + [current_letter]
                    collected_data.append(row)
                    counts[current_letter] = counts.get(current_letter, 0) + 1
                    count = counts[current_letter]
                    current_sequence = []
                    recording = False
                    print(f"  [✓] Sequência #{count} de '{current_letter}' gravada!")

        # ---- UI na tela ----
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 130), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Letra atual
        cv2.putText(frame, f"Letra: {current_letter} (DINAMICA)", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 210, 255), 3)

        # Instruções por letra
        instructions = {
            "H": "Mao em U, deslize para a DIREITA ->",
            "J": "Mao em I, faca arco para BAIXO em J",
            "K": "Dedos em V c/ polegar no meio, impulso p/ CIMA",
            "X": "Indicador em gancho, puxe para TRAS",
            "Z": "Indicador apontando, trace Z no ar"
        }
        cv2.putText(frame, instructions.get(current_letter, ""), (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Contador
        color = (0, 255, 157) if count >= SAMPLES_PER_LETTER else (255, 255, 255)
        cv2.putText(frame, f"{count}/{SAMPLES_PER_LETTER}", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # Status de gravação
        if recording:
            progress = len(current_sequence) / SEQUENCE_LENGTH
            cv2.circle(frame, (w - 40, 40), 15, (0, 0, 255), -1)
            cv2.putText(frame, f"REC {len(current_sequence)}/{SEQUENCE_LENGTH}", (w - 200, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            # Barra de progresso da sequência
            bar_w = 200
            cv2.rectangle(frame, (w - 220, 70), (w - 20, 85), (50, 50, 50), -1)
            cv2.rectangle(frame, (w - 220, 70), (w - 220 + int(bar_w * progress), 85), (0, 0, 255), -1)
        else:
            cv2.putText(frame, "PRONTO (ESPACO p/ iniciar)", (w - 350, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)

        # Status da mão
        if not hand_detected:
            cv2.putText(frame, "Mostre a mao para a camera", (w // 2 - 220, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

        # Barra de progresso geral
        progress = min(1.0, count / SAMPLES_PER_LETTER)
        bar_w = w - 40
        cv2.rectangle(frame, (20, h - 15), (20 + bar_w, h - 5), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, h - 15), (20 + int(bar_w * progress), h - 5), (0, 255, 157), -1)

        # Letras concluídas
        completed = sum(1 for l in DYNAMIC_LETTERS if counts.get(l, 0) >= SAMPLES_PER_LETTER)
        cv2.putText(frame, f"Letras completas: {completed}/{len(DYNAMIC_LETTERS)}", (w - 350, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

        cv2.imshow("Coletor Dinamico - LIBRAS", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            if not recording and hand_detected:
                recording = True
                current_sequence = []
                print(f"[REC] Gravando gesto '{current_letter}'... faça o movimento!")
            elif recording:
                recording = False
                current_sequence = []
                print(f"[CANCELADO] Gravação cancelada.")
        elif key == ord("n"):
            recording = False
            current_sequence = []
            current_idx = min(current_idx + 1, len(DYNAMIC_LETTERS) - 1)
            print(f"[PRÓXIMA] Agora coletando: '{DYNAMIC_LETTERS[current_idx]}'")
        elif key == ord("p"):
            recording = False
            current_sequence = []
            current_idx = max(current_idx - 1, 0)
            print(f"[ANTERIOR] Agora coletando: '{DYNAMIC_LETTERS[current_idx]}'")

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
        print(f"\n{'=' * 60}")
        print(f"  COLETA FINALIZADA!")
        print(f"  {total} sequências salvas em '{OUTPUT_CSV}'")
        print(f"  Distribuição por letra:")
        for letter in DYNAMIC_LETTERS:
            c = counts.get(letter, 0)
            status = "✓" if c >= SAMPLES_PER_LETTER else "✗"
            print(f"    {status} {letter}: {c} sequências")
        print(f"{'=' * 60}")
        print(f"\nPróximo passo: python train_dynamic_landmarks.py")
    else:
        print("\n[AVISO] Nenhuma sequência coletada.")


if __name__ == "__main__":
    main()
