import cv2
import numpy as np
import mediapipe as mp
import json
import os
import joblib
from tensorflow.keras.models import load_model

# ==========================================
# 1. CARREGAMENTO DO MODELO E LABELS
# ==========================================
LANDMARK_MODEL_PATH = 'landmark_model.pkl'
LANDMARK_LABELS_PATH = 'landmark_labels.json'
CNN_MODEL_PATH = 'best_handtracker_mobilenetv2.h5'
CNN_LABELS_PATH = 'class_labels.json'

USE_LANDMARKS = False
landmark_model = None
cnn_model = None
labels = {}

if os.path.exists(LANDMARK_MODEL_PATH) and os.path.exists(LANDMARK_LABELS_PATH):
    try:
        landmark_model = joblib.load(LANDMARK_MODEL_PATH)
        with open(LANDMARK_LABELS_PATH, 'r') as f:
            labels = json.load(f)
        USE_LANDMARKS = True
        print("[INFO] [OK] Modelo por LANDMARKS carregado com sucesso! (Precisao ~98%)")
    except Exception as e:
        print(f"[AVISO] Falha ao carregar landmarks: {e}")

if not USE_LANDMARKS:
    if not os.path.exists(CNN_MODEL_PATH):
        CNN_MODEL_PATH = 'handtracker_mobilenetv2.h5'
    try:
        cnn_model = load_model(CNN_MODEL_PATH)
        with open(CNN_LABELS_PATH, 'r') as f:
            labels = json.load(f)
        print("[INFO] Modelo CNN carregado com sucesso!")
    except Exception as e:
        print(f"\n[ERRO] Falha ao carregar modelo: {e}")
        exit()

# ==========================================
# 2. CONFIGURAÇÃO DO MEDIAPIPE (DETECÇÃO DE ROI)
# ==========================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# ==========================================
# 3. INICIALIZAÇÃO DA WEBCAM E LOOP DE INFERÊNCIA
# ==========================================
cap = cv2.VideoCapture(0)

print("\nPressione 'q' na janela do vídeo para sair.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignorando frame vazio da câmera.")
        continue

    # Efeito espelho para ficar mais natural para o usuário
    frame = cv2.flip(frame, 1) 
    h, w, c = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Processar a detecção da mão
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Desenha landmarks na tela
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Calcular Bounding Box
            xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
            ys = [int(lm.y * h) for lm in hand_landmarks.landmark]
            margin = 30
            x_min = max(0, min(xs) - margin)
            y_min = max(0, min(ys) - margin)
            x_max = min(w, max(xs) + margin)
            y_max = min(h, max(ys) + margin)
            
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            label = None
            confidence = 0.0

            # --- INFERÊNCIA VIA LANDMARKS ---
            if USE_LANDMARKS and landmark_model is not None:
                coords = []
                for lm in hand_landmarks.landmark:
                    coords.append([lm.x, lm.y, lm.z])
                coords = np.array(coords)
                coords -= coords[0].copy()
                palm_size = np.linalg.norm(coords[9])
                if palm_size > 0:
                    coords /= palm_size
                features = coords.flatten().reshape(1, -1)
                probs = landmark_model.predict_proba(features)[0]
                best_idx = int(np.argmax(probs))
                confidence = float(probs[best_idx])
                if confidence > 0.70:
                    label = landmark_model.classes_[best_idx]

            # --- INFERÊNCIA VIA CNN (FALLBACK) ---
            elif cnn_model is not None:
                roi = frame_rgb[y_min:y_max, x_min:x_max]
                if roi.size > 0:
                    roi_resized = cv2.resize(roi, (128, 128))
                    roi_normalized = roi_resized / 255.0
                    roi_reshaped = np.expand_dims(roi_normalized, axis=0)
                    prediction = cnn_model.predict(roi_reshaped, verbose=0)
                    class_idx = np.argmax(prediction)
                    confidence = float(prediction[0][class_idx])
                    if confidence > 0.70:
                        label = labels[str(class_idx)]

            if label is not None:
                text = f"{label} ({confidence*100:.1f}%)"
                cv2.putText(frame, text, (x_min, y_min - 15), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 157) if USE_LANDMARKS else (255, 0, 0), 3, cv2.LINE_AA)

    # Mostrar a janela final
    cv2.imshow('HANDTRACKER - LIBRAS (Edge AI)', frame)

    # Pressione a tecla 'q' para encerrar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Limpar memória e desligar câmera
cap.release()
cv2.destroyAllWindows()