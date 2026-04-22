import cv2
import numpy as np
import mediapipe as mp
import json
from tensorflow.keras.models import load_model

# ==========================================
# 1. CARREGAMENTO DO MODELO E LABELS
# ==========================================
MODEL_PATH = 'handtracker_mobilenetv2.h5'

try:
    # Usando a importação direta para blindar contra erros de versão do Keras
    model = load_model(MODEL_PATH)
    with open('class_labels.json', 'r') as f:
        labels = json.load(f)
    print("Modelo e Labels carregados com sucesso! Abrindo câmera...")
except Exception as e:
    print(f"\n[ERRO] Falha ao carregar o modelo ou as labels: {e}")
    print("DICA: Como você mudou a versão do TensorFlow, talvez seja necessário rodar o 'python train_model.py' de novo para gerar um novo arquivo .h5 compatível com esta versão.")
    exit()

# ==========================================
# 2. CONFIGURAÇÃO DO MEDIAPIPE (DETECÇÃO DE ROI)
# ==========================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, # Detectar apenas 1 mão para focar o processamento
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
    
    # O OpenCV usa BGR, mas o MediaPipe precisa de RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Processar a detecção da mão
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # (Opcional) Desenhar os pontos do esqueleto da mão (descomente a linha abaixo se quiser ver)
            # mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Calcular a Bounding Box (Caixa delimitadora / ROI)
            x_max, y_max = 0, 0
            x_min, y_min = w, h
            
            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                if x > x_max: x_max = x
                if x < x_min: x_min = x
                if y > y_max: y_max = y
                if y < y_min: y_min = y
            
            # Adicionar uma margem de 30 pixels para não cortar os dedos
            margin = 30
            x_min = max(0, x_min - margin)
            y_min = max(0, y_min - margin)
            x_max = min(w, x_max + margin)
            y_max = min(h, y_max + margin)
            
            # Desenhar o retângulo da ROI verde (conforme descrito no seu artigo)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # Extrair a Região de Interesse (ROI)
            roi = frame_rgb[y_min:y_max, x_min:x_max]
            
            # Prevenir erros se a mão sair da tela (ROI tamanho 0)
            if roi.size > 0:
                # Pré-processamento exato da Fase de Treino
                roi_resized = cv2.resize(roi, (64, 64))
                roi_normalized = roi_resized / 255.0
                roi_reshaped = np.expand_dims(roi_normalized, axis=0)
                
                # Inferência na Rede Neural
                prediction = model.predict(roi_reshaped, verbose=0)
                class_idx = np.argmax(prediction)
                confidence = prediction[0][class_idx]
                
                # Regra de Confiança (> 75%) estabelecida na sua metodologia
                if confidence > 0.75:
                    label = labels[str(class_idx)]
                    text = f"{label} ({confidence*100:.1f}%)"
                    
                    # Exibir o texto traduzido acima da mão
                    cv2.putText(frame, text, (x_min, y_min - 15), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3, cv2.LINE_AA)

    # Mostrar a janela final
    cv2.imshow('HANDTRACKER - LIBRAS (Edge AI)', frame)

    # Pressione a tecla 'q' para encerrar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Limpar memória e desligar câmera
cap.release()
cv2.destroyAllWindows()