import cv2
import numpy as np
import mediapipe as mp
import json
import os
import joblib
import customtkinter as ctk
from PIL import Image, ImageTk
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
        print("[OK] Modelo por LANDMARKS carregado! Dashboard Pro ativo...")
    except Exception as e:
        print(f"Erro ao carregar landmarks: {e}")

if not USE_LANDMARKS:
    if not os.path.exists(CNN_MODEL_PATH):
        CNN_MODEL_PATH = 'handtracker_mobilenetv2.h5'
    try:
        cnn_model = load_model(CNN_MODEL_PATH)
        with open(CNN_LABELS_PATH, 'r') as f:
            labels = json.load(f)
        print("Modelo CNN carregado com sucesso. Dashboard Pro ativo...")
    except Exception as e:
        print(f"Erro ao carregar modelo CNN: {e}")

# ==========================================
# 2. CONFIGURAÇÃO MEDIAPIPE E CÂMERA
# ==========================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)

# ==========================================
# 3. CONFIGURAÇÃO DA INTERFACE PRO (UI/UX)
# ==========================================
ctk.set_appearance_mode("dark")

app = ctk.CTk()
app.geometry("1200x700")
app.title("HandTracker Pro | Edge AI Dashboard")
app.configure(fg_color="#0B0F19") # Fundo Azul Marinho Profundo

# --- CORES DO TEMA ---
COLOR_CARD = "#151B2B"
COLOR_BORDER = "#2A3441"
COLOR_TEXT_MUTED = "#8B94A5"
COLOR_ACCENT = "#00D2FF"      # Azul Neon (UI Geral)
COLOR_SUCCESS = "#00FF9D"     # Verde Neon (Confiança Alta)
COLOR_WARNING = "#FF4C4C"     # Vermelho (Confiança Baixa)

# --- CABEÇALHO (HEADER) ---
header_frame = ctk.CTkFrame(app, fg_color="transparent", height=70)
header_frame.pack(fill="x", padx=40, pady=(20, 10))

title_label = ctk.CTkLabel(header_frame, text="HANDTRACKER", font=ctk.CTkFont(family="Helvetica", size=32, weight="bold"), text_color="#FFFFFF")
title_label.pack(side="left")

subtitle_label = ctk.CTkLabel(header_frame, text=" | AUTOMATIC LIBRAS TRANSLATION", font=ctk.CTkFont(family="Helvetica", size=16), text_color=COLOR_TEXT_MUTED)
subtitle_label.pack(side="left", pady=(10, 0), padx=5)

status_label = ctk.CTkLabel(header_frame, text="● ENGINE ONLINE", font=ctk.CTkFont(size=14, weight="bold"), text_color=COLOR_SUCCESS)
status_label.pack(side="right", pady=(10, 0))

# --- GRID PRINCIPAL ---
main_frame = ctk.CTkFrame(app, fg_color="transparent")
main_frame.pack(fill="both", expand=True, padx=40, pady=(0, 30))

# CARD ESQUERDO: Câmera / Sensor (Visual Atualizado para encaixar no tema)
camera_card = ctk.CTkFrame(main_frame, corner_radius=15, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
camera_card.pack(side="left", fill="both", expand=True, padx=(0, 20), pady=0)

camera_header = ctk.CTkFrame(camera_card, fg_color="transparent")
camera_header.pack(fill="x", padx=25, pady=(20, 10))

camera_title = ctk.CTkLabel(camera_header, text="SENSOR RGB", font=ctk.CTkFont(size=14, weight="bold"), text_color=COLOR_TEXT_MUTED)
camera_title.pack(side="left")

# Indicador de Background Masking (Visual)
masking_badge = ctk.CTkLabel(camera_header, text="ROI ORIGINAL (ALINHADA AO TREINO)", font=ctk.CTkFont(size=10, weight="bold"), fg_color="#123C4A", text_color="#7DE8FF", corner_radius=5)
masking_badge.pack(side="right", ipadx=5, ipady=2)

video_label = ctk.CTkLabel(camera_card, text="", fg_color="transparent", corner_radius=10)
video_label.pack(expand=True, padx=25, pady=(0, 25))

# AREA DIREITA: Resultados e Métricas
right_area = ctk.CTkFrame(main_frame, fg_color="transparent")
right_area.pack(side="right", fill="both", expand=True)

# CARD SUPERIOR DIREITO: Tradução Principal
result_card = ctk.CTkFrame(right_area, corner_radius=15, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
result_card.pack(fill="both", expand=True, pady=(0, 20))

result_title = ctk.CTkLabel(result_card, text="TRADUÇÃO DETECTADA", font=ctk.CTkFont(size=14, weight="bold"), text_color=COLOR_TEXT_MUTED)
result_title.pack(pady=(25, 0))

translation_label = ctk.CTkLabel(result_card, text="-", font=ctk.CTkFont(family="Helvetica", size=150, weight="bold"), text_color=COLOR_ACCENT)
translation_label.pack(expand=True)

conf_frame = ctk.CTkFrame(result_card, fg_color="transparent")
conf_frame.pack(fill="x", padx=40, pady=(0, 30))

confidence_bar = ctk.CTkProgressBar(conf_frame, height=8, corner_radius=4, progress_color=COLOR_SUCCESS, fg_color="#1E2638")
confidence_bar.pack(fill="x", pady=(0, 10))
confidence_bar.set(0)

confidence_text = ctk.CTkLabel(conf_frame, text="Analisando ROI...", font=ctk.CTkFont(size=14), text_color=COLOR_TEXT_MUTED)
confidence_text.pack()

# CARD INFERIOR DIREITO: Log do Sistema
log_card = ctk.CTkFrame(right_area, corner_radius=15, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, height=120)
log_card.pack(fill="x")
log_card.pack_propagate(False)

log_title = ctk.CTkLabel(log_card, text="SYSTEM LOG", font=ctk.CTkFont(size=12, weight="bold"), text_color=COLOR_TEXT_MUTED)
log_title.pack(anchor="w", padx=20, pady=(15, 5))

log_text = ctk.CTkLabel(log_card, text="[EDGE AI] Aguardando input manual no sensor...", font=ctk.CTkFont(family="Consolas", size=13), text_color="#FFFFFF")
log_text.pack(anchor="w", padx=20)

# ==========================================
# 4. MOTOR DE INFERÊNCIA
# ==========================================
def update_frame():
    success, frame = cap.read()
    if success:
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = hands.process(frame_rgb)
        
        detected_text = "-"
        confidence_val = 0.0
        status_text = "Nenhum sinal detectado"
        log_message = "[EDGE AI] Analisando ambiente..."

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                
                # Extração da ROI (Bounding Box)
                x_max, y_max = 0, 0
                x_min, y_min = w, h
                for lm in hand_landmarks.landmark:
                    x, y = int(lm.x * w), int(lm.y * h)
                    if x > x_max: x_max = x
                    if x < x_min: x_min = x
                    if y > y_max: y_max = y
                    if y < y_min: y_min = y
                
                margin = 30
                x_min = max(0, x_min - margin)
                y_min = max(0, y_min - margin)
                x_max = min(w, x_max + margin)
                y_max = min(h, y_max + margin)
                
                # Desenha o quadrado em torno da mão no frame que o usuário vai ver
                cv2.rectangle(frame_rgb, (x_min, y_min), (x_max, y_max), (0, 210, 255), 2)
                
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
                    confidence_val = float(probs[best_idx])
                    if confidence_val > 0.70:
                        detected_text = landmark_model.classes_[best_idx]
                        status_text = f"Confiança: {confidence_val*100:.1f}%"
                        log_message = f"[LANDMARKS] Letra '{detected_text}' identificada (1ms)."
                    else:
                        log_message = f"[ALERTA] Confiança baixa ({confidence_val*100:.1f}%)."

                # --- INFERÊNCIA VIA CNN (FALLBACK) ---
                elif cnn_model is not None:
                    roi = frame_rgb[y_min:y_max, x_min:x_max]
                    if roi.size > 0:
                        try:
                            roi_resized = cv2.resize(roi, (128, 128))
                            roi_normalized = roi_resized / 255.0
                            roi_reshaped = np.expand_dims(roi_normalized, axis=0)
                            
                            prediction = cnn_model.predict(roi_reshaped, verbose=0)
                            class_idx = np.argmax(prediction)
                            confidence_val = float(prediction[0][class_idx])
                            
                            if confidence_val > 0.75:
                                detected_text = labels[str(class_idx)]
                                status_text = f"Confiança: {confidence_val*100:.1f}%"
                                log_message = f"[CNN] Classe '{detected_text}' reconhecida."
                            else:
                                log_message = f"[ALERTA] Sinal fraco ({confidence_val*100:.1f}%)."
                        except Exception as e:
                            log_message = f"[ERRO] Inferência CNN: {e}"

        # Atualiza a UI
        translation_label.configure(text=detected_text)
        confidence_bar.set(confidence_val)
        log_text.configure(text=log_message)
        
        # Cores Dinâmicas
        if confidence_val > 0.75:
            confidence_bar.configure(progress_color=COLOR_SUCCESS)
            confidence_text.configure(text=status_text, text_color=COLOR_SUCCESS)
            translation_label.configure(text_color=COLOR_SUCCESS)
            log_text.configure(text_color=COLOR_SUCCESS)
        elif confidence_val > 0.0:
            confidence_bar.configure(progress_color=COLOR_WARNING)
            confidence_text.configure(text="Sinal não reconhecido", text_color=COLOR_WARNING)
            translation_label.configure(text_color=COLOR_WARNING)
            log_text.configure(text_color=COLOR_WARNING)
        else:
            confidence_bar.configure(progress_color="#1E2638")
            confidence_text.configure(text="Aguardando ROI...", text_color=COLOR_TEXT_MUTED)
            translation_label.configure(text_color=COLOR_ACCENT)
            log_text.configure(text_color="#FFFFFF")

        # Exibe o frame original na interface (sem o fundo preto)
        img = Image.fromarray(frame_rgb)
        imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(480, 360))
        video_label.configure(image=imgtk)
        video_label.image = imgtk
        
    app.after(15, update_frame)

# ==========================================
# 5. GERENCIAMENTO DE ENCERRAMENTO
# ==========================================
def on_closing():
    cap.release()
    app.destroy()

app.protocol("WM_DELETE_WINDOW", on_closing)
update_frame()
app.mainloop()