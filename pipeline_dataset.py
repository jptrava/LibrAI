import os
import cv2
import numpy as np
import mediapipe as mp

print("Iniciando Pipeline de Transformação de Dados...")

# ==========================================
# 1. CONFIGURAÇÕES DOS DIRETÓRIOS
# ==========================================
PASTA_ORIGEM = "dataset" # <--- MUDE AQUI para o nome da sua pasta de imagens original
PASTA_DESTINO = "dataset_mascarado"

# ==========================================
# 2. CONFIGURAÇÃO DO MEDIAPIPE (MODO FOTO)
# ==========================================
mp_hands = mp.solutions.hands
# Usamos static_image_mode=True porque não é vídeo, são fotos avulsas
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)

if not os.path.exists(PASTA_ORIGEM):
    print(f"[ERRO] A pasta '{PASTA_ORIGEM}' não foi encontrada.")
    exit()

if not os.path.exists(PASTA_DESTINO):
    os.makedirs(PASTA_DESTINO)

total_processado = 0
total_falhas = 0

# ==========================================
# 3. LOOP DE PROCESSAMENTO (ETL)
# ==========================================
# Caminha por todas as pastas e subpastas (A, B, C...)
for raiz, diretorios, arquivos in os.walk(PASTA_ORIGEM):
    for dir_name in diretorios:
        # Clona a estrutura de pastas originais na pasta destino
        caminho_dir_destino = os.path.join(PASTA_DESTINO, os.path.relpath(os.path.join(raiz, dir_name), PASTA_ORIGEM))
        os.makedirs(caminho_dir_destino, exist_ok=True)
        
    for arquivo in arquivos:
        if arquivo.lower().endswith(('.png', '.jpg', '.jpeg')):
            caminho_origem = os.path.join(raiz, arquivo)
            caminho_destino = os.path.join(PASTA_DESTINO, os.path.relpath(caminho_origem, PASTA_ORIGEM))
            
            # Lê a imagem
            img = cv2.imread(caminho_origem)
            if img is None:
                continue
                
            h, w, c = img.shape
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Processa a mão
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                mask = np.zeros((h, w), dtype=np.uint8)
                
                # A espessura se adapta automaticamente ao tamanho da foto
                espessura_dedo = max(10, int(w * 0.12)) 
                
                for hand_landmarks in results.multi_hand_landmarks:
                    for connection in mp_hands.HAND_CONNECTIONS:
                        pt1, pt2 = connection
                        lm1, lm2 = hand_landmarks.landmark[pt1], hand_landmarks.landmark[pt2]
                        p1 = (int(lm1.x * w), int(lm1.y * h))
                        p2 = (int(lm2.x * w), int(lm2.y * h))
                        cv2.line(mask, p1, p2, 255, thickness=espessura_dedo)
                        
                    for lm in hand_landmarks.landmark:
                        p = (int(lm.x * w), int(lm.y * h))
                        cv2.circle(mask, p, radius=int(espessura_dedo/2), color=255, thickness=-1)
                        
                mask = cv2.GaussianBlur(mask, (15, 15), 0)
                _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                
                # Corta o fundo
                img_final = cv2.bitwise_and(img, img, mask=mask)
            else:
                # Se a IA não achar a mão, salva a foto original para não corromper o dataset
                img_final = img
                total_falhas += 1
            
            # Salva na nova pasta
            cv2.imwrite(caminho_destino, img_final)
            total_processado += 1
            
            # Avisa no terminal a cada 500 imagens
            if total_processado % 500 == 0:
                print(f"Processadas {total_processado} imagens... (Mãos não detectadas: {total_falhas})")

print(f"\n[SUCESSO] Pipeline Finalizado! {total_processado} imagens foram tratadas e salvas na pasta '{PASTA_DESTINO}'.")