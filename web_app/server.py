"""
HandTracker Web — Servidor FastAPI
Roda o modelo de Libras e serve o jogo gamificado.
Uso: python server.py   →  abra http://localhost:8000
"""

import asyncio
import base64
import json
import os
import random
import time
import threading
import sqlite3
from datetime import datetime
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

# Silencia avisos do TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf

tf.get_logger().setLevel("ERROR")

from tensorflow.keras.models import load_model
import joblib
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from fastapi.responses import FileResponse
import uvicorn

# ============================================================
# 1. CARREGAMENTO DO MODELO E LABELS
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANDMARK_MODEL_PATH = PROJECT_ROOT / "landmark_model.pkl"
LANDMARK_LABELS_PATH = PROJECT_ROOT / "landmark_labels.json"
CNN_MODEL_PATH = PROJECT_ROOT / "best_handtracker_mobilenetv2.h5"
CNN_LABELS_PATH = PROJECT_ROOT / "class_labels.json"

USE_LANDMARKS = False
landmark_model = None
cnn_model = None
labels = {}

if LANDMARK_MODEL_PATH.exists() and LANDMARK_LABELS_PATH.exists():
    try:
        print(f"[INFO] Carregando Modelo por LANDMARKS: {LANDMARK_MODEL_PATH}")
        landmark_model = joblib.load(str(LANDMARK_MODEL_PATH))
        with open(str(LANDMARK_LABELS_PATH), "r") as f:
            labels = json.load(f)
        USE_LANDMARKS = True
        print("[INFO] [OK] Modelo por Landmarks ativado com sucesso! (Precisao ~98%, latencia ~1ms)")
    except Exception as e:
        print(f"[AVISO] Falha ao carregar modelo de landmarks ({e}). Tentando CNN...")

if not USE_LANDMARKS:
    if not CNN_MODEL_PATH.exists():
        CNN_MODEL_PATH = PROJECT_ROOT / "handtracker_mobilenetv2.h5"
    print(f"[INFO] Carregando modelo CNN: {CNN_MODEL_PATH}")
    cnn_model = load_model(str(CNN_MODEL_PATH))
    with open(str(CNN_LABELS_PATH), "r") as f:
        labels = json.load(f)
    dummy_input = np.zeros((1, 128, 128, 3), dtype=np.float32)
    cnn_model.predict(dummy_input, verbose=0)
    print("[INFO] Modelo CNN aquecido e pronto!\n")

AVAILABLE_LETTERS = sorted(set(labels.values()))
print(f"[INFO] Letras disponíveis ({len(AVAILABLE_LETTERS)}): {', '.join(AVAILABLE_LETTERS)}")

# ============================================================
# 2. MEDIAPIPE
# ============================================================
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    static_image_mode=False,  # Modo vídeo: usa tracking contínuo entre frames (mais rápido e estável)
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)

# Lock para garantir thread-safety na inferência
_inference_lock = threading.Lock()

CONFIDENCE_THRESHOLD = 0.70


def process_frame(frame_bytes: bytes) -> dict:
    """Recebe bytes de um JPEG, roda MediaPipe + modelo, retorna predição."""
    with _inference_lock:
        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return {"hand_detected": False}

        # Espelha (igual ao app_inference.py)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands_detector.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return {"hand_detected": False}

        hand_landmarks = results.multi_hand_landmarks[0]

        # ============================================================
        # MODO 1: INFERÊNCIA POR LANDMARKS (Geometria 3D, Alta Precisão)
        # ============================================================
        if USE_LANDMARKS and landmark_model is not None:
            coords = []
            for lm in hand_landmarks.landmark:
                coords.append([lm.x, lm.y, lm.z])
            coords = np.array(coords)

            # Normalização: pulso como origem e divide pelo tamanho da mão
            coords -= coords[0].copy()
            palm_size = np.linalg.norm(coords[9])
            if palm_size > 0:
                coords /= palm_size

            features = coords.flatten().reshape(1, -1)
            probabilities = landmark_model.predict_proba(features)[0]
            class_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[class_idx])
            pred_letter = landmark_model.classes_[class_idx]

            detected_label = pred_letter if confidence > CONFIDENCE_THRESHOLD else None

            return {
                "hand_detected": True,
                "label": detected_label,
                "confidence": round(confidence * 100, 1),
            }

        # ============================================================
        # MODO 2: INFERÊNCIA POR IMAGEM (CNN MobileNetV2 - Fallback)
        # ============================================================
        # Bounding box com margem
        xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
        ys = [int(lm.y * h) for lm in hand_landmarks.landmark]

        margin = 30  # Margem idêntica ao app desktop
        x_min = max(0, min(xs) - margin)
        y_min = max(0, min(ys) - margin)
        x_max = min(w, max(xs) + margin)
        y_max = min(h, max(ys) + margin)

        roi = frame_rgb[y_min:y_max, x_min:x_max]

        if roi.size == 0:
            return {"hand_detected": False}

        roi_resized = cv2.resize(roi, (128, 128))
        roi_normalized = roi_resized / 255.0
        roi_reshaped = np.expand_dims(roi_normalized, axis=0)

        prediction = cnn_model.predict(roi_reshaped, verbose=0)
        class_idx = np.argmax(prediction)
        confidence = float(prediction[0][class_idx])

        detected_label = labels[str(class_idx)] if confidence > CONFIDENCE_THRESHOLD else None

        return {
            "hand_detected": True,
            "label": detected_label,
            "confidence": round(confidence * 100, 1),
        }


# ============================================================
# 3. FASTAPI APP
# ============================================================
app = FastAPI(title="HandTracker Web")

static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ============================================================
# 3.5 BANCO DE DADOS (SQLite)
# ============================================================
DB_PATH = PROJECT_ROOT / "scores.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS leaderboard (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                score INTEGER NOT NULL,
                date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

init_db()

class ScoreSubmit(BaseModel):
    name: str
    score: int


@app.get("/")
async def root():
    return FileResponse(str(static_dir / "pages" / "index.html"))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL_PATH.name,
        "letters": AVAILABLE_LETTERS,
        "total_classes": len(AVAILABLE_LETTERS),
    }

@app.post("/api/scores")
async def save_score(data: ScoreSubmit):
    if not data.name or len(data.name.strip()) == 0:
        raise HTTPException(status_code=400, detail="Name cannot be empty")
    name = data.name.strip()[:15] # Limit length
    
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO leaderboard (name, score) VALUES (?, ?)", (name, data.score))
        conn.commit()
    return {"status": "success"}

@app.get("/api/scores")
async def get_scores():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name, score, date FROM leaderboard ORDER BY score DESC, date ASC LIMIT 10")
        rows = cursor.fetchall()
    
    leaderboard = []
    for r in rows:
        leaderboard.append({
            "name": r[0],
            "score": r[1],
            "date": r[2]
        })
    return leaderboard

# ============================================================
# 4. SESSÃO DE JOGO (in-memory, por conexão WebSocket)
# ============================================================
class GameSession:
    WINDOW_SIZE = 7      # Janela maior para decisões mais estáveis
    CONFIRM_THRESHOLD = 4  # Exige mais consistência antes de confirmar

    def __init__(self):
        self.score = 0
        self.streak = 0
        self.best_streak = 0
        self.correct = 0
        self.round = 0
        self.total_rounds = 10
        self.current_target = None
        self.predictions_window: list[str] = []
        self.confirmed = False
        self.round_start_time = 0.0
        self.learning_target = None
        self.learning_streak = 0

    def start_learning(self, target: str) -> dict:
        if target not in AVAILABLE_LETTERS:
            target = AVAILABLE_LETTERS[0]
        self.learning_target = target
        self.learning_streak = 0
        self.predictions_window.clear()
        return {"type": "learning_ready", "target": target}

    def add_learning_prediction(self, label: str) -> tuple[dict | None, int]:
        if label is None or self.learning_target is None:
            return None, 0
        self.predictions_window.append(label)
        if len(self.predictions_window) > self.WINDOW_SIZE:
            self.predictions_window = self.predictions_window[-self.WINDOW_SIZE:]
        counts = Counter(self.predictions_window)
        best_letter, best_count = counts.most_common(1)[0]
        if best_count >= self.CONFIRM_THRESHOLD:
            self.predictions_window.clear()
            self.learning_streak = self.learning_streak + 1 if best_letter == self.learning_target else 0
            return {
                "type": "learning_result",
                "target": self.learning_target,
                "detected": best_letter,
                "progress": self.learning_streak,
                "mastered": self.learning_streak >= 3,
            }, best_count
        return None, best_count

    # ---------- desafio ----------
    def new_challenge(self) -> dict:
        self.learning_target = None
        self.learning_streak = 0
        self.round += 1
        self.current_target = random.choice(AVAILABLE_LETTERS)
        self.predictions_window.clear()
        self.confirmed = False
        self.round_start_time = time.time()
        return {
            "type": "challenge",
            "target": self.current_target,
            "round": self.round,
            "total_rounds": self.total_rounds,
            "score": self.score,
            "streak": self.streak,
            "time_limit": 30,
        }

    # ---------- timeout ----------
    def handle_timeout(self) -> dict | None:
        if self.confirmed:
            return None
        self.confirmed = True
        self.streak = 0
        return {
            "type": "result",
            "detected": None,
            "target": self.current_target,
            "is_correct": False,
            "score": self.score,
            "streak": 0,
            "elapsed": 30.0,
            "timeout": True,
        }

    # ---------- adiciona predição e verifica estabilização ----------
    def add_prediction(self, label: str) -> tuple[dict | None, int]:
        if self.confirmed or label is None:
            return None, 0

        self.predictions_window.append(label)
        if len(self.predictions_window) > self.WINDOW_SIZE:
            self.predictions_window = self.predictions_window[-self.WINDOW_SIZE :]

        counts = Counter(self.predictions_window)
        best_letter, best_count = counts.most_common(1)[0]
        stabilization = best_count

        if best_count >= self.CONFIRM_THRESHOLD:
            self.confirmed = True
            is_correct = best_letter == self.current_target
            elapsed = time.time() - self.round_start_time

            if is_correct:
                speed_bonus = max(0, int((15 - elapsed) * 10))
                streak_bonus = self.streak * 20
                self.score += 100 + speed_bonus + streak_bonus
                self.streak += 1
                self.best_streak = max(self.best_streak, self.streak)
                self.correct += 1
            else:
                self.streak = 0

            result = {
                "type": "result",
                "detected": best_letter,
                "target": self.current_target,
                "is_correct": is_correct,
                "score": self.score,
                "streak": self.streak,
                "elapsed": round(elapsed, 1),
                "timeout": False,
            }
            return result, stabilization

        return None, stabilization


# ============================================================
# 5. WEBSOCKET — canal de comunicação em tempo real
# ============================================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    session = GameSession()

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)

            if msg["type"] == "start":
                challenge = session.new_challenge()
                await websocket.send_json(challenge)

            elif msg["type"] == "learning_start":
                await websocket.send_json(session.start_learning(msg.get("target", "A")))

            elif msg["type"] == "next":
                if session.round >= session.total_rounds:
                    await websocket.send_json(
                        {
                            "type": "game_over",
                            "score": session.score,
                            "correct": session.correct,
                            "best_streak": session.best_streak,
                            "rounds": session.total_rounds,
                        }
                    )
                else:
                    challenge = session.new_challenge()
                    await websocket.send_json(challenge)

            elif msg["type"] == "timeout":
                result = session.handle_timeout()
                if result:
                    await websocket.send_json(result)

            elif msg["type"] == "frame":
                frame_b64 = msg["data"]
                if "," in frame_b64:
                    frame_b64 = frame_b64.split(",", 1)[1]

                frame_bytes = base64.b64decode(frame_b64)

                # Inferência em thread separada (não bloqueia o event-loop)
                result = await asyncio.to_thread(process_frame, frame_bytes)

                # Checa estabilização
                game_result = None
                stabilization = 0

                if result.get("label"):
                    if session.learning_target is not None and msg.get("type") == "frame":
                        game_result, stabilization = session.add_learning_prediction(result["label"])
                    else:
                        game_result, stabilization = session.add_prediction(result["label"])

                await websocket.send_json(
                    {
                        "type": "prediction",
                        "hand_detected": result["hand_detected"],
                        "label": result.get("label"),
                        "confidence": result.get("confidence", 0),
                        "stabilization": stabilization,
                        "stabilization_target": session.CONFIRM_THRESHOLD,
                    }
                )

                if game_result:
                    await websocket.send_json(game_result)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS ERRO] {e}")


# ============================================================
# 6. MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 55)
    print("   HANDTRACKER WEB - Aprendizado de Libras")
    print("   Abra no navegador: http://localhost:8000")
    print("=" * 55 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
