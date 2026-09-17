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
MODELS_DIR = PROJECT_ROOT / "models"
LANDMARK_MODEL_PATH = MODELS_DIR / "landmark_model.pkl"
LANDMARK_LABELS_PATH = MODELS_DIR / "landmark_labels.json"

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
        print("[INFO] [OK] Modelo por Landmarks ativado com sucesso! (Precisao ~100%, latencia ~1ms)")
    except Exception as e:
        print(f"[AVISO] Falha ao carregar modelo de landmarks ({e})")

if not USE_LANDMARKS:
    print("[ERRO] Modelo de landmarks nao encontrado em models/")
    print("       Rode: python training/collect_landmarks_from_dataset.py")
    print("       Depois: python training/train_landmarks.py")
    import sys
    sys.exit(1)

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
        if w > 640:
            new_h = int(h * (640 / w))
            frame = cv2.resize(frame, (640, new_h), interpolation=cv2.INTER_AREA)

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
# 3. FASTAPI APP
# ============================================================
app = FastAPI(title="HandTracker Web")

@app.middleware("http")
async def add_no_cache_header(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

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
                phase INTEGER DEFAULT 1,
                date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Migração automática caso a tabela já exista sem a coluna phase
        cursor.execute("PRAGMA table_info(leaderboard)")
        columns = [col[1] for col in cursor.fetchall()]
        if "phase" not in columns:
            cursor.execute("ALTER TABLE leaderboard ADD COLUMN phase INTEGER DEFAULT 1")
        conn.commit()

init_db()

class ScoreSubmit(BaseModel):
    name: str
    score: int
    phase: int = 1


@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return FileResponse(str(static_dir / "pages" / "index.html"))


@app.api_route("/api/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "model": LANDMARK_MODEL_PATH.name,
        "letters": AVAILABLE_LETTERS,
        "total_classes": len(AVAILABLE_LETTERS),
    }

@app.post("/api/scores")
async def save_score(data: ScoreSubmit):
    if not data.name or len(data.name.strip()) == 0:
        raise HTTPException(status_code=400, detail="Name cannot be empty")
    name = data.name.strip()[:15] # Limit length
    phase = max(1, min(3, int(data.phase)))
    
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO leaderboard (name, score, phase) VALUES (?, ?, ?)", (name, data.score, phase))
        conn.commit()
    return {"status": "success", "phase": phase}

@app.get("/api/scores")
async def get_scores(phase: int | None = None):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        if phase is not None and phase in (1, 2, 3):
            cursor.execute("SELECT name, score, phase, date FROM leaderboard WHERE phase = ? ORDER BY score DESC, date ASC LIMIT 10", (phase,))
        else:
            cursor.execute("SELECT name, score, phase, date FROM leaderboard ORDER BY score DESC, date ASC LIMIT 10")
        rows = cursor.fetchall()
    
    leaderboard = []
    for r in rows:
        leaderboard.append({
            "name": r[0],
            "score": r[1],
            "phase": r[2] if r[2] is not None else 1,
            "date": r[3]
        })
    return leaderboard

# ============================================================
# 4. SESSÃO DE JOGO (in-memory, por conexão WebSocket)
# ============================================================
class GameSession:
    WINDOW_SIZE = 7      # Janela maior para decisões mais estáveis
    CONFIRM_THRESHOLD = 4  # Exige mais consistência antes de confirmar

    PHASE_CONFIGS = {
        1: {"name": "Iniciante", "time_limit": 30, "show_image": True},
        2: {"name": "Praticante", "time_limit": 15, "show_image": True},
        3: {"name": "Mestre", "time_limit": 10, "show_image": False},
    }

    def __init__(self, phase: int = 1):
        self.phase = max(1, min(3, int(phase)))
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
        cfg = self.PHASE_CONFIGS.get(self.phase, self.PHASE_CONFIGS[1])
        # Todas as fases usam todas as letras igualmente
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
            "phase": self.phase,
            "phase_name": cfg["name"],
            "time_limit": cfg["time_limit"],
            "show_image": cfg["show_image"],
        }

    # ---------- timeout ----------
    def handle_timeout(self) -> dict | None:
        if self.confirmed:
            return None
        self.confirmed = True
        self.streak = 0
        cfg = self.PHASE_CONFIGS.get(self.phase, self.PHASE_CONFIGS[1])
        return {
            "type": "result",
            "detected": None,
            "target": self.current_target,
            "is_correct": False,
            "score": self.score,
            "streak": 0,
            "elapsed": float(cfg["time_limit"]),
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
                cfg = self.PHASE_CONFIGS.get(self.phase, self.PHASE_CONFIGS[1])
                speed_bonus = max(0, int((cfg["time_limit"] / 2 - elapsed) * 10))
                streak_bonus = self.streak * 20
                # Pontuação sem multiplicadores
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
                phase = int(msg.get("phase", 1))
                session.phase = max(1, min(3, phase))
                session.score = 0
                session.streak = 0
                session.best_streak = 0
                session.correct = 0
                session.round = 0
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
                            "phase": session.phase,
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
