# ============================================================
# Dockerfile para LibrAI (HandTracker Web)
# Otimizado para Render.com, Railway e nuvens Docker
# ============================================================
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Dependências essenciais do Linux para MediaPipe e OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Instalação das dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia os arquivos do projeto (dataset e desktop são ignorados pelo .dockerignore)
COPY . .

# Porta padrão fornecida pelo Render ou 8000 por padrão
ENV PORT=8000
EXPOSE 8000

# Inicialização com FastAPI/Uvicorn
CMD ["sh", "-c", "uvicorn web_app.server:app --host 0.0.0.0 --port ${PORT}"]
