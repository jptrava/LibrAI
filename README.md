# LIBRAI — Aprendizado de LIBRAS com Visão Computacional

[![Artigo RECIMA21](https://img.shields.io/badge/Artigo-RECIMA21-8A2BE2.svg)](https://doi.org/10.47820/recima21.v7i12.10234)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688.svg)](https://fastapi.tiangolo.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.9-green.svg)](https://developers.google.com/mediapipe)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

O **LIBRAI** é uma plataforma web gamificada que ensina o alfabeto manual da
Língua Brasileira de Sinais (LIBRAS) em tempo real, usando apenas o navegador e
uma webcam comum, sem luvas nem sensores de profundidade.

O navegador envia os quadros da câmera ao servidor por WebSocket. O servidor
extrai 21 pontos da mão com MediaPipe, e um classificador scikit-learn
reconhece o sinal em poucos milissegundos. O resultado volta para a tela como
feedback imediato, com pontuação, níveis e ranking.

> 📄 **Artigo publicado:** este projeto é descrito no artigo científico
> publicado na Revista RECIMA21 (v. 7, n. 12):
> **https://doi.org/10.47820/recima21.v7i12.10234**

---

## Principais resultados

| Métrica | Resultado |
| --- | --- |
| Acurácia no teste (letras estáticas, HistGradientBoosting) | **99,12%** |
| Precisão ponderada / Recall médio | **99,15% / 99,11%** |
| Latência de inferência por quadro | **2,1 ms** (contra 35,7 ms da CNN MobileNetV2 anterior, −94%) |
| Memória do modelo em execução | **~24 MB** (contra ~280 MB da CNN) |
| Base de treino | 46.300 imagens → **170.000+ amostras** com aumento de dados 3D |
| Tráfego por quadro (480 px, JPEG 65% + backpressure) | **~600 KB → ~18 KB** (−96%) |
| Cobertura do alfabeto | **26 letras**: 21 estáticas + 5 dinâmicas (H, J, K, X, Z) |

*Os números vêm do artigo (validação estratificada, `random_state=42`).*

## Funcionalidades

- Reconhecimento em tempo real das 26 letras do alfabeto manual.
- Classificador separado para letras com movimento (H, J, K, X, Z) a partir de
  sequências de landmarks, com rastro visual do traçado do Z.
- Modo **Aprendizado**: guia letra a letra com imagem de referência.
- Modo **Desafio** com 3 níveis (Iniciante, Praticante e Mestre), limite de
  tempo, sequência de acertos e pontuação.
- Ranking por fase guardado em SQLite.
- Confirmação temporal por janela de previsões, que evita falsos positivos.
- Deploy em container Docker, com rota `/api/health` para monitoramento.

## Stack

| Camada | Tecnologias |
| --- | --- |
| Backend | **Python**, **FastAPI**, Uvicorn, **WebSockets**, SQLite |
| Visão computacional | **MediaPipe** Hands, OpenCV |
| Machine Learning | **scikit-learn** (HistGradientBoosting, Random Forest), NumPy, joblib |
| Frontend | HTML5, CSS3, JavaScript (Canvas + WebSocket) |
| Infra | Docker (Render.com / Railway) |

## Arquitetura

```mermaid
flowchart LR
    W["Navegador + webcam"] -->|"frames JPEG via WebSocket"| API["FastAPI /ws"]
    API --> MP["MediaPipe Hands (21 landmarks)"]
    MP --> N["Normalização (translação/escala)"]
    N --> S["Classificador estático (HistGradientBoosting)"]
    N --> D["Classificador dinâmico (sequências)"]
    S --> G["Sessão de jogo: janela temporal, pontuação, níveis"]
    D --> G
    G -->|"letra, confiança, placar"| W
    API --> DB[("SQLite: ranking")]
```

## Como rodar localmente

**Pré-requisitos:** Python 3.10 ou 3.11 e uma webcam.

```bash
git clone https://github.com/jptrava/LIBRAI.git
cd LIBRAI

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
uvicorn web_app.server:app --port 8000
```

Depois, abra **http://localhost:8000** e permita o acesso à câmera.

### Com Docker

```bash
docker build -t librai .
docker run -p 8000:8000 librai
```

Os modelos já treinados estão em `models/`, então não é preciso treinar nada
para rodar.

### Retreinar os modelos (opcional)

```bash
pip install pandas
python training/train_landmarks.py          # letras estáticas
python training/train_dynamic_landmarks.py  # letras dinâmicas (usa dynamic_landmarks_dataset.csv)
```

O dataset de imagens das letras estáticas não fica no repositório por causa do
tamanho. Para gerá-lo de novo, use os scripts `training/collect_*.py`.

## Estrutura do projeto

```text
LIBRAI/
├── web_app/
│   ├── server.py              # API FastAPI, WebSocket de inferência e ranking
│   └── static/                # Frontend (pages, css, js, imagens dos sinais)
├── models/                    # Modelos treinados (.pkl) e rótulos (.json)
├── training/                  # Coleta de landmarks e treinamento dos modelos
├── desktop/                   # Protótipo desktop (OpenCV / CustomTkinter)
├── dynamic_landmarks_dataset.csv  # Sequências usadas no modelo dinâmico
├── Dockerfile
├── requirements.txt
└── LICENSE
```

## Autores

- **João Pedro de Andrade Santos**: IFSP, Análise e Desenvolvimento de Sistemas
- **Ana Paula Shiguemori**: IFSP, Doutora em Engenharia Eletrônica e Computação
- **Olavo Matos**: IFSP, Mestre em Informática

## Como citar

> SANTOS, J. P. A.; SHIGUEMORI, A. P.; MATOS, O. Revista Científica RECIMA21,
> v. 7, n. 12, 2026. DOI: https://doi.org/10.47820/recima21.v7i12.10234

## Licença

Distribuído sob a licença [MIT](LICENSE).
