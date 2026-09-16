# HandTracker: Reconhecimento de LIBRAS com Edge AI

[![Python Version](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange.svg)](https://www.tensorflow.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.9-green.svg)](https://google.github.io/mediapipe/)

O HandTracker reconhece sinais estáticos de LIBRAS usando visão computacional e
aprendizado profundo. O protótipo atual executa localmente com webcam. A
evolução planejada é uma plataforma web educacional, na qual o usuário pratica
letras, recebe uma pontuação e acompanha seu progresso.

## Estado atual

### Implementado

- Reconhecimento em tempo real por webcam.
- Detecção de uma mão com MediaPipe.
- Extração da região de interesse (ROI) com margem.
- Máscara baseada no esqueleto da mão no aplicativo principal.
- Classificação de imagens em 64 x 64 pixels.
- Modelo MobileNetV2 com transfer learning e fine-tuning.
- Dataset organizado em `dataset/train` e `dataset/test`.
- Dashboard desktop em CustomTkinter com vídeo, confiança e log.
- Limite de confiança de 75% para aceitar uma previsão.
- Geração de `class_labels.json` durante o treinamento.
- Checkpoint do melhor treinamento em `best_handtracker_mobilenetv2.h5`.
- Interface web com abas de aprendizado supervisionado e desafio.
- Imagem de referência por letra selecionada a partir do dataset.
- Aprendizado supervisionado com 3 acertos estáveis para indicar domínio.

### Ainda não implementado

- Banco de dados e cadastro de usuários.
- Registro de tentativas, pontuação e evolução.
- Autenticação, autorização e deploy.


O arquivo `app_gui.py` carrega `handtracker_mobilenetv2.h5`, enquanto o
treinamento também gera o checkpoint `best_handtracker_mobilenetv2.h5`. A
escolha do modelo de produção deve ser padronizada antes do deploy.

## Funcionamento atual

```mermaid
flowchart LR
	C[Webcam] --> M[MediaPipe]
	M --> R[ROI da mão]
	R --> S[Máscara do esqueleto]
	S --> N[Normalização 64 x 64]
	N --> V[MobileNetV2]
	V --> U[Dashboard CustomTkinter]
```

O pipeline de treinamento usa aumento de dados, `EarlyStopping`,
`ReduceLROnPlateau` e `ModelCheckpoint`:

1. Organização do dataset.
2. Aumento e normalização das imagens.
3. Transfer learning com MobileNetV2.
4. Fine-tuning das camadas finais.
5. Salvamento do modelo e dos rótulos.

## Instalação do protótipo local

### Pré-requisitos

- Python 3.11.x.
- Webcam.
- Dependências listadas em `requirements.txt`.

### Windows

```powershell
python -m venv venv311
.\venv311\Scripts\Activate.ps1
pip install -r requirements.txt
python app_gui.py
```

Para treinar novamente o modelo:

```powershell
python train_model.py
```

O treinamento espera as imagens em `dataset/train`. O arquivo de teste
separado está em `dataset/test`.

## Arquitetura web planejada

```mermaid
flowchart LR
	W[Navegador + webcam] -->|WebSocket| API[FastAPI]
	API --> INF[Serviço de inferência]
	INF --> MOD[Modelo MobileNetV2]
	API --> DB[(PostgreSQL)]
	API --> AUTH[JWT + hash de senha]
	API -. opcional .-> REDIS[Redis]
```

### Frontend

O frontend deve oferecer:

- Tela de treinamento com webcam.
- Letra ou palavra-alvo.
- Contagem regressiva.
- Resultado do exercício.
- Pontuação, sequência de acertos e histórico.


### Backend

Uma API FastAPI deve carregar o modelo e concentrar as regras de inferência e
pontuação. Endpoints iniciais:

```text
POST     /auth/register
POST     /auth/login
GET      /training/challenge
WebSocket /inference
POST     /training/attempt
GET      /users/me/progress
GET      /users/me/history
```

O modelo não deve ser enviado ao navegador. O desafio deve ser criado pelo
servidor e o cliente não deve poder informar a própria pontuação.

## Validação robusta dos sinais

Uma previsão isolada não deve concluir um exercício. O serviço de inferência
deve:

1. Ignorar previsões abaixo de 75% de confiança.
2. Guardar uma janela das últimas previsões.
3. Confirmar a letra quando ela aparecer, por exemplo, em 8 de 10 frames.
4. Calcular a confiança média da janela.
5. Aplicar um intervalo para impedir repetições do mesmo sinal.
6. Comparar o resultado confirmado com a letra-alvo.

Uma tentativa só deve ser salva depois dessa confirmação temporal.

## Banco de dados

PostgreSQL é recomendado para a primeira versão web. As tabelas principais
seriam:

### `users`

`id`, `name`, `email`, `password_hash`, `created_at`

### `challenges`

`id`, `target_label`, `difficulty`, `created_at`

### `attempts`

`id`, `user_id`, `challenge_id`, `detected_label`, `confidence`,
`is_correct`, `duration_ms`, `created_at`

### `user_progress`

`user_id`, `label`, `total_attempts`, `correct_attempts`, `best_streak`,
`last_practiced_at`

As senhas devem ser armazenadas somente como hash usando Argon2 ou bcrypt.

## Progressão do modo de treinamento

- Nível 1: letras mais simples.
- Nível 2: letras escolhidas aleatoriamente.
- Nível 3: sequência de letras.
- Nível 4: formação de palavras.
- Nível 5: exercícios com limite de tempo.

A pontuação pode considerar acerto, confiança média, tempo de resposta e
sequência de acertos.

## Próximos passos

### Fase 1: organizar o núcleo

1. Extrair a preparação da ROI e a inferência de `app_gui.py` para um módulo
   reutilizável.
2. Padronizar o nome e o caminho do modelo usado em produção.
3. Criar testes para pré-processamento, rótulos e limiar de confiança.

### Fase 2: criar a primeira API

1. Criar um projeto FastAPI separado.
2. Adicionar um endpoint que receba uma imagem e retorne rótulo e confiança.
3. Adicionar o WebSocket para previsões contínuas.
4. Implementar a estabilização temporal no backend.

### Fase 3: criar o modo de treinamento

1. Criar desafios aleatórios no servidor.
2. Implementar níveis e pontuação.
3. Salvar cada tentativa validada.
4. Exibir progresso por letra e sequência de acertos.

### Fase 4: usuários e persistência

1. Adicionar PostgreSQL com SQLAlchemy e Alembic.
2. Implementar cadastro e login com JWT.
3. Proteger histórico e progresso por usuário.
4. Adicionar validação de entrada e limites de requisição.

### Fase 5: publicação

1. Criar Dockerfiles para frontend e backend.
2. Configurar variáveis de ambiente para banco e autenticação.
3. Publicar API, frontend e PostgreSQL.
4. Monitorar erros, latência e uso de memória.

## Tecnologias planejadas

- Frontend: React + TypeScript.
- Backend: FastAPI.
- Inferência: TensorFlow, OpenCV e MediaPipe.
- Banco: PostgreSQL.
- ORM e migrações: SQLAlchemy e Alembic.
- Autenticação: JWT com Argon2 ou bcrypt.
- Comunicação em tempo real: WebSocket.
- Voz no navegador: `SpeechSynthesis`.
- Deploy: Docker.

## Estrutura atual

```text
app_gui.py                       # Dashboard desktop principal
app_inference.py                # Inferência simples com OpenCV
train_model.py                  # Treinamento e fine-tuning
pipeline_dataset.py             # Preparação do dataset
class_labels.json               # Mapeamento de classes
handtracker_mobilenetv2.h5      # Modelo usado pelo protótipo
best_handtracker_mobilenetv2.h5  # Melhor checkpoint do treinamento
dataset/train                   # Imagens de treinamento
dataset/test                    # Imagens de teste
web_app/server.py                # API FastAPI e WebSocket de inferência
web_app/static/pages/index.html        # Página inicial/menu
web_app/static/pages/game.html         # Aprendizado e desafio
web_app/static/pages/gameover.html     # Resultado da partida
web_app/static/pages/leaderboard.html  # Ranking
web_app/static/js/app.js               # Comportamento compartilhado
web_app/static/css/style.css           # Tokens e componentes compartilhados
web_app/static/css/menu.css            # Estilos exclusivos do menu
web_app/static/css/game.css            # Estilos exclusivos da atividade
web_app/static/css/gameover.css        # Estilos exclusivos do resultado
web_app/static/css/leaderboard.css     # Estilos exclusivos do ranking
web_app/static/assets/images/signs    # Imagens de referência dos sinais
```

## Autor

João Pedro de Andrade Santos
