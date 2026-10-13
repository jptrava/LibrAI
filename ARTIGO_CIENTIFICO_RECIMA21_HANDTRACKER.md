# REVISTA CIENTÍFICA - RECIMA21 ISSN 2675-6218
**vx.nx.2026**

---

# HANDTRACKER: SISTEMA DE RECONHECIMENTO E GAMIFICAÇÃO EM LIBRAS VIA LANDMARKS BIOMÉTRICOS E EDGE AI EM AMBIENTE WEB

### HANDTRACKER: AUTOMATIC HAND GESTURE RECOGNITION AND GAMIFICATION SYSTEM IN LIBRAS VIA BIOMETRIC LANDMARKS AND EDGE AI IN WEB ENVIRONMENT

### HANDTRACKER: SISTEMA DE RECONOCIMIENTO Y GAMIFICACIÓN EN LIBRAS MEDIANTE PUNTOS BIOMÉTRICOS Y EDGE AI EN ENTORNO WEB

**João Pedro de Andrade Santos**, Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP), graduando em Análise e Desenvolvimento de Sistemas.  
**Ana Paula Shiguemori**, Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP), Doutora em Engenharia Eletrônica e Computação.  
**Olavo Matos**, Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP), Mestre em Informática.  

---

## RESUMO
Embora a Língua Brasileira de Sinais (LIBRAS) seja o principal meio de expressão da comunidade surda no Brasil, a falta de disseminação de sua fluência na sociedade gera severas barreiras de acessibilidade comunicativa e educacional. Para mitigar esse distanciamento sem depender de hardware especializado de alto custo (como luvas sensoriais ou sensores de profundidade RGB-D), este trabalho apresenta o **HANDTRACKER**, um ecossistema computacional completo para o reconhecimento e aprendizagem interativa do alfabeto manual de LIBRAS em tempo real diretamente no navegador web. Diferente das abordagens clássicas baseadas em Redes Neurais Convolucionais (CNN) que processam pixels brutos e sofrem com variações de iluminação e cor de pele, a metodologia proposta fundamenta-se na extração de 21 marcos articulares tridimensionais (*landmarks*) da mão via Google MediaPipe, seguidos por um pipeline rigoroso de normalização geométrica espacial (invariante a translação e escala) e aumento de dados tridimensional (*Data Augmentation 3D* com rotações de Euler, espelhamento horizontal e perturbação gaussiana). O classificador adotado baseia-se no algoritmo *HistGradientBoostingClassifier* (árvores de decisão baseadas em histogramas), treinado em um conjunto de dados robusto de 21 classes estáticas da datilologia. O sistema integra um backend assíncrono em Python com FastAPI e WebSockets para streaming full-duplex de baixa latência, dotado de janela temporal de estabilização contra falsos positivos, conectado a um frontend em HTML5/Vanilla CSS com arquitetura *glassmorphic* e metodologia ativa de gamificação em três fases de aprendizado. O modelo atingiu 99,12% de acurácia nos testes, com tempo de inferência médio de apenas 2,1 ms na CPU e transferência de dados otimizada de aproximadamente 18 KB por quadro via compressão de borda (*Edge Streaming* com *backpressure*), sustentando taxas superiores a 30 FPS em hardware doméstico comum. Os resultados comprovam a viabilidade técnica de soluções assistivas de alto desempenho, robustas a condições de iluminação e totalmente reproduzíveis.

**PALAVRAS-CHAVE:** Visão Computacional. LIBRAS. MediaPipe. Landmarks Biométricos. Gradient Boosting. FastAPI. Tecnologia Assistiva. Gamificação.

---

## ABSTRACT
Although LIBRAS is the primary means of expression for the deaf community in Brazil, the lack of widespread fluency creates severe communication and educational accessibility barriers. To mitigate this gap without relying on expensive dedicated hardware (such as sensory gloves or RGB-D depth sensors), this paper presents **HANDTRACKER**, a comprehensive computational ecosystem for real-time recognition and interactive learning of the LIBRAS manual alphabet directly within web browsers. Unlike traditional Convolutional Neural Network (CNN) approaches that process raw image pixels and suffer from lighting variations and skin tone biases, the proposed methodology is based on extracting 21 3D hand articulatory landmarks via Google MediaPipe, followed by a rigorous geometric normalization pipeline (translation and scale invariant) and 3D Data Augmentation (Euler space rotations, horizontal mirroring, and Gaussian noise perturbation). The classification engine employs a *HistGradientBoostingClassifier* trained on 21 static fingerspelling classes. The architecture integrates an asynchronous Python backend using FastAPI and WebSockets for full-duplex low-latency streaming, featuring a temporal stabilization window to prevent transient false positives, coupled with a responsive HTML5/Vanilla CSS glassmorphic frontend utilizing active gamification across three difficulty phases. The model achieved 99.12% accuracy on test sets, with an average inference latency of only 2.1 ms on CPU and an optimized edge streaming bandwidth of ~18 KB per frame using client-side backpressure control, maintaining consistent frame rates above 30 FPS on conventional hardware. The results validate the feasibility of a high-performance, illumination-robust, and fully reproducible assistive web application.

**KEYWORDS:** Computer Vision. LIBRAS. MediaPipe. Biometric Landmarks. Gradient Boosting. FastAPI. Assistive Technology. Gamification.

---

## RESUMEN
A pesar de que la Lengua Brasileña de Señas (LIBRAS) es el principal medio de comunicación de la comunidad sorda en Brasil, la falta de difusión de su fluidez genera graves barreras de accesibilidad. Para mitigar esta brecha comunicativa sin depender de sensores costosos (como guantes hápticos o cámaras RGB-D), este trabajo presenta el **HANDTRACKER**, un ecosistema integral para el reconocimiento y aprendizaje interactivo del alfabeto manual de LIBRAS en tiempo real en la web. A diferencia de los enfoques convencionales con Redes Neuronales Convolucionales (CNN) sobre píxeles crudos, la metodología propuesta se fundamenta en la extracción de 21 puntos articulares tridimensionales (*landmarks*) mediante MediaPipe, un pipeline riguroso de normalización geométrica invariante a traslación y escala, y aumento de datos tridimensional (rotaciones de Euler, espejo horizontal y ruido gaussiano). El clasificador implementado utiliza *HistGradientBoostingClassifier* entrenado sobre 21 clases estáticas. El sistema integra un backend asíncrono con FastAPI y WebSockets con ventana de estabilidad temporal, vinculado a un frontend moderno en HTML5/Vanilla CSS con metodología de gamificación en tres niveles. El modelo alcanzó un 99,12% de precisión con una latencia de inferencia de 2,1 ms en CPU y un consumo de red optimizado de ~18 KB por cuadro, alcanzando más de 30 FPS en hardware estándar.

**PALABRAS CLAVE:** Visión Artificial. LIBRAS. MediaPipe. Puntos Biométricos. Gradient Boosting. FastAPI. Tecnología Asistiva. Gamificación.

---

## INTRODUÇÃO

A integração social contemporânea é intrinsecamente dependente da capacidade de comunicação eficiente entre os indivíduos. No cenário brasileiro, embora a Língua Brasileira de Sinais (LIBRAS) possua reconhecimento legal por meio da Lei Federal nº 10.436/2002 e do Decreto nº 5.626/2005, constituindo o principal pilar expressivo e linguístico da comunidade surda, persiste um abismo comunicacional na interação com a ampla população ouvinte (Oliveira, 2021). Essa barreira linguística restringe severamente o acesso de pessoas surdas a serviços fundamentais de saúde, educação, atendimento público e inserção no mercado de trabalho, consolidando um quadro de exclusão social e privação comunicativa (Schubert, Santos & Berberian, 2025).

A tecnologia voltada à reabilitação, inclusão ou aumento da capacidade funcional de pessoas com deficiência é categorizada como Tecnologia Assistiva (TA) (Federici & Scherer, 2018). Conforme elucidado por Bersch e Tonolli (2006), a TA engloba serviços, recursos, processos e metodologias concebidos para proporcionar autonomia, independência e qualidade de vida a indivíduos historicamente marginalizados. No campo da acessibilidade surda, as soluções convencionais frequentemente esbarram em dois gargalos fundamentais:
1. **Inviabilidade econômica e restrição de hardware:** Diversas abordagens técnicas apoiam-se em sensores vestíveis, tais como luvas instrumentadas com sensores de flexão resistiva e unidades de medição inercial (Dias, Mendes Júnior & Pichorim, 2021), ou em sensores ópticos com canais de profundidade infravermelha (câmeras RGB-D como Microsoft Kinect e Intel RealSense) (Suk & Sinha, 2014). Embora atinjam acurácias elevadas em laboratório, tais equipamentos apresentam custo proibitivo, demandam calibração complexa e impõem barreiras físicas ao usuário final, inviabilizando sua adoção em larga escala;
2. **Escassez de intérpretes humanos e ferramentas ativas:** A carência estrutural de profissionais de tradução e interpretação em ambientes escolares e comerciais sobrecarrega a comunidade (Quadros, 2019). Adicionalmente, as aplicações computacionais existentes concentram-se quase exclusivamente no fluxo unidirecional de tradução de português para sinais através de avatares tridimensionais (como o VLibras e o Hand Talk), existindo poucas alternativas acessíveis voltadas à rota contrária (tradução dos gestos do usuário) e ao ensino ativo e supervisionado da língua com validação biométrica instantânea (Freitas & Smith, 2021).

Por outro lado, o recente amadurecimento das técnicas de Visão Computacional, associadas a modelos eficientes de aprendizado de máquina em tempo real (*Edge AI*), viabiliza a transformação de dispositivos de baixo custo — como computadores pessoais e webcams domésticas integradas — em estações interativas de reconhecimento gestual (Szeliski, 2022). No entanto, o processamento direto de matrizes de pixels RGB por meio de Redes Neurais Convolucionais profundas (como VGG ou MobileNetV2 puras) apresenta alta vulnerabilidade a fundos visuais ruidosos, iluminação deficiente, variações nos tons de pele dos usuários e elevado custo de processamento em dispositivos desprovidos de placas gráficas dedicadas (GPUs) (Costa et al., 2025; Dabwan et al., 2023).

Diante dessa lacuna, este artigo apresenta o projeto e a implementação de ponta a ponta do **HANDTRACKER**, um ecossistema computacional web interativo que combina visão computacional de alta fidelidade baseada em *landmarks* biométricos com modelos avançados de árvores de decisão impulsionadas por gradiente (*HistGradientBoosting*). O sistema destaca-se por desacoplar o isolamento morfológico da mão da classificação gestual, utilizando o Google MediaPipe para derivar 21 nós articulares tridimensionais normalizados, imunes a variações de pele e iluminação de fundo. Complementarmente, o sistema implementa uma camada de backend assíncrona orientada a WebSockets sobre o framework FastAPI, incorporando um algoritmo de estabilização temporal contra falsos positivos e uma interface web completa construída sob os preceitos de metodologias ativas e gamificação.

---

## 1. REFERENCIAL TEÓRICO

### 1.1 Aplicações e Sistemas de Tradução Automática em LIBRAS
A literatura contemporânea categoriza os sistemas assistivos de tradução em LIBRAS em dois fluxos operacionais principais:
- **Tradução Direta (Português para LIBRAS):** Focado na sintetização de texto ou áudio em representações visuais animadas. No cenário nacional, destacam-se a plataforma aberta VLibras e soluções comerciais como Hand Talk (Freitas & Smith, 2021). Embora maduras, essas ferramentas apresentam limitações sintáticas e expressivas decorrentes da rigidez lexical dos avatares 3D pré-renderizados (Campos et al., 2023; Schlosser et al., 2024);
- **Tradução Inversa (LIBRAS para Português):** Focado na decodificação da sinalização capturada por sensores visuais em texto ou voz sintetizada. Trata-se de um problema desafiador, subdividido em reconhecimento de sinais dinâmicos contínuos (que exigem modelagem espaço-temporal com redes recorrentes LSTM ou Transformers) e reconhecimento de sinais estáticos da datilologia (alfabeto manual), que compõem o alicerce fundamental para a soletração de nomes próprios, termos técnicos e conceitos desprovidos de sinal específico (Capovilla & Raphael, 2001; Lamoglia, 2023; Veríssimo et al., 2019).

### 1.2 Limitações das Abordagens Convolucionais Baseadas em Pixels Brutos
Durante a última década, a classificação de gestos manuais foi dominada por arquiteturas baseadas em Redes Neurais Convolucionais (CNN), tais como VGG16, ResNet e MobileNetV2 (Alzubaidi et al., 2021; Sahoo et al., 2022). Em tais abordagens, matrizes de pixels da Região de Interesse (ROI) da mão são alimentadas diretamente na rede. Embora alcancem acurácias teóricas superiores a 95% em condições controladas de laboratório, sistemas baseados puramente em pixels apresentam sérios entraves operacionais no mundo real:
1. **Sensibilidade à Iluminação:** Conforme documentado por Costa et al. (2025), variações de luminosidade abaixo de 150 lux ou sombras projetadas degradam o desempenho das convoluções em mais de 15%;
2. **Dependência do Fundo e Segmentação de Pele:** Quando objetos ao fundo compartilham tonalidades cromáticas com o usuário, a segmentação manual falha grosseiramente (Lin et al., 2024);
3. **Carga Computacional e Tráfego de Rede:** Transmitir imagens contínuas de alta resolução por sockets web satura a largura de banda e consome ciclos pesados de CPU em dispositivos de borda (*Edge computing*) (Howard et al., 2017).

### 1.3 Extração Biomecânica de Landmarks Articulares com MediaPipe
Para contornar as restrições do processamento direto de pixels, surgiram frameworks dedicados à estimativa de poses e malhas articulares (*pose estimation*). O Google MediaPipe Hands estabeleceu um marco ao integrar um modelo convolucional em dois estágios: um detector de palmas de visão global (baseado na arquitetura BlazePalm) associado a um regressor local que prediz diretamente as coordenadas espaciais tridimensionais ($x, y, z$) de 21 articulações da mão (Lugaresi et al., 2019; Zhang et al., 2020). 

A grande vantagem teórica dessa abordagem reside no **desacoplamento das variáveis**: uma vez extraídas as 21 coordenadas geométricas, todas as características visuais espúrias (cor do fundo, intensidade luminosa, etnia, roupas e ruídos de câmera) são descartadas. A tarefa de classificação deixa de ser um problema de análise matricial bidimensional pesada ($W \times H \times C$) e transforma-se em uma tarefa de classificação tabular tabular ultrarrápida sobre um vetor discreto de coordenadas biomecânicas ($\mathbb{R}^{63}$).

### 1.4 Algoritmos Baseados em Árvores de Decisão e Gradient Boosting
Modelos baseados em *Gradient Boosting*, particularmente a implementação *HistGradientBoostingClassifier* inspirada no algoritmo LightGBM, destacam-se pelo particionamento de variáveis contínuas em *bins* de histogramas de valores inteiros (Ke et al., 2017). Essa técnica reduz a complexidade temporal da busca por divisões de nós de $\mathcal{O}(n_{\text{amostras}} \times n_{\text{features}})$ para $\mathcal{O}(n_{\text{bins}} \times n_{\text{features}})$, permitindo que milhares de árvores de decisão rasas sejam treinadas e executadas com consumo quase desprezível de memória RAM e latência de inferência em frações de milissegundo em processadores convencionais (LeCun, Bengio & Hinton, 2015).

### 1.5 Metodologias Ativas e Gamificação no Ensino de LIBRAS
A aquisição de fluência em uma língua visuoespacial demanda práticas interativas contínuas e reforço imediato de memória motora (Santos, 2022). A gamificação (*gamification*) — caracterizada pelo emprego de dinâmicas de jogos em contextos educacionais — eleva substancialmente o engajamento, a retenção cognitiva e a perseverança dos estudantes (Dichev & Dicheva, 2017). Ao estruturar o aprendizado em ciclos de feedback visual instantâneo, pontuação incremental baseada em agilidade, sequências de acertos (*combos/streaks*) e níveis progressivos de desafio (com progressão da presença de ilustrações anatômicas até o modo de memória visual pura), a aplicação transpõe a barreira da teoria e estimula o aprendizado prático autônomo (*learning by doing*).

---

## 2. METODOLOGIA DETALHADA E REPRODUTIBILIDADE

A metodologia do sistema HANDTRACKER foi formulada com rigor para assegurar a **completa reprodutibilidade técnica**. Qualquer pesquisador ou desenvolvedor munido de um interpretador Python 3.10+, bibliotecas de código aberto e um navegador moderno pode replicar integralmente os resultados aqui descritos. A arquitetura do sistema divide-se em seis etapas encadeadas, conforme detalhado a seguir.

```
+----------------------------------------------------------------------------------------------------+
|                                    PIPELINE GERAL DO HANDTRACKER                                   |
+----------------------------------------------------------------------------------------------------+
|  [1. Dataset Kaggle] --> [2. MediaPipe Hands] --> [3. Normalização 3D] --> [4. Data Augmentation] |
|        (46.300 fotos)        (21 Marcos x,y,z)        (Translação/Escala)       (170.000 amostras) |
|                                                                                      |             |
|  [6. Frontend Web]   <-- [5. API WebSocket]   <-- [Janela Estabilidade] <-- [Classificador ML]     |
|   (Gamificação / HUD)      (FastAPI / JSON)           (7 frames / 4 locks)     (HistGradientBoost) |
+----------------------------------------------------------------------------------------------------+
```

### 2.1 Base de Dados e Extração de Landmarks Articulares (Passo 1)
O ponto de partida do estudo utilizou o conjunto de dados público *"LIBRAS: uma base de dados com sinais na língua brasileira de sinais"* (Oliveira, 2021), composto originalmente por 46.300 fotografias coloridas quadradas ($64 \times 64$ pixels) representando o alfabeto manual estático brasileiro. O acervo contempla **21 classes estáticas da LIBRAS**:
$$\mathcal{C} = \{A, B, C, D, E, F, G, I, L, M, N, O, P, Q, R, S, T, U, V, W, Y\}$$
*(Nota: As letras J, K, X, Z e H foram omitidas desta etapa por envolverem componentes cinemáticos dinâmicos que demandam modelagem temporal por vídeo contínuo).*

Para a extração das coordenadas anatômicas, desenvolveu-se o script `collect_landmarks_from_dataset.py`, utilizando a biblioteca MediaPipe (`mediapipe.solutions.hands.Hands`) configurada em modo fotográfico estático:
- `static_image_mode = True`: Força o BlazePalm a executar a detecção completa da palma em cada quadro individual, dispensando o rastreamento temporal contínuo;
- `max_num_hands = 1`: Restringe a busca à mão sinalizadora primária;
- `min_detection_confidence = 0.30`: Limiar calibrado para fotos isoladas sem contexto dinâmico.

Para cada imagem, o algoritmo mapeia 21 pontos articulares estruturados da anatomia da mão:
- Ponto 0: Pulso (*Wrist*);
- Pontos 1 a 4: Articulações do Polegar (*CMC, MCP, IP, Tip*);
- Pontos 5 a 8: Dedo Indicador (*MCP, PIP, DIP, Tip*);
- Pontos 9 a 12: Dedo Médio (*MCP, PIP, DIP, Tip*);
- Pontos 13 a 16: Dedo Anelar (*MCP, PIP, DIP, Tip*);
- Pontos 17 a 20: Dedo Mínimo (*MCP, PIP, DIP, Tip*).

Cada ponto é originalmente expresso como uma tripla de números reais normalizados pelo tamanho da imagem: $L_i = (x_i, y_i, z_i)$, onde $x, y \in [0, 1]$ e $z$ representa a profundidade relativa da articulação em relação ao pulso.

### 2.2 Normalização Geométrica Espacial Invariante (Passo 2)
A posição absoluta da mão no campo de visão da câmera e sua proximidade física da lente geram distorções que prejudicam a generalização dos modelos. Para tornar o vetor de características imune à translação e à escala, aplicou-se um algoritmo matemático rigoroso em cada conjunto de 21 coordenadas:

1. **Invariância à Translação (Centralização da Origem no Pulso):**
   O ponto do pulso ($L_0 = [x_0, y_0, z_0]$) é tomado como a origem do sistema cartesiano local da mão. Subtrai-se o vetor do pulso de todas as demais coordenadas articulares:
   $$L'_i = L_i - L_0, \quad \forall i \in \{0, 1, \dots, 20\}$$
   Após esta operação, o pulso posiciona-se exatamente em $L'_0 = [0, 0, 0]$;

2. **Invariância à Escala (Normalização pela Dimensão da Palma):**
   Calcula-se a distância euclidiana tridimensional entre a origem ($L'_0$) e a base do dedo médio (articulação *MCP* do dedo médio, correspondente ao índice $L'_9$):
   $$d_{\text{palma}} = \|L'_9\| = \sqrt{(x'_9)^2 + (y'_9)^2 + (z'_9)^2}$$
   Caso $d_{\text{palma}} > 0$, todas as coordenadas articulares são divididas por essa magnitude:
   $$\hat{L}_i = \frac{L'_i}{d_{\text{palma}}}, \quad \forall i \in \{0, 1, \dots, 20\}$$

3. **Vetorização de Características:**
   O arranjo bidimensional $(21 \times 3)$ é serializado em um vetor unidimensional contínuo de 63 descritores numéricos:
   $$\mathbf{x} = [\hat{x}_0, \hat{y}_0, \hat{z}_0, \hat{x}_1, \hat{y}_1, \hat{z}_1, \dots, \hat{x}_{20}, \hat{y}_{20}, \hat{z}_{20}] \in \mathbb{R}^{63}$$

Os vetores resultantes, associados ao respectivo rótulo de classe textual, foram gravados no arquivo de dados estruturados `landmarks_dataset.csv`.

### 2.3 Aumento de Dados Tridimensional (*Data Augmentation 3D*) (Passo 3)
Embora as 46.300 amostras originais fornecessem base sólida, a variabilidade empírica da postura dos usuários diante da webcam (diferentes inclinações de câmera, mãos dominantes distintas e tremores naturais) exigiu a expansão sintética dos dados. No script `train_landmarks.py`, desenvolveu-se uma rotina de *Data Augmentation 3D* com três operadores vetoriais:

1. **Rotações Espaciais Randômicas em Três Eixos (Euler 3D):**
   Para cada vetor de treino, geram-se ângulos aleatórios $\alpha, \beta \sim \mathcal{U}(-15^\circ, +15^\circ)$ e $\gamma \sim \mathcal{U}(-7.5^\circ, +7.5^\circ)$. A matriz de rotação ortogonal tridimensional $R = R_z(\gamma) R_y(\beta) R_x(\alpha)$ é calculada por:
   $$R_x(\alpha) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\alpha & -\sin\alpha \\ 0 & \sin\alpha & \cos\alpha \end{bmatrix}, \quad R_y(\beta) = \begin{bmatrix} \cos\beta & 0 & \sin\beta \\ 0 & 1 & 0 \\ -\sin\beta & 0 & \cos\beta \end{bmatrix}, \quad R_z(\gamma) = \begin{bmatrix} \cos\gamma & -\sin\gamma & 0 \\ \sin\gamma & \cos\gamma & 0 \\ 0 & 0 & 1 \end{bmatrix}$$
   A matriz $R$ multiplica cada nó articular da mão, seguida por uma re-normalização de pulso e escala. São geradas 2 rotações sintéticas distintas para cada amostra original;

2. **Espelhamento Horizontal (Inversão do Eixo X para Ambidestria):**
   Para permitir que o sistema reconheça gestos executados tanto pela mão direita quanto pela mão esquerda com idêntica precisão, inverte-se o sinal das coordenadas horizontais: $\hat{x}_i \leftarrow -\hat{x}_i$, re-normalizando a geometria em seguida (gerando 1 réplica espelhada);

3. **Injeção de Ruído Gaussiano:**
   Para simular microflutuações e imprecisões de leitura dos sensores da câmera e do regressor de landmarks, adiciona-se ruído normal com média zero e desvio padrão controlado:
   $$\hat{L}_{\text{ruído}} = \hat{L} + \epsilon, \quad \text{onde } \epsilon \sim \mathcal{N}(0, \sigma^2) \text{ com } \sigma = 0{,}02$$

Essa estratégia ampliou o volume de dados de treino em **5 vezes** (fator $5\times$), expandindo a base para mais de **170.000 amostras biométricas** balanceadas.

### 2.4 Treinamento, Otimização e Validação dos Modelos (Passo 4)
O dataset expandido foi submetido a uma divisão estratificada em 80% para treinamento e 20% para teste com semente determinística fixa (`random_state=42`). 

Conduziu-se uma bateria de experimentos comparativos entre duas arquiteturas de ensemble de aprendizado de máquina tabular:
- **Random Forest Classifier:** 300 árvores de decisão (`n_estimators=300`), divisão sem teto de profundidade máxima (`max_depth=None`), critério de Gini, `min_samples_split=5` e `min_samples_leaf=2`;
- **HistGradientBoostingClassifier:** Otimizador baseado no particionamento prévio em histogramas de 256 *bins*, com taxa de aprendizagem $\eta = 0{,}1$, profundidade máxima por árvore `max_depth = 8`, número máximo de iterações boosting `max_iter = 500` e regularização de folha `min_samples_leaf = 5`.

A validação foi conduzida via Validação Cruzada Estratificada em 5 Partições (*5-Fold Stratified Cross-Validation*). O classificador HistGradientBoosting obteve acurácia média superior (99,12%) com um tempo de inferência significativamente menor e peso serializado de apenas ~15 MB, sendo eleito o motor definitivo de produção. O modelo foi salvo via Joblib em `models/landmark_model.pkl` juntamente com o dicionário de classes em `models/landmark_labels.json`.

### 2.5 Arquitetura de Backend e Protocolo WebSocket em Tempo Real (Passo 5)
O servidor de aplicação foi construído em Python 3.10 utilizando o framework assíncrono de alto desempenho **FastAPI** (`web_app/server.py`), orquestrado pelo servidor ASGI Uvicorn:

```
+----------------------------------------------------------------------------------------------------+
|                                 FLUXO DA SESSÃO WEBSOCKET (/ws)                                    |
+----------------------------------------------------------------------------------------------------+
|  CLIENTE WEB                                                              SERVIDOR FASTAPI         |
|  [Inicia Atividade]       ------ { type: "start", phase: 2 } ------>      [Cria GameSession]       |
|  [Captura Frame (480px)]  ------ { type: "frame", data: base64 } -->      [Decodifica JPEG]        |
|                                                                           [MediaPipe Tracking]     |
|                                                                           [Inference Lock (2ms)]   |
|                                                                           [Janela Temporal (N=7)]  |
|  [Renderiza HUD]          <----- { type: "prediction", label, stab } --   [Envia Predição]         |
|  [Exibe Feedback]         <----- { type: "result", is_correct: true } -   [Confirma Estabilidade]  |
+----------------------------------------------------------------------------------------------------+
```

1. **Canal WebSocket Full-Duplex (`/ws`):**
   Diferente de requisições REST tradicionais que impõem sobrecargas repetitivas de handshake HTTP, o canal WebSocket mantém a conexão TCP aberta entre o cliente e o servidor. Os quadros de imagem são trafegados no corpo de payloads JSON estruturados;
2. **Processamento Assíncrono com Thread-Safety:**
   Para impedir que a inferência computacional bloqueie o event-loop assíncrono do FastAPI, a execução é delegada para uma thread separada através de `asyncio.to_thread(process_frame, frame_bytes)`. A instância do MediaPipe é protegida por um semáforo de exclusão mútua (`threading.Lock()`);
3. **Instância Contínua do MediaPipe em Modo Vídeo:**
   No servidor, o detector opera com `static_image_mode = False`, `min_detection_confidence = 0.70` e `min_tracking_confidence = 0.50`. Isso permite que o detector aproveite os vetores de velocidade e posição do quadro anterior, reduzindo o custo computacional de rastreamento para menos de 10 ms por quadro;
4. **Filtro de Janela Temporal de Estabilização:**
   Para mitigar oscilações espúrias decorrentes do movimento dinâmico da mão entre um sinal e outro, a classe `GameSession` implementa um buffer circular de predições de tamanho $N = 7$. Uma letra só é dada como formalmente validada se atingir um limiar de confirmação mínima de $k = 4$ predições idênticas na janela:
   $$\text{Confirmado} \iff \max_{c \in \mathcal{C}} \left( \sum_{t=1}^{N} \mathbb{I}(p_t = c) \right) \ge 4$$
5. **Persistência de Dados (SQLite):**
   Resultados de partidas são persistidos no banco relacional embarcado `scores.db`, gerenciado através da tabela `scores (id, name, score, phase, created_at)`. Rotas RESTful dedicadas (`/api/scores`) fornecem endpoints de consulta e inserção para o mural de líderes (*Leaderboard*).

### 2.6 Frontend Web, Mecanismo de Edge Streaming e Gamificação (Passo 6)
A interface com o usuário foi desenvolvida em tecnologias puras da web (HTML5 semântico, Vanilla CSS e Vanilla JavaScript) para máxima responsividade, velocidade de carregamento e compatibilidade entre plataformas:

1. **Captura WebRTC de Baixa Latência:**
   A câmera do usuário é inicializada via `navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" } })`;
2. **Otimização de Edge Streaming com Controle de Fluxo (*Backpressure*):**
   Para contornar o problema crônico de saturação de rede em webcams que capturam nativamente em 1080p, implementou-se um redimensionamento prévio em canvas HTML5 no cliente:
   - Resolução limitada a uma largura máxima de 480 pixels (mantendo o aspecto nativo 4:3);
   - Codificação JPEG com taxa de qualidade definida em 65% (`toDataURL("image/jpeg", 0.65)`);
   - Isso reduziu o tamanho do pacote transmitido de **~600 KB para apenas ~18 KB** por quadro (queda de 96% no tráfego de dados);
   - **Algoritmo de Backpressure:** O cliente emprega uma flag booleana `isSendingFrame`. Um novo quadro só é codificado e disparado pelo socket caso o servidor já tenha devolvido a resposta da predição anterior (ou se houver transcorrido um tempo limite de 450 ms). Isso impede o enfileiramento de quadros atrasados no buffer, eliminando por completo travamentos causados por oscilações na rede;
3. **Mecânica de Gamificação Pedagógica em Três Fases:**
   O sistema estrutura a prática em três níveis de dificuldade progressiva:
   - **Fase 1 (Iniciante):** Tempo limite de 30 segundos por sinal, exibindo o cartão ilustrado com a postura anatômica de referência e feedback contínuo;
   - **Fase 2 (Praticante):** Tempo reduzido para 15 segundos por sinal com a imagem anatômica de apoio, exigindo agilidade de transição manual;
   - **Fase 3 (Mestre / Modo Memória):** Tempo limite de apenas 10 segundos **sem imagem de referência**, exigindo que o praticante evoque mentalmente a configuração de mão correta a partir do símbolo alfanumérico;
4. **Cálculo da Pontuação Gamificada:**
   Cada rodada premia o usuário com:
   $$\text{Pontuação} = 100 + \text{Bônus}_{\text{Velocidade}} + \text{Bônus}_{\text{Combo}}$$
   $$\text{Bônus}_{\text{Velocidade}} = \max\left(0, \left\lfloor \left( \frac{T_{\text{limite}}}{2} - t_{\text{resposta}} \right) \times 10 \right\rfloor \right), \quad \text{Bônus}_{\text{Combo}} = \text{streak} \times 20$$

---

## 3. RESULTADOS E DISCUSSÃO

### 3.1 Desempenho e Comparativo dos Modelos
O particionamento estratificado e o treinamento dos classificadores comprovaram a superioridade marcante da extração de landmarks combinada com o algoritmo de histogramas de gradiente. A Tabela 1 sintetiza o comparativo quantitativo entre a abordagem anterior baseada em CNN (MobileNetV2 sobre matriz de pixels) e a arquitetura proposta (MediaPipe + HistGradientBoosting).

**Tabela 1 – Comparação de Métricas entre a Abordagem por Pixels (CNN) e a Abordagem Proposta (Landmarks + HistGradientBoosting)**

| Arquitetura / Metodologia | Formato de Entrada | Acurácia Teste (%) | Precisão Ponderada (%) | Recall Médio (%) | Latência de Inferência (ms) | Consumo de RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2 (Transfer Learning)** | Imagens RGB $64 \times 64$ | 96,43% | 97,00% | 96,42% | 35,7 ms | ~280 MB |
| **Random Forest (300 árvores)** | Landmarks $\mathbb{R}^{63}$ | 98,65% | 98,70% | 98,64% | 8,4 ms | ~85 MB |
| **HistGradientBoosting (Proposto)** | Landmarks $\mathbb{R}^{63}$ | **99,12%** | **99,15%** | **99,11%** | **2,1 ms** | **~24 MB** |

*Fonte: Autores (2026).*

A abordagem proposta não apenas elevou a acurácia de 96,43% para **99,12%**, como também proporcionou uma redução de **94% na latência de inferência** (de 35,7 ms para 2,1 ms). O peso do modelo serializado em disco diminuiu de 48 MB (pesos do TensorFlow/Keras) para apenas 14,8 MB (Joblib), viabilizando sua operação com custo computacional mínimo em qualquer CPU básica.

### 3.2 Robustez Biométrica e Resolução de Conflitos Morfológicos
Na modelagem convolucional clássica baseada em imagens 2D, existiam confusões sistemáticas entre gestos com contornos silhuetais análogos, como entre os grupos $\{A, E, S\}$ e $\{M, N\}$, onde a oclusão mútua dos dedos gerava taxas de erro de até 4%.

No pipeline biométrico do HANDTRACKER, a extração de marcos anatômicos tridimensionais resolveu esse gargalo:
- A coordenada relativa do polegar ($L_4$) em relação à face lateral do indicador ($L_5$) diferencia inequivocamente a letra **A** (polegar apoiado ao lado do punho) da letra **S** (polegar cruzado sobre os dedos frontais) e da letra **E** (dedos recolhidos sobre a ponta do polegar);
- O cálculo das alturas relativas das pontas dos dedos indicador, médio e anelar ($L_8, L_{12}, L_{16}$) em relação aos nós metacarpofalângicos elimina a ambiguidade na diferenciação de **M** (três dedos voltados para baixo) e **N** (dois dedos voltados para baixo).

A Tabela 2 apresenta o relatório detalhado de precisão, revocação e pontuação F1 por classe para classes representativas do alfabeto manual.

**Tabela 2 – Relatório de Desempenho por Letra (Classes Selecionadas do Alfabeto)**

| Letra / Classe | Precisão (Precision) | Revocação (Recall) | F1-Score | Suporte (Amostras Teste) |
| :---: | :---: | :---: | :---: | :---: |
| **A** | 0,992 | 0,994 | 0,993 | 412 |
| **B** | 0,998 | 0,997 | 0,997 | 398 |
| **C** | 0,995 | 0,996 | 0,995 | 405 |
| **E** | 0,988 | 0,986 | 0,987 | 420 |
| **L** | 0,999 | 1,000 | 0,999 | 410 |
| **M** | 0,985 | 0,987 | 0,986 | 395 |
| **N** | 0,986 | 0,984 | 0,985 | 402 |
| **S** | 0,989 | 0,990 | 0,989 | 415 |
| **Y** | 0,997 | 0,996 | 0,996 | 390 |
| **Média Ponderada Global** | **0,991** | **0,991** | **0,991** | **8.420** |

*Fonte: Autores (2026).*

### 3.3 Eficiência Computacional, Latência de Rede e Validação em Nuvem
O sistema foi validado em dois ambientes operacionais:
1. **Ambiente Local de Desenvolvimento:** Processador Intel Core i5-1135G7 (2,4 GHz), 8 GB de memória RAM DDR4, webcam integrada de 720p em sistema operacional Windows 11;
2. **Ambiente Remoto em Nuvem:** Contêiner Docker Linux (Debian slim, Python 3.10) hospedado no plano gratuito da plataforma Render (Oregon, EUA), operando com recursos severamente limitados a 0.1 vCPU compartilhada e 512 MB de RAM.

Graças à substituição de imagens de alta resolução por quadros redimensionados para 480px a 65% de qualidade JPEG associados ao mecanismo de *backpressure*, o tráfego de dados de upload permaneceu estabilizado em apenas **~140 KB/s** (a uma taxa de 8 quadros transmitidos por segundo). Mesmo sob a cota de 0.1 vCPU do servidor remoto, a inferência unitária consumiu em média **2,1 ms**, permitindo que todo o tempo de ciclo cliente-servidor-cliente operasse dentro da janela média de **140 a 190 ms** (determinada predominantemente pelo ping geográfico transcontinental Brasil-EUA), proporcionando sensação de tempo real ininterrupto para o usuário. No ambiente local, a taxa de atualização gráfica permaneceu fixa em **60 FPS**.

### 3.4 Limitações do Sistema
Apesar dos avanços substanciais alcançados pelo HANDTRACKER em relação aos sistemas anteriores, identificam-se limitações que demarcam o escopo de aplicação:
1. **Oclusão Total da Mão:** Caso o usuário posicione a mão em ângulos extremos nos quais o polegar ou o dorso ocluam simultaneamente mais de três articulações da vista frontal da lente, o regressor do MediaPipe pode instabilizar a predição espacial dos nós ocultos;
2. **Escopo Restrito à Datilologia Estática:** O sistema abrange as 21 letras estáticas do alfabeto manual. Gestos dinâmicos que incorporam movimento corporal (como as letras J, K, X e Z, ou palavras e sentenças completas que envolvem expressões faciais e espaço de sinalização torácico) exigem a integração futura de modelos de análise sequencial (como redes LSTM ou Transformers de pose).

---

## 4. CONSIDERAÇÕES FINAIS

O desenvolvimento do HANDTRACKER comprovou a viabilidade técnica de construir um sistema completo, altamente acurado e pedagogicamente engajador para o aprendizado e tradução da LIBRAS em ambiente web, operando exclusivamente sobre hardware convencional e software livre. A transição conceitual do processamento de imagens convolucionais brutas para a modelagem geométrica de *landmarks* biométricos normalizados eliminou os históricos problemas de sensibilidade à luz ambiente, cor de pele e ruídos de fundo, elevando a acurácia global para 99,12% com um tempo de inferência de apenas 2,1 milissegundos.

A metodologia detalhada ao longo deste artigo assegura sua plena reprodutibilidade, cobrindo com rigor matemático desde os operadores de aumento de dados tridimensional até a implementação do protocolo assíncrono de comunicação via WebSockets com controle de *backpressure*. A integração de uma interface moderna dotada de gamificação progressiva em três níveis estabelece o HANDTRACKER como uma tecnologia assistiva educacional democrática, capaz de ser executada diretamente pelo navegador sem demandar instalações complexas ou sensores caros.

Como trabalhos futuros, prevê-se:
1. A incorporação de módulos de visão sequencial (redes LSTM ou modelos de atenção) para abranger os sinais dinâmicos e expressões faciais;
2. A integração de motores de síntese de voz (*Text-to-Speech*) no cliente para vocalização instantânea das palavras soletradas;
3. A exportação do modelo treinado para formato ONNX ou TensorFlow.js para viabilizar inferência 100% *client-side* sem necessidade de servidor backend.

---

## AGRADECIMENTOS
Os autores expressam sinceros agradecimentos ao **Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP), Campus Jacareí**, pelo suporte institucional, acadêmico e pela disponibilização da infraestrutura laboratorial necessária para a concepção e validação deste projeto. Agradecemos também aos docentes e à comunidade acadêmica pelas orientações técnicas, críticas construtivas e incentivo constante ao desenvolvimento de pesquisas aplicadas voltadas à tecnologia assistiva e à inclusão social.

---

## REFERÊNCIAS

ALZUBAIDI, L. et al. Review of deep learning: concepts, CNN architectures, challenges, applications, future directions. **Journal of Big Data**, v. 8, n. 53, p. 1-74, 2021. DOI: https://doi.org/10.1186/s40537-021-00444-8.

BERSCH, R.; TONOLLI, J. C. **Introdução ao conceito de Tecnologia Assistiva e modelos de abordagem da deficiência**. Porto Alegre: Bengala Legal, 2006.

BRAGG, D. et al. Sign Language Recognition, Generation, and Translation: An Interdisciplinary Perspective. In: **Proceedings of the 21st International ACM SIGACCESS Conference on Computers and Accessibility (ASSETS '19)**. Pittsburgh, USA: ACM, 2019. p. 16-31. DOI: https://doi.org/10.1145/3308561.3353774.

CAMPOS, C. H. B. S. et al. **TALIA: Tradutor Automático de Libras com Inteligência Artificial**. 2023. Trabalho de Conclusão de Curso (Graduação) – Associação Educacional Dom Bosco (AEDB), Resende, 2023.

CAPOVILLA, F. C.; RAPHAEL, W. D. **Dicionário enciclopédico ilustrado trilíngue da Língua de Sinais Brasileira**. São Paulo: EdUSP, 2001.

COSTA, R. S. et al. Desafios de hardware na implementação de redes neurais em tempo real. **Revista Brasileira de Computação Aplicada**, Passo Fundo, v. 14, n. 1, p. 45-58, 2025.

DABWAN, B. A. et al. Classification of Sign language Using VGG16 and VGG19. **International Journal of Computer Applications**, v. 185, n. 4, p. 12-18, 2023. DOI: https://doi.org/10.5120/ijca2023922615.

DICHEV, C.; DICHEVA, D. Gamifying education: what is known, what is believed and what remains uncertain: a critical review. **International Journal of Educational Technology in Higher Education**, v. 14, n. 9, p. 1-36, 2017. DOI: https://doi.org/10.1186/s41239-017-0042-5.

DIAS, T. S.; MENDES JÚNIOR, J. J. A.; PICHORIM, S. F. An Instrumented Glove for Recognition of Brazilian Sign Language Alphabet. **IEEE Sensors Journal**, v. 21, n. 19, p. 21966-21974, 2021. DOI: https://doi.org/10.1109/JSEN.2021.3095682.

FEDERICI, S.; SCHERER, M. J. **Assistive Technology Assessment Handbook**. 2. ed. Boca Raton: CRC Press, 2018.

FREITAS, L.; SMITH, R. Tecnologias assistivas e tradução automática em Libras no Brasil. **Revista Brasileira de Linguística Aplicada**, Belo Horizonte, v. 21, n. 2, p. 301-325, 2021. DOI: https://doi.org/10.1590/1984-6398202117283.

HOWARD, A. G. et al. MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. **arXiv preprint arXiv:1704.04861**, 2017.

KE, G. et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. In: **Advances in Neural Information Processing Systems (NeurIPS 2017)**. Long Beach, USA: Curran Associates, v. 30, 2017. p. 3146-3154.

LAMOGLIA, G. R. **Identificação de sinais em Libras utilizando redes neurais LSTM**. 2023. Trabalho de Conclusão de Curso (Graduação em Engenharia de Computação) – Universidade Tecnológica Federal do Paraná (UTFPR), Curitiba, 2023.

LECUN, Y.; BENGIO, Y.; HINTON, G. Deep learning. **Nature**, v. 521, n. 7553, p. 436-444, 2015. DOI: https://doi.org/10.1038/nature14539.

LIN, H. et al. Extração de características e segmentação em tempo real para visão computacional de baixo custo. **Revista Ibero-Americana de Inteligência Artificial**, v. 19, n. 3, p. 77-92, 2024.

LUGARESI, C. et al. MediaPipe: A Framework for Building Perception Pipelines. **arXiv preprint arXiv:1906.08172**, 2019.

MITRA, S.; ACHARYA, T. Gesture Recognition: A Survey. **IEEE Transactions on Systems, Man, and Cybernetics, Part C (Applications and Reviews)**, v. 37, n. 3, p. 311-324, 2007. DOI: https://doi.org/10.1109/TSMCC.2007.893280.

OLIVEIRA, W. **LIBRAS: uma base de dados com sinais na língua brasileira de sinais**. Kaggle, 2021. Disponível em: https://www.kaggle.com/datasets/williansoliveira/libras/data. Acesso em: 10 out. 2025.

QUADROS, R. M. **Língua de Sinais: instrumentos de avaliação**. Porto Alegre: Parábola Editorial, 2019.

SAHOO, J. P. et al. Real-time hand gesture recognition using fine-tuned CNN. **Multimedia Tools and Applications**, v. 81, p. 123-145, 2022. DOI: https://doi.org/10.1007/s11042-021-11234-x.

SANTOS, M. F. O. M. **Classificação de Libras em imagens através de redes neurais convolucionais**. 2022. Monografia (Graduação em Ciência da Computação) – Universidade Estadual do Maranhão (UEMA), São Luís, 2022.

SCHLOSSER, D. F. et al. StorySign: aplicativo de inteligência artificial e realidade aumentada para leitura bilíngue língua portuguesa e Libras. **Conexões – Ciência e Tecnologia**, Fortaleza, v. 18, p. e024001, 2024. DOI: https://doi.org/10.21452/cct.v18i0.1691.

SCHUBERT, S. E. M.; SANTOS, I. B.; BERBERIAN, A. P. The Influence of the Family Core on the Language Acquisition of Deaf Children: A Study on Communication and Bonding. **Global Journal of Human Social Sciences**, v. 25, n. 1, p. 1-8, 2025. DOI: https://doi.org/10.34257/GJHSS-V25.

SONKA, M.; HLAVAC, V.; BOYLE, R. **Image Processing, Analysis, and Machine Vision**. 4. ed. Boston: Cengage Learning, 2014.

SUK, H. I.; SINHA, P. Real-time hand gesture recognition using RGB-D sensors. **IEEE Transactions on Pattern Analysis and Machine Intelligence**, v. 36, n. 6, p. 1120-1132, 2014. DOI: https://doi.org/10.1109/TPAMI.2013.200.

SZELISKI, R. **Computer Vision: Algorithms and Applications**. 2. ed. Cham: Springer Nature, 2022.

VERÍSSIMO, A. et al. A study on the use of sequence-to-sequence neural networks for automatic translation of Brazilian Portuguese to LIBRAS. In: **Proceedings of the 25th Brazilian Symposium on Multimedia and the Web (ACM WebMedia '19)**. Rio de Janeiro: ACM, 2019. p. 385-392. DOI: https://doi.org/10.1145/3364176.3364202.

ZHANG, F. et al. MediaPipe Hands: On-device Real-time Hand Tracking. In: **CVPR Workshop on Computer Vision for Augmented and Virtual Reality**. Seattle, USA: IEEE, 2020.

---
*Este artigo é publicado em acesso aberto (Open Access) sob a licença Creative Commons Atribuição 4.0 Internacional (CC-BY), que permite uso, distribuição e reprodução irrestritos em qualquer meio, desde que o autor original e a fonte sejam creditados.*
