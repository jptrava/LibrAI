/**
 * HandTracker Web — Cliente
 * Gerencia câmera, WebSocket, e toda a lógica do jogo no browser.
 */

// ============================================================
// 1. ESTADO GLOBAL
// ============================================================
let ws = null;
let videoEl = null;
let captureCanvas = null;
let captureCtx = null;
let overlayCanvas = null;
let overlayCtx = null;
let frameInterval = null;
let timerInterval = null;
let timeLimit = 30;
let timeLeft = 30;
let gameState = "menu"; // menu | learning | playing | feedback | gameover
let currentMode = "learning";

// ============================================================
// 2. REFERÊNCIAS DOM
// ============================================================
const $ = (id) => document.getElementById(id);

const screens = {
    menu: $("screen-menu"),
    game: $("screen-game"),
    gameover: $("screen-gameover"),
};

const hud = {
    score: $("hud-score"),
    round: $("hud-round"),
    streak: $("hud-streak"),
    roundStat: $("hud-round-stat"),
    streakStat: $("hud-streak-stat"),
};

const cam = {
    container: $("camera-container"),
    loading: $("camera-loading"),
    predictionBadge: $("prediction-badge"),
    liveIcon: $("live-icon"),
    liveLabel: $("live-label"),
    liveConfidence: $("live-confidence"),
    stabDots: [0, 1, 2, 3].map((i) => $(`stab-${i}`)),
    stabBar: $("stabilization-bar"),
};

const challenge = {
    targetLetter: $("target-letter"),
    signReference: $("sign-reference"),
    timerFill: $("timer-fill"),
    timerText: $("timer-text"),
    tipText: $("tip-text"),
};

const learning = {
    learningPanel: $("learning-panel"),
    target: $("learning-target"),
    reference: $("learning-reference"),
    progress: $("learning-progress"),
    status: $("learning-status"),
    challengePanel: $("challenge-panel-content"),
    learningTab: $("tab-learning"),
    challengeTab: $("tab-challenge"),
};

const feedback = {
    overlay: $("feedback-overlay"),
    card: $("feedback-card"),
    emoji: $("feedback-emoji"),
    title: $("feedback-title"),
    detail: $("feedback-detail"),
    scoreBadge: $("feedback-score-badge"),
    score: $("feedback-score"),
};

const gameover = {
    finalScore: $("final-score"),
    statCorrect: $("stat-correct"),
    statStreak: $("stat-streak"),
    statAccuracy: $("stat-accuracy"),
};

const connectionOverlay = $("connection-overlay");

// ============================================================
// 3. NAVEGAÇÃO ENTRE TELAS
// ============================================================
function showScreen(screenId) {
    document.querySelectorAll(".screen").forEach((s) => s.classList.remove("active"));
    const screen = document.getElementById(`screen-${screenId}`);
    if (screen) {
        screen.classList.add("active");
    }
}

// ============================================================
// 4. CÂMERA
// ============================================================
async function startCamera() {
    videoEl = $("video");
    captureCanvas = $("capture-canvas");
    captureCtx = captureCanvas.getContext("2d");
    overlayCanvas = $("overlay-canvas");
    overlayCtx = overlayCanvas.getContext("2d");

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "user",
                width: { ideal: 640 },
                height: { ideal: 480 },
            },
            audio: false,
        });
        videoEl.srcObject = stream;
        await videoEl.play();

        // Espera o vídeo estar pronto
        await new Promise((resolve) => {
            if (videoEl.readyState >= 2) return resolve();
            videoEl.addEventListener("loadeddata", resolve, { once: true });
        });

        // Set dimensions for overlay
        overlayCanvas.width = videoEl.videoWidth;
        overlayCanvas.height = videoEl.videoHeight;

        cam.loading.classList.add("hidden");
    } catch (err) {
        cam.loading.innerHTML = `
            <span style="font-size:2rem">📷</span>
            <span>Não foi possível acessar a câmera</span>
            <span style="font-size:0.8rem; color:var(--text-dim)">${err.message}</span>
        `;
        throw err;
    }
}

// ============================================================
// 5. WEBSOCKET
// ============================================================
function connectWebSocket() {
    return new Promise((resolve, reject) => {
        const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

        ws.onopen = () => {
            console.log("[WS] Conectado");
            resolve();
        };

        ws.onclose = () => {
            console.log("[WS] Desconectado");
            if (gameState === "playing") {
                stopSendingFrames();
            }
        };

        ws.onerror = (e) => {
            console.error("[WS] Erro", e);
            reject(e);
        };

        ws.onmessage = (event) => {
            const msg = JSON.parse(event.data);
            handleServerMessage(msg);
        };
    });
}

function send(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(obj));
    }
}

// ============================================================
// 6. ENVIO DE FRAMES
// ============================================================
function startSendingFrames() {
    if (frameInterval) clearInterval(frameInterval);

    frameInterval = setInterval(() => {
        if ((gameState !== "playing" && gameState !== "learning") || !videoEl || videoEl.readyState < 2) return;

        captureCanvas.width = videoEl.videoWidth;
        captureCanvas.height = videoEl.videoHeight;
        captureCtx.drawImage(videoEl, 0, 0);

        const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.92);
        send({ type: "frame", data: dataUrl });
    }, 166); // ~6 fps — more frames for better MediaPipe detection
}

function stopSendingFrames() {
    if (frameInterval) {
        clearInterval(frameInterval);
        frameInterval = null;
    }
}

// ============================================================
// 7. TIMER
// ============================================================
function startTimer(seconds) {
    timeLimit = seconds;
    timeLeft = seconds;
    updateTimerUI();

    if (timerInterval) clearInterval(timerInterval);

    timerInterval = setInterval(() => {
        timeLeft -= 1;
        updateTimerUI();

        if (timeLeft <= 0) {
            clearInterval(timerInterval);
            timerInterval = null;
            send({ type: "timeout" });
        }
    }, 1000);
}

function stopTimer() {
    if (timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
    }
}

function updateTimerUI() {
    const pct = Math.max(0, (timeLeft / timeLimit) * 100);
    challenge.timerFill.style.width = pct + "%";
    challenge.timerText.textContent = timeLeft + "s";

    const isWarning = timeLeft <= 5;
    challenge.timerFill.classList.toggle("warning", isWarning);
    challenge.timerText.classList.toggle("warning", isWarning);
}

// ============================================================
// 8. HANDLER DE MENSAGENS DO SERVIDOR
// ============================================================
function handleServerMessage(msg) {
    switch (msg.type) {
        case "learning_ready":
            onLearningReady(msg);
            break;
        case "challenge":
            onChallenge(msg);
            break;
        case "prediction":
            onPrediction(msg);
            break;
        case "result":
            onResult(msg);
            break;
        case "learning_result":
            onLearningResult(msg);
            break;
        case "game_over":
            onGameOver(msg);
            break;
    }
}

function updateLearningReference(letter) {
    learning.reference.src = `/static/assets/images/signs/${letter}.png`;
    learning.reference.alt = `Exemplo do sinal da letra ${letter}`;
}

function onLearningReady(msg) {
    gameState = "learning";
    updateLearningReference(msg.target);
    learning.progress.textContent = "0/3 acertos estáveis";
    learning.status.textContent = "Imite a posição da imagem até completar 3 acertos.";
    startSendingFrames();
}

function onLearningResult(msg) {
    if (msg.mastered) {
        learning.progress.textContent = "✨ Sinal dominado!";
        learning.progress.classList.add("complete");
        learning.status.innerHTML = `<span class="tip-icon">🎉</span><span>Parabéns! Você dominou o sinal da letra <strong>${msg.target}</strong> com estabilidade!</span>`;
        learning.status.classList.add("learning-success");
        if (typeof confetti === "function") {
            confetti({
                particleCount: 60,
                spread: 60,
                origin: { y: 0.7 },
                colors: ["#00f5a0", "#00f2fe", "#ffffff"]
            });
        }
        stopSendingFrames();
    } else {
        learning.progress.textContent = `${msg.progress}/3 acertos estáveis`;
        learning.progress.classList.remove("complete");
        learning.status.innerHTML = `<span class="tip-icon">💡</span><span>Mantenha a mão firme imitando o sinal da imagem (${msg.progress}/3).</span>`;
    }
}

// ----- Challenge (novo desafio) -----
function onChallenge(msg) {
    gameState = "playing";

    challenge.targetLetter.textContent = msg.target;
    challenge.signReference.src = `/static/assets/images/signs/${msg.target}.png`;
    challenge.signReference.alt = `Exemplo do sinal da letra ${msg.target}`;
    hud.score.textContent = msg.score;
    hud.round.textContent = `${msg.round}/${msg.total_rounds}`;
    hud.streak.textContent = `${msg.streak} 🔥`;

    // Reset UI da predição
    cam.liveIcon.textContent = "✋";
    cam.liveLabel.textContent = "Mostre sua mão";
    cam.liveConfidence.textContent = "";
    cam.predictionBadge.classList.remove("detected");

    // Reset estabilização
    cam.stabDots.forEach((d) => d.classList.remove("filled"));

    // Reset tip
    challenge.tipText.textContent = "Imite a posição mostrada na imagem.";

    startTimer(msg.time_limit);
    startSendingFrames();
}

// ----- Prediction (ao vivo) -----
function onPrediction(msg) {
    if (gameState !== "playing" && gameState !== "learning") return;

    // Limpa o canvas de overlay
    if (overlayCtx) {
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    if (!msg.hand_detected) {
        cam.liveIcon.textContent = "✋";
        cam.liveLabel.textContent = "Mostre sua mão";
        cam.liveConfidence.textContent = "";
        cam.predictionBadge.classList.remove("detected");
        cam.stabDots.forEach((d) => d.classList.remove("filled"));
        return;
    }

    if (msg.label) {
        cam.liveIcon.textContent = "🔤";
        cam.liveLabel.textContent = msg.label;
        cam.liveConfidence.textContent = msg.confidence + "%";
        cam.predictionBadge.classList.add("detected");
    } else {
        cam.liveIcon.textContent = "🤔";
        cam.liveLabel.textContent = "Sinal fraco";
        cam.liveConfidence.textContent = msg.confidence + "%";
        cam.predictionBadge.classList.remove("detected");
    }

    // Atualiza dots de estabilização
    const stab = msg.stabilization || 0;
    const target = msg.stabilization_target || 4;
    cam.stabDots.forEach((dot, i) => {
        dot.classList.toggle("filled", i < stab);
    });
}

// ----- Result (acertou/errou) -----
function onResult(msg) {
    gameState = "feedback";
    stopSendingFrames();
    stopTimer();

    // Atualiza HUD
    animateValue(hud.score, msg.score);
    hud.streak.textContent = `${msg.streak} 🔥`;
    popElement(hud.score);

    // Monta feedback card
    feedback.card.classList.remove("correct", "wrong");

    if (msg.is_correct) {
        feedback.emoji.textContent = "🎉";
        feedback.title.textContent = "ACERTOU!";
        feedback.detail.textContent = `Letra "${msg.target}" reconhecida em ${msg.elapsed}s`;
        feedback.card.classList.add("correct");

        // Calcula pontos ganhos (aproximação)
        const speedBonus = Math.max(0, Math.round((15 - msg.elapsed) * 10));
        feedback.score.textContent = `+${100 + speedBonus}`;

        // Confetti! 🎉
        if (typeof confetti === "function") {
            confetti({
                particleCount: 80,
                spread: 70,
                origin: { y: 0.6 },
                colors: ["#00ff88", "#00d4ff", "#ffffff"],
            });
        }
    } else {
        if (msg.timeout) {
            feedback.emoji.textContent = "⏰";
            feedback.title.textContent = "TEMPO ESGOTADO!";
            feedback.detail.textContent = `A letra era "${msg.target}"`;
        } else {
            feedback.emoji.textContent = "😅";
            feedback.title.textContent = "ERROU!";
            feedback.detail.textContent = `Você fez "${msg.detected}", mas era "${msg.target}"`;
        }
        feedback.card.classList.add("wrong");
        feedback.score.textContent = "+0";
    }

    feedback.overlay.classList.remove("hidden");

    // Após 2.5s, avança
    setTimeout(() => {
        feedback.overlay.classList.add("hidden");
        send({ type: "next" });
    }, 2500);
}

// ----- Game Over -----
function onGameOver(msg) {
    if (!gameover.finalScore) {
        sessionStorage.setItem("handtracker-result", JSON.stringify(msg));
        window.location.href = "/static/pages/gameover.html";
        return;
    }

    gameState = "gameover";
    stopSendingFrames();
    stopTimer();
    stopCamera();

    gameover.finalScore.textContent = msg.score;
    gameover.statCorrect.textContent = `${msg.correct}/${msg.rounds}`;
    gameover.statStreak.textContent = msg.best_streak;
    gameover.statAccuracy.textContent = msg.rounds > 0
        ? `${Math.round((msg.correct / msg.rounds) * 100)}%`
        : "0%";

    // Reseta o input do nome
    const nameInput = document.getElementById("player-name");
    if (nameInput) {
        nameInput.value = ""; // Deixa vazio para o usuário digitar
        nameInput.style.display = "block";
    }
    const saveForm = document.getElementById("save-score-form");
    if (saveForm) saveForm.style.display = "flex"; // Mostra o form para digitar o nome

    showScreen("gameover");

    // Confetti final se pontuação boa
    if (msg.correct >= 5 && typeof confetti === "function") {
        setTimeout(() => {
            confetti({
                particleCount: 150,
                spread: 100,
                origin: { y: 0.4 },
                colors: ["#00ff88", "#00d4ff", "#ffb830", "#ffffff"],
            });
        }, 500);
    }

}

// ============================================================
// 9. CONTROLE DO JOGO
// ============================================================
function stopSession() {
    stopSendingFrames();
    stopTimer();
    if (ws) {
        ws.close();
        ws = null;
    }
    stopCamera();
    gameState = "menu";
}

async function startGame() {
    if (!$("screen-game")) {
        window.location.href = "/static/pages/game.html?mode=challenge";
        return;
    }

    showScreen("game");
    stopSession();

    try {
        // Mostra loading de conexão
        connectionOverlay.classList.remove("hidden");

        await startCamera();
        await connectWebSocket();

        connectionOverlay.classList.add("hidden");

        currentMode = "challenge";
        switchMode("challenge");
    } catch (err) {
        console.error("Erro ao iniciar:", err);
        connectionOverlay.innerHTML = `
            <div class="connection-card">
                <span style="font-size:2rem">❌</span>
                <span>Erro ao conectar</span>
                <span style="font-size:0.8rem; color:var(--text-dim)">${err.message || "Verifique se o servidor está rodando"}</span>
                <button class="btn-primary" style="margin-top:16px; padding:12px 32px; font-size:0.9rem" onclick="location.reload()">Tentar de novo</button>
            </div>
        `;
        connectionOverlay.classList.remove("hidden");
    }
}

async function startLearning() {
    if (!$("screen-game")) {
        window.location.href = "/static/pages/game.html?mode=learning";
        return;
    }

    showScreen("game");
    stopSession();
    currentMode = "learning";
    switchMode("learning");

    try {
        connectionOverlay.classList.remove("hidden");
        await startCamera();
        await connectWebSocket();
        connectionOverlay.classList.add("hidden");
        send({ type: "learning_start", target: learning.target.value });
    } catch (err) {
        console.error("Erro ao iniciar aprendizado:", err);
        connectionOverlay.innerHTML = `<div class="connection-card"><span style="font-size:2rem">❌</span><span>Erro ao conectar</span><span style="font-size:0.8rem; color:var(--text-dim)">${err.message || "Verifique se o servidor está rodando"}</span><button class="btn-primary" style="margin-top:16px; padding:12px 32px; font-size:0.9rem" onclick="location.reload()">Tentar de novo</button></div>`;
        connectionOverlay.classList.remove("hidden");
    }
}

function pickLetterChip(letter) {
    if (learning.target) {
        learning.target.value = letter;
    }
    syncLetterChips(letter);
    selectLearningTarget();
}

function syncLetterChips(activeLetter) {
    const chips = document.querySelectorAll(".letter-chip");
    chips.forEach((chip) => {
        if (chip.textContent.trim() === activeLetter) {
            chip.classList.add("active");
            chip.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
        } else {
            chip.classList.remove("active");
        }
    });
}

function selectLearningTarget() {
    const target = learning.target ? learning.target.value : "A";
    syncLetterChips(target);
    updateLearningReference(target);
    learning.progress.textContent = "0/3 acertos estáveis";
    learning.progress.classList.remove("complete");
    learning.status.innerHTML = `<span class="tip-icon">💡</span><span>Imite a posição da imagem até completar 3 acertos estáveis.</span>`;
    learning.status.classList.remove("learning-success");
    if (ws && ws.readyState === WebSocket.OPEN) {
        send({ type: "learning_start", target });
    }
}

function switchMode(mode) {
    currentMode = mode;
    learning.learningPanel.classList.toggle("hidden", mode !== "learning");
    learning.challengePanel.classList.toggle("hidden", mode !== "challenge");
    hud.roundStat.classList.toggle("hidden", mode === "learning");
    hud.streakStat.classList.toggle("hidden", mode === "learning");
    learning.learningTab.classList.toggle("active", mode === "learning");
    learning.challengeTab.classList.toggle("active", mode === "challenge");
    if (mode === "learning" && ws && ws.readyState === WebSocket.OPEN) {
        send({ type: "learning_start", target: learning.target.value });
    } else if (mode === "challenge" && ws && ws.readyState === WebSocket.OPEN) {
        send({ type: "start" });
    }
}

function restartGame() {
    stopSession();
    window.location.href = "/";
}

// ============================================================
// 10. LEADERBOARD
// ============================================================
async function saveScore() {
    const nameInput = document.getElementById("player-name");
    const name = nameInput ? nameInput.value.trim() : "";

    if (!name) {
        alert("Por favor, digite seu nome para salvar no ranking!");
        return;
    }

    const score = parseInt(gameover.finalScore.textContent, 10) || 0;

    try {
        const res = await fetch("/api/scores", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name, score })
        });
        if (res.ok) {
            showLeaderboard();
        } else {
            alert("Erro ao salvar pontuação.");
        }
    } catch (err) {
        console.error("Erro no fetch:", err);
        alert("Erro de conexão ao salvar pontuação.");
    }
}

async function showLeaderboard() {
    if (!$("leaderboard-list")) {
        window.location.href = "/static/pages/leaderboard.html";
        return;
    }

    showScreen("leaderboard");
    const listEl = document.getElementById("leaderboard-list");
    listEl.innerHTML = `<div class="spinner" style="margin: 0 auto;"></div>`;

    try {
        const res = await fetch("/api/scores");
        const data = await res.json();

        listEl.innerHTML = "";
        if (data.length === 0) {
            listEl.innerHTML = `<p style="color: var(--text-muted); padding: 20px;">Nenhuma pontuação ainda. Seja o primeiro!</p>`;
            return;
        }

        data.forEach((item, index) => {
            const date = new Date(item.date).toLocaleDateString();
            const el = document.createElement("div");
            el.className = "leaderboard-item";
            el.innerHTML = `
                <span class="lb-rank">#${index + 1}</span>
                <span class="lb-name">${item.name} <span style="font-size:0.7rem; color:var(--text-dim); margin-left: 8px;">${date}</span></span>
                <span class="lb-score">${item.score}</span>
            `;
            listEl.appendChild(el);
        });

    } catch (err) {
        console.error(err);
        listEl.innerHTML = `<p style="color: var(--error);">Erro ao carregar ranking.</p>`;
    }
}

function stopCamera() {
    if (videoEl && videoEl.srcObject) {
        videoEl.srcObject.getTracks().forEach((t) => t.stop());
        videoEl.srcObject = null;
    }
}

function quitGame() {
    // Send a message to the backend to end the game early, or simply transition to menu
        stopSession();
        window.location.href = "/";
}

// ============================================================
// 10. DESENHO DE LANDMARKS (NEON GLOW CYBER HUD)
// ============================================================
const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
    [0, 5], [5, 6], [6, 7], [7, 8],       // Index
    [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
    [9, 13], [13, 14], [14, 15], [15, 16], // Ring
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20] // Pinky
];

const FINGERTIPS = [4, 8, 12, 16, 20];

function drawHandLandmarks(ctx, w, h, landmarks) {
    ctx.clearRect(0, 0, w, h);
    if (!landmarks || landmarks.length === 0) return;

    ctx.save();

    // 1. Conexões com Neon Glow
    ctx.shadowBlur = 14;
    ctx.shadowColor = "rgba(0, 242, 254, 0.95)";
    ctx.strokeStyle = "rgba(0, 242, 254, 0.85)";
    ctx.lineWidth = 3.5;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    ctx.beginPath();
    for (let i = 0; i < HAND_CONNECTIONS.length; i++) {
        const [start, end] = HAND_CONNECTIONS[i];
        if (landmarks[start] && landmarks[end]) {
            const x1 = landmarks[start].x * w;
            const y1 = landmarks[start].y * h;
            const x2 = landmarks[end].x * w;
            const y2 = landmarks[end].y * h;
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
        }
    }
    ctx.stroke();

    // 2. Nós e Articulações (Landmarks)
    for (let i = 0; i < landmarks.length; i++) {
        const x = landmarks[i].x * w;
        const y = landmarks[i].y * h;
        const isTip = FINGERTIPS.includes(i);

        if (isTip) {
            // Pontas dos dedos: anel pulsante esmeralda com ponto branco
            ctx.shadowBlur = 16;
            ctx.shadowColor = "#00f5a0";
            ctx.fillStyle = "#00f5a0";
            ctx.beginPath();
            ctx.arc(x, y, 7, 0, 2 * Math.PI);
            ctx.fill();

            ctx.shadowBlur = 4;
            ctx.shadowColor = "#ffffff";
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(x, y, 3.5, 0, 2 * Math.PI);
            ctx.fill();
        } else {
            // Articulações normais: nó ciano com centro branco
            ctx.shadowBlur = 10;
            ctx.shadowColor = "rgba(0, 242, 254, 0.85)";
            ctx.fillStyle = "#00f2fe";
            ctx.beginPath();
            ctx.arc(x, y, 5, 0, 2 * Math.PI);
            ctx.fill();

            ctx.shadowBlur = 3;
            ctx.shadowColor = "#ffffff";
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(x, y, 2.5, 0, 2 * Math.PI);
            ctx.fill();
        }
    }

    ctx.restore();
}

// ============================================================
// 11. HELPERS DE UI
// ============================================================
function popElement(el) {
    el.classList.remove("pop");
    // Force reflow
    void el.offsetWidth;
    el.classList.add("pop");
}

function animateValue(el, newValue) {
    el.textContent = newValue;
    popElement(el);
}

// ============================================================
// 11. INIT
// ============================================================
console.log("[HandTracker Web] App carregado. Pronto para jogar!");

if ($("screen-game")) {
    const mode = new URLSearchParams(window.location.search).get("mode") || "learning";
    if (mode === "challenge") {
        startGame();
    } else {
        startLearning();
    }
}

if ($("screen-gameover")) {
    const result = sessionStorage.getItem("handtracker-result");
    if (result) {
        const message = JSON.parse(result);
        gameover.finalScore.textContent = message.score;
        gameover.statCorrect.textContent = `${message.correct}/${message.rounds}`;
        gameover.statStreak.textContent = message.best_streak;
        gameover.statAccuracy.textContent = message.rounds > 0
            ? `${Math.round((message.correct / message.rounds) * 100)}%`
            : "0%";
        sessionStorage.removeItem("handtracker-result");
    }
}

if ($("leaderboard-list")) {
    showLeaderboard();
}
