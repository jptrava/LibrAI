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
let selectedPhase = 1;
let currentGameOverPhase = 1;

const PHASE_NAMES = {
    1: "Fase 1",
    2: "Fase 2",
    3: "Fase 3"
};

const PHASE_FULL_NAMES = {
    1: "Fase 1: Iniciante",
    2: "Fase 2: Praticante",
    3: "Fase 3: Mestre"
};

const PHASE_ICONS = {
    1: "Compass",
    2: "Zap",
    3: "Brain"
};

function renderLucideIcon(iconName, extraClass = "", size = 20) {
    if (window.lucide && window.lucide.icons) {
        const pascal = iconName.charAt(0).toUpperCase() + iconName.slice(1).replace(/-([a-z0-9])/g, (g) => g[1].toUpperCase());
        const iconDef = window.lucide.icons[pascal] || window.lucide.icons[iconName];
        if (iconDef && typeof window.lucide.createElement === "function") {
            try {
                const el = window.lucide.createElement(iconDef, {
                    class: `lucide-icon ${extraClass}`.trim(),
                    width: size,
                    height: size,
                    strokeWidth: 2
                });
                return el.outerHTML;
            } catch (e) {
                console.warn("Lucide render error:", e);
            }
        }
    }
    return "";
}

function refreshLucideIcons() {
    if (window.lucide && typeof window.lucide.createIcons === "function") {
        window.lucide.createIcons();
    }
}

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
    phaseStat: $("hud-phase-stat"),
    phase: $("hud-phase"),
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
    memoryBox: $("memory-challenge-box"),
    signLabel: $("challenge-sign-label"),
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
            <span class="icon-lvl-3">${renderLucideIcon("CameraOff", "", 36)}</span>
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
// 6. ENVIO DE FRAMES COM CONTROLE DE FLUXO (BACKPRESSURE)
// ============================================================
let isSendingFrame = false;
let lastFrameSentTime = 0;

function startSendingFrames() {
    if (frameInterval) clearInterval(frameInterval);
    isSendingFrame = false;

    frameInterval = setInterval(() => {
        if ((gameState !== "playing" && gameState !== "learning") || !videoEl || videoEl.readyState < 2) return;

        // Se ainda está processando o frame anterior e não passou mais de 450ms, aguarda para não sobrecarregar
        const now = performance.now();
        if (isSendingFrame && now - lastFrameSentTime < 450) {
            return;
        }

        // Redimensiona inteligentemente para no máximo 480px de largura mantendo a proporção nativa
        const maxDim = 480;
        let w = videoEl.videoWidth || 640;
        let h = videoEl.videoHeight || 480;
        if (w > maxDim) {
            h = Math.round((h * maxDim) / w);
            w = maxDim;
        }

        captureCanvas.width = w;
        captureCanvas.height = h;
        captureCtx.drawImage(videoEl, 0, 0, w, h);

        // Qualidade otimizada em 65% (reduz payload de ~600KB para ~18KB)
        const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.65);
        isSendingFrame = true;
        lastFrameSentTime = now;
        send({ type: "frame", data: dataUrl });
    }, 70); // ~14 FPS: resolução temporal otimizada para capturar gestos com movimento (H, J, Z)
}

function stopSendingFrames() {
    if (frameInterval) {
        clearInterval(frameInterval);
        frameInterval = null;
    }
    isSendingFrame = false;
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
    // Libera o envio do próximo frame imediatamente ao receber retorno do servidor
    if (msg.type === "prediction" || msg.type === "result" || msg.type === "learning_result") {
        isSendingFrame = false;
    }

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

const DYNAMIC_TIPS = {
    H: "Gesto com movimento: Estique o indicador e médio e deslize horizontalmente no ar.",
    J: "Gesto com movimento: Levante o dedo mínimo e trace um arco da letra J no ar.",
    K: "Gesto com movimento: Dedos em 'V' com o polegar no meio, dê um impulso para cima.",
    X: "Gesto com movimento: Curve o indicador em forma de anzol e puxe para trás.",
    Z: "Desenhe a letra Z no ar: deslize para a direita (→), desça na diagonal (↙) e trace a base (→)!"
};

// ============================================================
// 7.5 TRAÇADO E GUIA VISUAL DA LETRA Z NO AR (Landmark 8)
// ============================================================
let zTrail = [];

function updateZGuide(isVisible, step = 0) {
    const guide = $("z-stroke-guide");
    if (!guide) return;
    if (!isVisible) {
        guide.classList.add("hidden");
        return;
    }
    guide.classList.remove("hidden");
    const step1 = $("z-step-1");
    const step2 = $("z-step-2");
    const step3 = $("z-step-3");
    if (step1) step1.className = `z-step ${step >= 1 ? "active" : ""}`;
    if (step2) step2.className = `z-step ${step >= 2 ? "active" : ""}`;
    if (step3) step3.className = `z-step ${step >= 3 ? "active" : ""}`;
}

function renderZTrail(tip, isExtended, strokeStep) {
    if (!overlayCtx || !overlayCanvas) return;
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    const now = performance.now();

    // Adiciona nova posição da ponta do indicador sempre que a mão for detectada
    if (tip) {
        zTrail.push({
            x: tip[0] * overlayCanvas.width,
            y: tip[1] * overlayCanvas.height,
            time: now,
        });
    }

    // Mantém o rastro ativo por 2.2 segundos para desenhar com calma
    zTrail = zTrail.filter((p) => now - p.time <= 2200);

    // Desenha traço luminoso com efeito neon / varinha de luz
    if (zTrail.length > 1) {
        overlayCtx.save();
        overlayCtx.lineCap = "round";
        overlayCtx.lineJoin = "round";

        for (let i = 1; i < zTrail.length; i++) {
            const p0 = zTrail[i - 1];
            const p1 = zTrail[i];
            const age = now - p1.time;
            const alpha = Math.max(0, 1 - age / 2200);

            const isSuccess = strokeStep === 3;
            const glowRgb = isSuccess ? "0, 255, 136" : "0, 242, 254";
            const coreRgb = isSuccess ? "255, 255, 255" : "0, 245, 160";

            // Brilho externo neon (Glow)
            overlayCtx.beginPath();
            overlayCtx.moveTo(p0.x, p0.y);
            overlayCtx.lineTo(p1.x, p1.y);
            overlayCtx.strokeStyle = `rgba(${glowRgb}, ${alpha * 0.45})`;
            overlayCtx.lineWidth = 14;
            overlayCtx.shadowBlur = 18;
            overlayCtx.shadowColor = `rgba(${glowRgb}, 1)`;
            overlayCtx.stroke();

            // Linha central nítida (Core)
            overlayCtx.beginPath();
            overlayCtx.moveTo(p0.x, p0.y);
            overlayCtx.lineTo(p1.x, p1.y);
            overlayCtx.strokeStyle = `rgba(${coreRgb}, ${alpha})`;
            overlayCtx.lineWidth = 4;
            overlayCtx.shadowBlur = 0;
            overlayCtx.stroke();
        }
        overlayCtx.restore();
    }

    // Cursor pulsante na ponta do dedo indicador (sempre visível enquanto houver mão)
    if (tip) {
        const cx = tip[0] * overlayCanvas.width;
        const cy = tip[1] * overlayCanvas.height;

        overlayCtx.save();
        const isSuccess = strokeStep === 3;
        const color = isSuccess ? "#00ff88" : "#00f2fe";

        // Halo
        overlayCtx.beginPath();
        overlayCtx.arc(cx, cy, 14, 0, Math.PI * 2);
        overlayCtx.fillStyle = isSuccess ? "rgba(0, 255, 136, 0.25)" : "rgba(0, 242, 254, 0.25)";
        overlayCtx.fill();

        // Anel
        overlayCtx.beginPath();
        overlayCtx.arc(cx, cy, 8, 0, Math.PI * 2);
        overlayCtx.strokeStyle = color;
        overlayCtx.lineWidth = 2.5;
        overlayCtx.shadowBlur = 12;
        overlayCtx.shadowColor = color;
        overlayCtx.stroke();

        // Ponto central
        overlayCtx.beginPath();
        overlayCtx.arc(cx, cy, 3.5, 0, Math.PI * 2);
        overlayCtx.fillStyle = "#ffffff";
        overlayCtx.fill();

        overlayCtx.restore();
    }
}

function updateLearningReference(letter) {
    learning.reference.onerror = () => {
        learning.reference.style.display = "none";
    };
    learning.reference.onload = () => {
        learning.reference.style.display = "";
    };
    learning.reference.src = `/static/assets/images/signs/${letter}.png`;
    learning.reference.alt = `Exemplo do sinal da letra ${letter}`;
}

function onLearningReady(msg) {
    gameState = "learning";
    zTrail = [];
    updateZGuide(msg.target === "Z", 0);
    updateLearningReference(msg.target);
    learning.progress.textContent = "0/3 acertos estáveis";
    if (DYNAMIC_TIPS[msg.target]) {
        learning.status.innerHTML = `<span class="tip-icon">${renderLucideIcon("Activity", "icon-lvl-1", 18)}</span><span><strong>${DYNAMIC_TIPS[msg.target]}</strong></span>`;
    } else {
        learning.status.textContent = "Imite a posição da imagem até completar 3 acertos.";
    }
    startSendingFrames();
}

function onLearningResult(msg) {
    if (msg.mastered) {
        learning.progress.innerHTML = `${renderLucideIcon("Sparkles", "icon-sparkle", 16)} <span>Sinal dominado!</span>`;
        learning.progress.classList.add("complete");
        learning.status.innerHTML = `<span class="tip-icon">${renderLucideIcon("CheckCircle2", "icon-lvl-1", 18)}</span><span>Parabéns! Você dominou o sinal da letra <strong>${msg.target}</strong> com estabilidade!</span>`;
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
        learning.status.innerHTML = `<span class="tip-icon">${renderLucideIcon("Lightbulb", "icon-gold", 18)}</span><span>Mantenha a mão firme imitando o sinal da imagem (${msg.progress}/3).</span>`;
    }
}

// ----- Challenge (novo desafio) -----
function onChallenge(msg) {
    gameState = "playing";

    if (msg.phase) {
        selectedPhase = msg.phase;
    }

    if (hud.phase) {
        hud.phase.textContent = PHASE_NAMES[selectedPhase] || `Fase ${selectedPhase}`;
        hud.phase.className = `header-value phase-badge phase-${selectedPhase}`;
    }

    [1, 2, 3].forEach((p) => {
        const btn = $(`btn-phase-${p}`);
        if (btn) btn.classList.toggle("active", p === selectedPhase);
    });

    challenge.targetLetter.textContent = msg.target;
    challenge.signReference.onerror = () => {
        challenge.signReference.style.display = "none";
    };
    challenge.signReference.onload = () => {
        challenge.signReference.style.display = "";
    };
    challenge.signReference.src = `/static/assets/images/signs/${msg.target}.png`;
    challenge.signReference.alt = `Exemplo do sinal da letra ${msg.target}`;

    // Modo Memória (Fase 3: Sem imagem)
    const showImage = msg.show_image !== false && selectedPhase !== 3;
    if (challenge.signReference) {
        challenge.signReference.classList.toggle("hidden", !showImage);
    }
    if (challenge.memoryBox) {
        challenge.memoryBox.classList.toggle("hidden", showImage);
    }
    if (challenge.signLabel) {
        challenge.signLabel.textContent = showImage ? "IMITE O SINAL" : "SINAL DA MEMÓRIA";
    }

    hud.score.textContent = msg.score;
    hud.round.textContent = `${msg.round}/${msg.total_rounds}`;
    hud.streak.innerHTML = `${msg.streak} <span class="streak-label">COMBO</span>`;

    // Reset Z tracking
    zTrail = [];
    updateZGuide(msg.target === "Z", 0);

    // Reset UI da predição
    cam.liveIcon.innerHTML = renderLucideIcon("Hand", "", 18);
    cam.liveLabel.textContent = msg.target === "Z" ? "Aponte o indicador para desenhar" : "Mostre sua mão";
    cam.liveConfidence.textContent = "";
    cam.predictionBadge.classList.remove("detected");

    // Reset estabilização
    cam.stabDots.forEach((d) => d.classList.remove("filled"));

    // Reset tip
    if (DYNAMIC_TIPS[msg.target]) {
        challenge.tipText.innerHTML = `<strong>${DYNAMIC_TIPS[msg.target]}</strong>`;
    } else {
        challenge.tipText.innerHTML = showImage
            ? "Imite a posição anatômica mostrada no visor."
            : "<strong>MODO MEMÓRIA:</strong> Faça o sinal de cabeça sem imagem de referência!";
    }

    startTimer(msg.time_limit || 30);
    startSendingFrames();
}

// ----- Prediction (ao vivo) -----
function onPrediction(msg) {
    if (gameState !== "playing" && gameState !== "learning") return;

    // Determina se o alvo atual é a letra Z
    const activeTarget = msg.active_target || (challenge.targetLetter ? challenge.targetLetter.textContent : (learning.target ? learning.target.value : ""));
    const isTargetZ = activeTarget === "Z";

    if (isTargetZ) {
        updateZGuide(true, msg.z_stroke_step || 0);
        renderZTrail(msg.index_tip, msg.index_extended, msg.z_stroke_step || 0);
    } else {
        updateZGuide(false, 0);
        if (overlayCtx && overlayCanvas) {
            overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
        }
    }

    if (!msg.hand_detected) {
        cam.liveIcon.innerHTML = renderLucideIcon("Hand", "", 18);
        cam.liveLabel.textContent = isTargetZ ? "Aponte o indicador para desenhar" : "Mostre sua mão";
        cam.liveConfidence.textContent = "";
        cam.predictionBadge.classList.remove("detected");
        cam.stabDots.forEach((d) => d.classList.remove("filled"));
        return;
    }

    if (msg.label) {
        const isDyn = !!msg.is_dynamic;
        cam.liveIcon.innerHTML = isDyn
            ? renderLucideIcon("Activity", "icon-lvl-1", 18)
            : renderLucideIcon("Sparkles", "icon-lvl-1", 18);
        cam.liveLabel.textContent = msg.label + (isDyn ? (msg.label === "Z" ? " (desenhado!)" : " (movimento)") : "");
        cam.liveConfidence.textContent = msg.confidence + "%";
        cam.predictionBadge.classList.add("detected");
    } else {
        cam.liveIcon.innerHTML = isTargetZ
            ? renderLucideIcon("Edit3", "icon-lvl-1", 18)
            : renderLucideIcon("Scan", "icon-gold", 18);
        cam.liveLabel.textContent = isTargetZ
            ? (msg.z_stroke_step === 1 ? "Topo OK! Desça na diagonal ↙" : (msg.z_stroke_step === 2 ? "Diagonal OK! Trace a base →" : "Desenhe no ar: → ↙ →"))
            : "Sinal fraco";
        cam.liveConfidence.textContent = msg.confidence > 0 ? msg.confidence + "%" : "";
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

    // Reset Z tracking e guia
    zTrail = [];
    updateZGuide(false, 0);
    if (overlayCtx && overlayCanvas) {
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    // Atualiza HUD
    animateValue(hud.score, msg.score);
    hud.streak.innerHTML = `${msg.streak} <span class="streak-label">COMBO</span>`;
    popElement(hud.score);

    // Monta feedback card
    feedback.card.classList.remove("correct", "wrong");
    const emojiEl = document.getElementById("feedback-emoji");
    if (emojiEl) {
        emojiEl.textContent = "";
        emojiEl.innerHTML = "";
        try { emojiEl.remove(); } catch (e) {}
    }
    if (feedback.emoji) {
        feedback.emoji.textContent = "";
        feedback.emoji.innerHTML = "";
        try { feedback.emoji.remove(); } catch (e) {}
    }

    if (msg.is_correct) {
        feedback.title.textContent = "ACERTOU!";
        feedback.detail.textContent = `Letra "${msg.target}" reconhecida em ${msg.elapsed}s`;
        feedback.card.classList.add("correct");

        // Calcula pontos ganhos (aproximação)
        const speedBonus = Math.max(0, Math.round((15 - msg.elapsed) * 10));
        feedback.score.textContent = `+${100 + speedBonus}`;

        // Confetti!
        if (typeof confetti === "function") {
            confetti({
                particleCount: 80,
                spread: 70,
                origin: { y: 0.6 },
                colors: ["#00ff88", "#00d4ff", "#ffffff"],
            });
        }
    } else {
        feedback.title.textContent = msg.timeout ? "TEMPO ESGOTADO!" : "NÃO DEU TEMPO!";
        if (msg.timeout) {
            feedback.detail.textContent = `O tempo acabou para a letra "${msg.target}". Continue praticando!`;
        } else {
            feedback.detail.textContent = `A letra correta era "${msg.target}"`;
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
    if (!msg.phase) {
        msg.phase = selectedPhase || 1;
    }
    currentGameOverPhase = msg.phase;
    sessionStorage.setItem("handtracker-result", JSON.stringify(msg));

    if (!gameover.finalScore) {
        window.location.href = `/static/pages/gameover.html?t=${Date.now()}`;
        return;
    }

    gameState = "gameover";
    stopSendingFrames();
    stopTimer();
    stopCamera();

    const phaseNameEl = $("final-phase-name");
    if (phaseNameEl) {
        phaseNameEl.textContent = PHASE_FULL_NAMES[currentGameOverPhase] || `Fase ${currentGameOverPhase}`;
        phaseNameEl.className = `final-phase-name phase-${currentGameOverPhase}`;
    }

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
    zTrail = [];
    updateZGuide(false, 0);
    if (overlayCtx && overlayCanvas) {
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }
    if (ws) {
        ws.close();
        ws = null;
    }
    stopCamera();
    gameState = "menu";
}

async function startGame(phase = 1) {
    if (phase) {
        selectedPhase = Math.max(1, Math.min(3, parseInt(phase, 10) || 1));
    }

    if (!$("screen-game")) {
        window.location.href = `/static/pages/game.html?mode=challenge&phase=${selectedPhase}`;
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
                <span class="icon-lvl-3">${renderLucideIcon("WifiOff", "", 36)}</span>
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
        connectionOverlay.innerHTML = `
            <div class="connection-card">
                <span class="icon-lvl-3">${renderLucideIcon("WifiOff", "", 36)}</span>
                <span>Erro ao conectar</span>
                <span style="font-size:0.8rem; color:var(--text-dim)">${err.message || "Verifique se o servidor está rodando"}</span>
                <button class="btn-primary" style="margin-top:16px; padding:12px 32px; font-size:0.9rem" onclick="location.reload()">Tentar de novo</button>
            </div>
        `;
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
    learning.status.innerHTML = `<span class="tip-icon">${renderLucideIcon("Lightbulb", "icon-gold", 18)}</span><span>Imite a posição da imagem até completar 3 acertos estáveis.</span>`;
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
    if (hud.phaseStat) {
        hud.phaseStat.classList.toggle("hidden", mode === "learning");
    }
    learning.learningTab.classList.toggle("active", mode === "learning");
    learning.challengeTab.classList.toggle("active", mode === "challenge");
    if (mode === "learning" && ws && ws.readyState === WebSocket.OPEN) {
        send({ type: "learning_start", target: learning.target.value });
    } else if (mode === "challenge" && ws && ws.readyState === WebSocket.OPEN) {
        send({ type: "start", phase: selectedPhase });
    }
}

function selectPhase(phase) {
    selectedPhase = Math.max(1, Math.min(3, parseInt(phase, 10) || 1));

    [1, 2, 3].forEach((p) => {
        const btn = $(`btn-phase-${p}`);
        if (btn) btn.classList.toggle("active", p === selectedPhase);
    });

    if (hud.phase) {
        hud.phase.textContent = PHASE_NAMES[selectedPhase] || `Fase ${selectedPhase}`;
        hud.phase.className = `header-value phase-badge phase-${selectedPhase}`;
    }

    if (currentMode === "challenge" && ws && ws.readyState === WebSocket.OPEN) {
        stopSendingFrames();
        stopTimer();
        send({ type: "start", phase: selectedPhase });
    }
}

function openLevels() {
    window.location.href = "/static/pages/levels.html";
}

function restartGame() {
    stopSession();
    window.location.href = "/";
}

// ============================================================
// 10. LEADERBOARD
// ============================================================
let currentLeaderboardPhase = 1;

function filterLeaderboard(phase, btn) {
    currentLeaderboardPhase = Math.max(1, Math.min(3, parseInt(phase, 10) || 1));
    document.querySelectorAll(".lb-tab").forEach(t => t.classList.remove("active"));
    if (btn) {
        btn.classList.add("active");
    } else {
        const tabEl = $(`lb-tab-${currentLeaderboardPhase}`);
        if (tabEl) tabEl.classList.add("active");
    }
    showLeaderboard(currentLeaderboardPhase);
}

function escapeHtml(str) {
    if (!str) return "";
    return String(str).replace(/[&<>"']/g, function(m) {
        return {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#39;'
        }[m];
    });
}

async function saveScore() {
    const nameInput = document.getElementById("player-name");
    const name = nameInput ? nameInput.value.trim() : "";

    if (!name) {
        alert("Por favor, digite seu nome para salvar no ranking!");
        return;
    }

    const score = parseInt(gameover.finalScore ? gameover.finalScore.textContent : "0", 10) || 0;
    const phaseToSave = currentGameOverPhase || selectedPhase || 1;

    try {
        const res = await fetch("/api/scores", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name, score, phase: phaseToSave })
        });
        if (res.ok) {
            window.location.href = `/static/pages/leaderboard.html?phase=${phaseToSave}`;
        } else {
            alert("Erro ao salvar pontuação.");
        }
    } catch (err) {
        console.error("Erro no fetch:", err);
        alert("Erro de conexão ao salvar pontuação.");
    }
}

async function showLeaderboard(phase = null) {
    phase = Math.max(1, Math.min(3, parseInt(phase, 10) || currentLeaderboardPhase || 1));
    currentLeaderboardPhase = phase;

    if (!$("leaderboard-list")) {
        window.location.href = `/static/pages/leaderboard.html?phase=${phase}`;
        return;
    }

    showScreen("leaderboard");
    const listEl = document.getElementById("leaderboard-list");
    listEl.innerHTML = `<div class="spinner" style="margin: 40px auto;"></div>`;

    document.querySelectorAll(".lb-tab").forEach(t => t.classList.remove("active"));
    const activeTab = $(`lb-tab-${phase}`);
    if (activeTab) activeTab.classList.add("active");

    try {
        const url = `/api/scores?phase=${phase}`;
        const res = await fetch(url);
        const data = await res.json();

        listEl.innerHTML = "";
        if (!data || data.length === 0) {
            const phaseLabel = `na ${PHASE_NAMES[phase] || `Fase ${phase}`}`;
            listEl.innerHTML = `<p style="color: var(--text-muted); padding: 30px;">Nenhuma pontuação registrada ${phaseLabel}. Seja o primeiro!</p>`;
            return;
        }

        data.forEach((item, index) => {
            let date = "";
            if (item.date) {
                try {
                    const d = new Date(item.date.replace(" ", "T"));
                    date = !isNaN(d.getTime()) ? d.toLocaleDateString("pt-BR") : item.date.split(" ")[0];
                } catch (e) {
                    date = item.date;
                }
            }
            const itemPhase = item.phase || phase;
            const iconHtml = renderLucideIcon(PHASE_ICONS[itemPhase] || "Compass", `icon-lvl-${itemPhase}`, 14);
            const phaseBadge = `<span class="lb-phase-badge phase-${itemPhase}">${iconHtml} ${PHASE_NAMES[itemPhase] || `Fase ${itemPhase}`}</span>`;

            const el = document.createElement("div");
            el.className = "leaderboard-item";
            el.innerHTML = `
                <span class="lb-rank">#${index + 1}</span>
                <span class="lb-name">
                    ${escapeHtml(item.name)} 
                    ${phaseBadge}
                    <span class="lb-date">${date}</span>
                </span>
                <span class="lb-score">${item.score}</span>
            `;
            listEl.appendChild(el);
        });

        refreshLucideIcons();
    } catch (err) {
        console.error(err);
        listEl.innerHTML = `<p style="color: var(--error); padding: 20px;">Erro ao carregar ranking.</p>`;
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
    const params = new URLSearchParams(window.location.search);
    const mode = params.get("mode") || "learning";
    const phaseParam = params.get("phase");
    if (phaseParam) {
        selectedPhase = Math.max(1, Math.min(3, parseInt(phaseParam, 10) || 1));
    }
    if (mode === "challenge") {
        startGame(selectedPhase);
    } else {
        startLearning();
    }
}

if ($("screen-gameover")) {
    const result = sessionStorage.getItem("handtracker-result");
    if (result) {
        const message = JSON.parse(result);
        currentGameOverPhase = message.phase || 1;
        const phaseNameEl = $("final-phase-name");
        if (phaseNameEl) {
            phaseNameEl.textContent = PHASE_FULL_NAMES[currentGameOverPhase] || `Fase ${currentGameOverPhase}`;
            phaseNameEl.className = `final-phase-name phase-${currentGameOverPhase}`;
        }
        if (gameover.finalScore) gameover.finalScore.textContent = message.score;
        if (gameover.statCorrect) gameover.statCorrect.textContent = `${message.correct}/${message.rounds}`;
        if (gameover.statStreak) gameover.statStreak.textContent = message.best_streak;
        if (gameover.statAccuracy) {
            gameover.statAccuracy.textContent = message.rounds > 0
                ? `${Math.round((message.correct / message.rounds) * 100)}%`
                : "0%";
        }
    }
}

if ($("leaderboard-list")) {
    const p = new URLSearchParams(window.location.search).get("phase");
    const initialPhase = p ? parseInt(p, 10) : 1;
    showLeaderboard(initialPhase);
}

// Inicializa todos os ícones estáticos com data-lucide na página
document.addEventListener("DOMContentLoaded", () => {
    refreshLucideIcons();
});
refreshLucideIcons();
