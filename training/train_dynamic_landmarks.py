"""
TRAIN_DYNAMIC_LANDMARKS.PY — Treina o Classificador de Letras Dinâmicas de LIBRAS
===================================================================================
Pipeline para letras que exigem movimento (H, J, Z):
  1. Carrega sequências de features de trajetória
  2. Data Augmentation (perturbação gaussiana + escala temporal)
  3. Treina HistGradientBoostingClassifier
  4. Salva modelo separado: dynamic_model.pkl + dynamic_labels.json

USO:
    python train_dynamic_landmarks.py

PRÉ-REQUISITO:
    Ter rodado collect_dynamic_landmarks.py para gerar o dynamic_landmarks_dataset.csv.
"""

import os
import json
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path


# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

DATASET_CSV = str(PROJECT_ROOT / "dynamic_landmarks_dataset.csv")
MODEL_OUTPUT = str(MODELS_DIR / "dynamic_model.pkl")
LABELS_OUTPUT = str(MODELS_DIR / "dynamic_labels.json")

# Data Augmentation
AUGMENT_NOISE_COPIES = 3    # Cópias com ruído por amostra
NOISE_STD = 0.015           # Desvio padrão do ruído


# ==========================================
# 2. DATA AUGMENTATION
# ==========================================
def augment_dynamic_features(X, y):
    """
    Aplica Data Augmentation nas features de trajetória:
    1. Ruído gaussiano (simula variações naturais do gesto)
    2. Scaling aleatório (simula velocidades diferentes)
    """
    print(f"\n[INFO] Aplicando Data Augmentation nas features dinâmicas...")
    print(f"  - {AUGMENT_NOISE_COPIES} cópias com ruído por amostra")
    print(f"  - Scaling aleatório de velocidade")

    augmented_X = list(X.copy())
    augmented_y = list(y.copy())
    original_count = len(X)

    rng = np.random.default_rng(42)

    for i in range(len(X)):
        sample = X[i]
        label = y[i]

        # 1. Ruído gaussiano
        for _ in range(AUGMENT_NOISE_COPIES):
            noisy = sample + rng.normal(0, NOISE_STD, sample.shape)
            augmented_X.append(noisy)
            augmented_y.append(label)

        # 2. Scaling de velocidade (multiplica features de velocidade por fator aleatório)
        # Isto simula o gesto ser feito mais rápido ou mais devagar
        scale_factor = rng.uniform(0.7, 1.3)
        scaled = sample.copy()
        # Features de velocidade começam no índice 63 (após os 63 de pose média)
        # Velocidades: 63:81 (18 features), Direção: 81:84, Magnitude: 84:90
        scaled[63:90] *= scale_factor
        augmented_X.append(scaled)
        augmented_y.append(label)

    augmented_X = np.array(augmented_X)
    augmented_y = np.array(augmented_y)

    multiplier = len(augmented_X) / original_count
    print(f"  [OK] {original_count} -> {len(augmented_X)} amostras ({multiplier:.1f}x)")

    return augmented_X, augmented_y


# ==========================================
# 3. CARREGAR DADOS
# ==========================================
def load_data():
    if not os.path.exists(DATASET_CSV):
        print(f"[ERRO] Arquivo '{DATASET_CSV}' não encontrado.")
        print("Rode primeiro: python collect_dynamic_landmarks.py")
        return None, None

    df = pd.read_csv(DATASET_CSV)
    print(f"[INFO] Dataset carregado: {len(df)} sequências")
    print(f"[INFO] Classes: {sorted(df['label'].unique())}")
    print(f"[INFO] Distribuição:\n{df['label'].value_counts().sort_index()}\n")

    X = df.drop("label", axis=1).values.astype(float)
    y = df["label"].values

    return X, y


# ==========================================
# 4. TREINAR MODELO
# ==========================================
def train_model(X_train, y_train, X_test, y_test):
    """Treina o classificador para gestos dinâmicos."""

    model = HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=6,
        learning_rate=0.1,
        min_samples_leaf=5,
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print(f"\n{'=' * 55}")
    print(f"  TREINANDO: Classificador Dinâmico (H, J, Z)")
    print(f"{'=' * 55}")

    t0 = time.time()
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    cv_time = time.time() - t0

    print(f"  Cross-Validation (5-Fold):")
    print(f"    Scores: {[f'{s:.3f}' for s in cv_scores]}")
    print(f"    Média:  {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
    print(f"    Tempo:  {cv_time:.1f}s")

    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"  Acurácia no Teste: {test_acc * 100:.1f}%")
    print(f"  Tempo de treino:   {train_time:.1f}s")

    # Relatório detalhado
    print(f"\n  Relatório por classe:")
    print(classification_report(y_test, y_pred))

    # Matriz de confusão
    labels_sorted = sorted(set(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    print(f"  Matriz de Confusão:")
    header = "      " + "  ".join(f"{l:>3}" for l in labels_sorted)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>3}" for v in row)
        print(f"  {labels_sorted[i]:>3}  {row_str}")

    return model, cv_scores.mean(), test_acc


# ==========================================
# 5. MAIN
# ==========================================
def main():
    total_start = time.time()

    X, y = load_data()
    if X is None:
        return

    # Data Augmentation
    X_aug, y_aug = augment_dynamic_features(X, y)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_aug, y_aug, test_size=0.15, random_state=42, stratify=y_aug
    )
    print(f"\n[INFO] Split: {len(X_train)} treino / {len(X_test)} teste")

    # Treinar
    model, cv_mean, test_acc = train_model(X_train, y_train, X_test, y_test)

    # Retreinar com todos os dados
    print(f"\n[INFO] Retreinando com TODOS os dados ({len(X_aug)} amostras)...")
    model.fit(X_aug, y_aug)

    # Salvar
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_OUTPUT)
    model_size = os.path.getsize(MODEL_OUTPUT)
    print(f"\n  Modelo salvo: {MODEL_OUTPUT} ({model_size / 1024:.1f} KB)")

    labels_dict = {i: label for i, label in enumerate(sorted(set(y_aug)))}
    with open(LABELS_OUTPUT, "w") as f:
        json.dump(labels_dict, f)
    print(f"  Labels salvas: {LABELS_OUTPUT}")

    print(f"\n{'=' * 55}")
    print(f"  [OK] TREINAMENTO DINÂMICO CONCLUÍDO!")
    print(f"  [OK] Acurácia média (CV): {cv_mean * 100:.1f}%")
    print(f"  [OK] Acurácia no teste: {test_acc * 100:.1f}%")
    print(f"  [OK] Tamanho: {model_size / 1024:.1f} KB")
    print(f"{'=' * 55}")

    total_time = time.time() - total_start
    print(f"\n  Tempo total: {total_time:.0f}s ({total_time/60:.1f} min)")


if __name__ == "__main__":
    main()
