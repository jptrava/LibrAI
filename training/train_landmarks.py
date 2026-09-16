"""
TRAIN_LANDMARKS.PY — Treina o Classificador de LIBRAS Baseado em Landmarks
===========================================================================
Pipeline avançado com:
  1. Data Augmentation (rotações 3D, espelhamento, ruído gaussiano)
  2. Comparação de 3 modelos (Random Forest, Gradient Boosting, MLP)
  3. Seleção automática do melhor modelo

USO:
    python train_landmarks.py

PRÉ-REQUISITO:
    Ter rodado collect_landmarks_from_dataset.py para gerar o landmarks_dataset.csv.
"""

import os
import json
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# ==========================================
# 1. CONFIGURACOES
# ==========================================
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

DATASET_CSV = str(PROJECT_ROOT / "landmarks_dataset.csv")
MODEL_OUTPUT = str(MODELS_DIR / "landmark_model.pkl")
LABELS_OUTPUT = str(MODELS_DIR / "landmark_labels.json")

# Data Augmentation
AUGMENT_ROTATIONS = 2       # Numero de rotacoes aleatorias por amostra
AUGMENT_NOISE_COPIES = 1    # Copias com ruido gaussiano por amostra
NOISE_STD = 0.02            # Desvio padrao do ruido
ROTATION_RANGE = 15         # Graus maximo de rotacao (em cada eixo)


# ==========================================
# 2. DATA AUGMENTATION
# ==========================================
def rotation_matrix_3d(angle_x, angle_y, angle_z):
    """Cria uma matriz de rotacao 3D a partir de angulos em graus."""
    ax, ay, az = np.radians(angle_x), np.radians(angle_y), np.radians(angle_z)

    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(ax), -np.sin(ax)],
        [0, np.sin(ax),  np.cos(ax)]
    ])
    Ry = np.array([
        [ np.cos(ay), 0, np.sin(ay)],
        [0, 1, 0],
        [-np.sin(ay), 0, np.cos(ay)]
    ])
    Rz = np.array([
        [np.cos(az), -np.sin(az), 0],
        [np.sin(az),  np.cos(az), 0],
        [0, 0, 1]
    ])
    return Rz @ Ry @ Rx


def augment_landmarks(X, y):
    """
    Aplica Data Augmentation nos landmarks:
    1. Rotacoes 3D aleatorias (simula angulos diferentes da mao)
    2. Espelhamento horizontal (simula mao esquerda/direita)
    3. Ruido gaussiano (simula imprecisao do MediaPipe)
    """
    print(f"\n[INFO] Aplicando Data Augmentation...")
    print(f"  - {AUGMENT_ROTATIONS} rotacoes aleatorias por amostra")
    print(f"  - {AUGMENT_NOISE_COPIES} copias com ruido por amostra")
    print(f"  - Espelhamento horizontal (1 copia)")

    augmented_X = list(X.copy())
    augmented_y = list(y.copy())
    original_count = len(X)

    rng = np.random.default_rng(42)

    for i in range(len(X)):
        sample = X[i].reshape(21, 3)
        label = y[i]

        # 1. Rotacoes 3D aleatorias
        for _ in range(AUGMENT_ROTATIONS):
            angle_x = rng.uniform(-ROTATION_RANGE, ROTATION_RANGE)
            angle_y = rng.uniform(-ROTATION_RANGE, ROTATION_RANGE)
            angle_z = rng.uniform(-ROTATION_RANGE / 2, ROTATION_RANGE / 2)
            R = rotation_matrix_3d(angle_x, angle_y, angle_z)
            rotated = (R @ sample.T).T

            # Re-normalizar apos rotacao
            rotated -= rotated[0].copy()
            palm_size = np.linalg.norm(rotated[9])
            if palm_size > 0:
                rotated /= palm_size

            augmented_X.append(rotated.flatten())
            augmented_y.append(label)

        # 2. Espelhamento horizontal (inverter x)
        mirrored = sample.copy()
        mirrored[:, 0] = -mirrored[:, 0]  # Inverte eixo X
        mirrored -= mirrored[0].copy()
        palm_size = np.linalg.norm(mirrored[9])
        if palm_size > 0:
            mirrored /= palm_size
        augmented_X.append(mirrored.flatten())
        augmented_y.append(label)

        # 3. Ruido gaussiano
        for _ in range(AUGMENT_NOISE_COPIES):
            noisy = sample + rng.normal(0, NOISE_STD, sample.shape)
            noisy -= noisy[0].copy()
            palm_size = np.linalg.norm(noisy[9])
            if palm_size > 0:
                noisy /= palm_size
            augmented_X.append(noisy.flatten())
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
        print(f"[ERRO] Arquivo '{DATASET_CSV}' nao encontrado.")
        print("Rode primeiro: python collect_landmarks_from_dataset.py")
        return None, None, None

    df = pd.read_csv(DATASET_CSV)
    print(f"[INFO] Dataset carregado: {len(df)} amostras")
    print(f"[INFO] Classes: {sorted(df['label'].unique())}")
    print(f"[INFO] Distribuicao:\n{df['label'].value_counts().sort_index()}\n")

    X = df.drop("label", axis=1).values  # 63 features (21 pontos x 3 coords)
    y = df["label"].values

    return X, y, df


# ==========================================
# 4. TREINAR E COMPARAR MODELOS
# ==========================================
def train_and_compare(X_train, y_train, X_test, y_test):
    """Treina Random Forest e Gradient Boosting, retorna o melhor."""

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=500,
            max_depth=8,
            learning_rate=0.1,
            min_samples_leaf=5,
            random_state=42,
        ),
    }

    results = {}
    best_name = None
    best_cv_score = 0

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\n{'=' * 55}")
        print(f"  TREINANDO: {name}")
        print(f"{'=' * 55}")

        t0 = time.time()

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        cv_time = time.time() - t0

        print(f"  Cross-Validation (5-Fold):")
        print(f"    Scores: {[f'{s:.3f}' for s in cv_scores]}")
        print(f"    Media:  {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
        print(f"    Tempo:  {cv_time:.1f}s")

        # Treinar no conjunto completo de treino e testar
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)

        print(f"  Acuracia no Teste: {test_acc * 100:.1f}%")
        print(f"  Tempo de treino:   {train_time:.1f}s")

        results[name] = {
            "model": model,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "test_acc": test_acc,
            "y_pred": y_pred,
        }

        if cv_scores.mean() > best_cv_score:
            best_cv_score = cv_scores.mean()
            best_name = name

    return results, best_name


# ==========================================
# 5. EXIBIR RELATORIO DETALHADO
# ==========================================
def show_detailed_report(results, best_name, y_test, all_labels):
    print(f"\n\n{'=' * 55}")
    print(f"  COMPARACAO FINAL DOS MODELOS")
    print(f"{'=' * 55}")

    for name, r in results.items():
        marker = " <-- MELHOR" if name == best_name else ""
        print(f"\n  {name}:")
        print(f"    CV:    {r['cv_mean']*100:.1f}% +/- {r['cv_std']*100:.1f}%")
        print(f"    Teste: {r['test_acc']*100:.1f}%{marker}")

    # Relatorio detalhado do melhor modelo
    best = results[best_name]
    print(f"\n\n{'=' * 55}")
    print(f"  RELATORIO DETALHADO: {best_name}")
    print(f"{'=' * 55}")
    print(classification_report(y_test, best["y_pred"]))

    # Matriz de confusao
    labels_sorted = sorted(set(all_labels))
    cm = confusion_matrix(y_test, best["y_pred"], labels=labels_sorted)
    print(f"  Matriz de Confusao:")
    header = "      " + "  ".join(f"{l:>3}" for l in labels_sorted)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>3}" for v in row)
        print(f"  {labels_sorted[i]:>3}  {row_str}")

    # Mostrar confusoes especificas
    print(f"\n  Confusoes encontradas:")
    found_confusion = False
    for i, true_label in enumerate(labels_sorted):
        for j, pred_label in enumerate(labels_sorted):
            if i != j and cm[i][j] > 0:
                print(f"    {true_label} -> {pred_label}: {cm[i][j]} erros")
                found_confusion = True
    if not found_confusion:
        print(f"    Nenhuma confusao! Modelo perfeito no teste.")


# ==========================================
# 6. SALVAR MODELO
# ==========================================
def save_model(model, labels, accuracy, model_name):
    joblib.dump(model, MODEL_OUTPUT)
    model_size = os.path.getsize(MODEL_OUTPUT)
    print(f"\n  Modelo salvo: {MODEL_OUTPUT} ({model_size / 1024:.1f} KB)")

    labels_dict = {i: label for i, label in enumerate(sorted(set(labels)))}
    with open(LABELS_OUTPUT, "w") as f:
        json.dump(labels_dict, f)
    print(f"  Labels salvas: {LABELS_OUTPUT}")

    print(f"\n{'=' * 55}")
    print(f"  [OK] TREINAMENTO CONCLUIDO!")
    print(f"  [OK] Modelo: {model_name}")
    print(f"  [OK] Acuracia media (CV): {accuracy * 100:.1f}%")
    print(f"  [OK] Tamanho: {model_size / 1024:.1f} KB")
    print(f"{'=' * 55}")
    print(f"\n  O modelo esta pronto para usar no server.py e app_inference.py!")


# ==========================================
# 7. MAIN
# ==========================================
def main():
    total_start = time.time()

    X, y, df = load_data()
    if X is None:
        return

    # Verificar amostras minimas
    min_samples = df["label"].value_counts().min()
    if min_samples < 10:
        print(f"[AVISO] Algumas classes tem poucas amostras ({min_samples}).")
        print("Considere coletar mais dados para melhores resultados.\n")

    # Data Augmentation
    X_aug, y_aug = augment_landmarks(X, y)

    # Split treino/teste (usando dados augmentados)
    X_train, X_test, y_train, y_test = train_test_split(
        X_aug, y_aug, test_size=0.15, random_state=42, stratify=y_aug
    )
    print(f"\n[INFO] Split: {len(X_train)} treino / {len(X_test)} teste")

    # Treinar e comparar
    results, best_name = train_and_compare(X_train, y_train, X_test, y_test)

    # Relatorio detalhado
    show_detailed_report(results, best_name, y_test, y_aug)

    # Retreinar o melhor modelo com TODOS os dados augmentados
    print(f"\n[INFO] Retreinando {best_name} com TODOS os dados ({len(X_aug)} amostras)...")
    best_model = results[best_name]["model"]
    best_model.fit(X_aug, y_aug)

    # Salvar
    save_model(best_model, y_aug, results[best_name]["cv_mean"], best_name)

    total_time = time.time() - total_start
    print(f"\n  Tempo total: {total_time:.0f}s ({total_time/60:.1f} min)")


if __name__ == "__main__":
    main()
