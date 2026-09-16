import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import json
import os
import io

# ==========================================
# CONFIGURAÇÕES
# ==========================================
IMG_SIZE = (128, 128)  # Resolução maior para capturar detalhes dos dedos
BATCH_SIZE = 32
DATASET_PATH = os.path.join('dataset', 'train')
MODEL_NAME = 'handtracker_mobilenetv2.h5'


# ==========================================
# JPEG AUGMENTATION — Simula compressão web
# ==========================================
def jpeg_augmentation(image):
    """
    Aplica compressão JPEG aleatória na imagem para simular
    as condições que o modelo encontrará no navegador web.
    Qualidade varia de 40 a 95 (o navegador envia ~92).
    """
    try:
        from PIL import Image
        # image chega como numpy array float32 [0, 1]
        img_uint8 = (image * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8)

        # Compressão JPEG aleatória
        quality = np.random.randint(40, 96)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        pil_img = Image.open(buffer)

        result = np.array(pil_img).astype(np.float32) / 255.0
        return result
    except Exception:
        return image


def build_model(num_classes):
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(128, 128, 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.4)(x)    # Mais regularização para 21 classes
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    return model, base_model


def train():
    if not os.path.exists(DATASET_PATH):
        print(f"Erro: Pasta '{DATASET_PATH}' não encontrada. Baixe o dataset do Kaggle e extraia aqui.")
        return

    # Data augmentation para treino — COM simulação de condições web
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=25,
        zoom_range=0.2,
        width_shift_range=0.15,
        height_shift_range=0.15,
        brightness_range=[0.75, 1.25],
        shear_range=0.15,
        channel_shift_range=25.0,    # Variação de cor para diferentes iluminações
        horizontal_flip=False,       # NUNCA espelhar sinais de LIBRAS!
        fill_mode='nearest',
        preprocessing_function=jpeg_augmentation,  # Simula compressão JPEG do navegador
    )

    # Validação SEM augmentation — mede a performance real
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
    )

    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    validation_generator = val_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )

    class_indices = train_generator.class_indices
    labels = {v: k for k, v in class_indices.items()}
    with open('class_labels.json', 'w') as f:
        json.dump(labels, f)

    num_classes = len(class_indices)
    print(f"\n[INFO] Classes encontradas: {num_classes}")
    print(f"[INFO] Amostras de treino: {train_generator.samples}")
    print(f"[INFO] Amostras de validação: {validation_generator.samples}")
    print(f"[INFO] Resolução: {IMG_SIZE}")

    model, base_model = build_model(num_classes)

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            'best_handtracker_mobilenetv2.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]

    # ==========================================
    # FASE 1: Transfer Learning (cabeça do modelo)
    # ==========================================
    print("\n--- FASE 1: Transfer Learning ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=20,
        callbacks=callbacks,
        verbose=1
    )

    # ==========================================
    # FASE 2: Fine-Tuning (descongelar parte do backbone)
    # ==========================================
    print("\n--- FASE 2: Fine-Tuning ---")
    base_model.trainable = True
    for layer in base_model.layers[:100]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history_finetune = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=15,
        callbacks=callbacks,
        verbose=1
    )

    model.save(MODEL_NAME)
    print(f"\nModelo salvo como {MODEL_NAME} com sucesso!")
    print("O melhor checkpoint também foi salvo como best_handtracker_mobilenetv2.h5")

    # Mostra métricas finais
    val_loss, val_acc = model.evaluate(validation_generator, verbose=0)
    print(f"\n{'='*50}")
    print(f"  RESULTADO FINAL")
    print(f"  Val Loss:     {val_loss:.4f}")
    print(f"  Val Accuracy: {val_acc*100:.1f}%")
    print(f"{'='*50}")


if __name__ == '__main__':
    train()
