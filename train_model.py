import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
import json
import os

# Configurações baseadas no artigo
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
DATASET_PATH = os.path.join('dataset', 'train')
MODEL_NAME = 'handtracker_mobilenetv2.h5'

def build_model(num_classes):
    # Base Convolucional: MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(64, 64, 3))
    
    # Fase 1: Congelar os pesos
    base_model.trainable = False 
    
    # Top Model (Classificador) - Estrutura exata do artigo
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model, base_model

def train():
    if not os.path.exists(DATASET_PATH):
        print(f"Erro: Pasta '{DATASET_PATH}' não encontrada. Baixe o dataset do Kaggle e extraia aqui.")
        return

    # Data Augmentation e Particionamento (80% treino / 20% validação)
    datagen = ImageDataGenerator(
        rescale=1./255, # Normalização RGB
        validation_split=0.2,
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.15,
        height_shift_range=0.15,
        brightness_range=[0.8, 1.2]
    )

    train_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    # Salvar o mapeamento de classes para a inferência
    class_indices = train_generator.class_indices
    labels = {v: k for k, v in class_indices.items()}
    with open('class_labels.json', 'w') as f:
        json.dump(labels, f)

    num_classes = len(class_indices)
    model, base_model = build_model(num_classes)

    print("\n--- FASE 1: Transfer Learning (Treinando apenas o Top Model) ---")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    model.fit(train_generator, validation_data=validation_generator, epochs=10)

    print("\n--- FASE 2: Fine-Tuning (Ajuste Fino) ---")
    base_model.trainable = True
    # Congelar as primeiras 100 camadas da MobileNetV2, treinando apenas as superiores
    for layer in base_model.layers[:100]:
        layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), # Taxa menor
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    model.fit(train_generator, validation_data=validation_generator, epochs=15)

    model.save(MODEL_NAME)
    print(f"\nModelo salvo como {MODEL_NAME} com sucesso!")

if __name__ == '__main__':
    train()