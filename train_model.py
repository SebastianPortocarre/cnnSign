import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

def load_data():
    train_df = pd.read_csv('sign_dataset/sign_mnist_train.csv')
    test_df = pd.read_csv('sign_dataset/sign_mnist_test.csv')
    
    X_train = train_df.drop('label', axis=1).values
    y_train = train_df['label'].values
    
    X_test = test_df.drop('label', axis=1).values
    y_test = test_df['label'].values
    
    # Mapear etiquetas para eliminar gaps (J=9 no existe en el dataset)
    # Las etiquetas 10-24 se mapean a 9-23
    def map_labels(labels):
        mapped = labels.copy()
        mapped[labels >= 10] = labels[labels >= 10] - 1
        return mapped
    
    y_train = map_labels(y_train)
    y_test = map_labels(y_test)
    
    print(f"Etiquetas únicas después del mapeo: {np.unique(y_train)}")
    print(f"Rango de etiquetas: {y_train.min()} a {y_train.max()}")
    
    X_train = X_train.reshape(-1, 28, 28, 1) / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1) / 255.0
    
    # Ahora tenemos exactamente 24 clases (0-23)
    y_train = to_categorical(y_train, 24)
    y_test = to_categorical(y_test, 24)
    
    return X_train, X_test, y_train, y_test

def create_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(24, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

def main():
    print("Cargando datos...")
    X_train, X_test, y_train, y_test = load_data()
    
    print(f"Tamaño del conjunto de entrenamiento: {X_train.shape}")
    print(f"Tamaño del conjunto de prueba: {X_test.shape}")
    
    print("Creando modelo...")
    model = create_model()
    model.summary()
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    print("Entrenando modelo...")
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=20,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    print("Evaluando modelo...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Precisión en conjunto de prueba: {test_accuracy:.4f}")
    
    print("Guardando modelo...")
    model.save('sign_language_model.h5')
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Entrenamiento')
    plt.plot(history.history['val_accuracy'], label='Validación')
    plt.title('Precisión del modelo')
    plt.xlabel('Época')
    plt.ylabel('Precisión')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Entrenamiento')
    plt.plot(history.history['val_loss'], label='Validación')
    plt.title('Pérdida del modelo')
    plt.xlabel('Época')
    plt.ylabel('Pérdida')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Gráfico de entrenamiento guardado como 'training_history.png'")

if __name__ == "__main__":
    main()