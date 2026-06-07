import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

print("=== CNN PASO A PASO ===")
print("Vamos a construir y entrenar CNNs de diferentes complejidades\n")

def load_and_prepare_data():
    """Cargar y preparar los datos correctamente"""
    print("1️⃣ Cargando datos...")
    
    # Leer archivos CSV línea por línea (método simple)
    train_data = []
    with open('sign_dataset/sign_mnist_train.csv', 'r') as f:
        lines = f.readlines()[1:]  # Skip header
        for line in lines[:5000]:  # Solo usar 5000 muestras para pruebas rápidas
            values = [float(x) for x in line.strip().split(',')]
            train_data.append(values)
    
    train_data = np.array(train_data)
    
    # Separar labels y pixels
    y_train_raw = train_data[:, 0].astype(int)
    X_train_raw = train_data[:, 1:]
    
    print(f"   Datos cargados: {X_train_raw.shape[0]} muestras")
    print(f"   Labels únicos: {np.unique(y_train_raw)}")
    
    # 2️⃣ Mapear etiquetas (eliminar gap del 9)
    print("2️⃣ Mapeando etiquetas...")
    def map_labels(labels):
        mapped = labels.copy()
        mapped[labels >= 10] = labels[labels >= 10] - 1
        return mapped
    
    y_train = map_labels(y_train_raw)
    print(f"   Labels después del mapeo: {np.unique(y_train)}")
    
    # 3️⃣ Preparar imágenes
    print("3️⃣ Preparando imágenes...")
    X_train = X_train_raw.reshape(-1, 28, 28, 1) / 255.0
    y_train = to_categorical(y_train, 24)
    
    print(f"   Forma de X: {X_train.shape}")
    print(f"   Forma de y: {y_train.shape}")
    print(f"   Rango de píxeles: {X_train.min():.2f} a {X_train.max():.2f}")
    
    return X_train, y_train

def create_simple_cnn():
    """Modelo CNN MUY simple - solo 1 capa convolucional"""
    print("\n🏗️ Creando CNN Simple (1 Conv + 1 Dense)...")
    
    model = models.Sequential([
        # Una sola capa convolucional
        layers.Conv2D(16, (5, 5), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        
        # Aplanar y clasificar
        layers.Flatten(),
        layers.Dense(24, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("   Arquitectura:")
    print(f"   • Conv2D: 16 filtros de 5x5")
    print(f"   • MaxPool: 2x2")
    print(f"   • Flatten")
    print(f"   • Dense: 24 clases")
    print(f"   • Total parámetros: {model.count_params():,}")
    
    return model

def create_medium_cnn():
    """Modelo CNN mediano - 2 capas convolucionales"""
    print("\n🏗️ Creando CNN Mediana (2 Conv + 1 Dense)...")
    
    model = models.Sequential([
        # Primera capa convolucional
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        
        # Segunda capa convolucional
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Aplanar y clasificar
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(24, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("   Arquitectura:")
    print(f"   • Conv2D: 16 filtros de 3x3")
    print(f"   • MaxPool: 2x2")
    print(f"   • Conv2D: 32 filtros de 3x3")
    print(f"   • MaxPool: 2x2")
    print(f"   • Dense: 64 neuronas")
    print(f"   • Dense: 24 clases")
    print(f"   • Total parámetros: {model.count_params():,}")
    
    return model

def create_complex_cnn():
    """Modelo CNN complejo - 3 capas convolucionales + dropout"""
    print("\n🏗️ Creando CNN Compleja (3 Conv + Dropout)...")
    
    model = models.Sequential([
        # Primera capa
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        
        # Segunda capa
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Tercera capa
        layers.Conv2D(64, (3, 3), activation='relu'),
        
        # Clasificación con dropout
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(24, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("   Arquitectura:")
    print(f"   • Conv2D: 32 filtros de 3x3")
    print(f"   • MaxPool: 2x2")
    print(f"   • Conv2D: 64 filtros de 3x3")
    print(f"   • MaxPool: 2x2")
    print(f"   • Conv2D: 64 filtros de 3x3")
    print(f"   • Dropout: 0.5")
    print(f"   • Dense: 64 neuronas + Dropout")
    print(f"   • Dense: 24 clases")
    print(f"   • Total parámetros: {model.count_params():,}")
    
    return model

def train_model(model, X_train, y_train, name, epochs=15):
    """Entrenar un modelo y devolver historial"""
    print(f"\n🚀 Entrenando {name}...")
    
    # Dividir en entrenamiento y validación
    split = int(0.8 * len(X_train))
    X_tr, X_val = X_train[:split], X_train[split:]
    y_tr, y_val = y_train[:split], y_train[split:]
    
    history = model.fit(
        X_tr, y_tr,
        batch_size=32,
        epochs=epochs,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    # Evaluar
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"   ✅ Precisión final: {val_acc:.4f}")
    
    return history, val_acc

def compare_models():
    """Función principal para comparar diferentes modelos"""
    # Cargar datos
    X_train, y_train = load_and_prepare_data()
    
    # Crear modelos
    models_to_test = [
        (create_simple_cnn(), "CNN Simple"),
        (create_medium_cnn(), "CNN Mediana"),
        (create_complex_cnn(), "CNN Compleja")
    ]
    
    results = []
    
    for model, name in models_to_test:
        history, accuracy = train_model(model, X_train, y_train, name, epochs=20)
        results.append((name, accuracy, model))
        
        # Guardar modelo si es el mejor hasta ahora
        if not results or accuracy > max([r[1] for r in results[:-1]], default=0):
            model.save(f'best_model_so_far.h5')
            print(f"   💾 Guardado como mejor modelo hasta ahora!")
    
    # Resumen final
    print("\n📊 RESUMEN DE RESULTADOS:")
    print("=" * 40)
    for name, accuracy, _ in results:
        print(f"{name:15} | Precisión: {accuracy:.4f}")
    
    best_model = max(results, key=lambda x: x[1])
    print(f"\n🏆 GANADOR: {best_model[0]} con {best_model[1]:.4f} de precisión")
    
    return best_model[2]

if __name__ == "__main__":
    best_model = compare_models()
    
    print("\n🎯 PRÓXIMOS PASOS:")
    print("1. Usar el mejor modelo para tu aplicación")
    print("2. Experimentar con diferentes hiperparámetros")
    print("3. Probar técnicas como data augmentation")
    print("4. Ajustar preprocesamiento de imágenes en tiempo real")