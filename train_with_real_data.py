import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("=== ENTRENANDO CON DATASET REAL ASL ALPHABET ===")

def load_asl_alphabet_data():
    """Cargar el dataset ASL Alphabet real"""
    print("1️⃣ Cargando ASL Alphabet Dataset...")
    
    data_dir = "ASL ALphabet/asl_alphabet_train/asl_alphabet_train"
    letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
               'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    X_data = []
    y_data = []
    
    for label_idx, letter in enumerate(letters):
        letter_dir = os.path.join(data_dir, letter)
        print(f"   Cargando {letter}...", end="")
        
        if not os.path.exists(letter_dir):
            print(f" ❌ No encontrado")
            continue
            
        images = [f for f in os.listdir(letter_dir) if f.endswith('.jpg')]
        
        count = 0
        for img_file in images[:1500]:  # Límite por letra para balancear
            try:
                img_path = os.path.join(letter_dir, img_file)
                
                # Cargar y procesar imagen
                img = load_img(img_path, target_size=(28, 28), color_mode='grayscale')
                img_array = img_to_array(img) / 255.0
                
                X_data.append(img_array)
                y_data.append(label_idx)
                count += 1
                
            except Exception as e:
                continue
        
        print(f" ✅ {count} imágenes")
    
    X_data = np.array(X_data)
    y_data = np.array(y_data)
    
    print(f"\n   Dataset cargado: {X_data.shape[0]} imágenes")
    print(f"   Shape: {X_data.shape}")
    print(f"   Clases: {len(np.unique(y_data))}")
    
    return X_data, y_data, letters

def create_simple_real_cnn():
    """CNN Simple para dataset real"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(26, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def create_medium_real_cnn():
    """CNN Mediana para dataset real"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dense(26, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def create_complex_real_cnn():
    """CNN Compleja para dataset real"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(26, activation='softmax')
    ])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def create_minimal_real_cnn():
    """CNN Minimalista para dataset real"""
    model = models.Sequential([
        layers.Conv2D(16, (5, 5), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(26, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_multiple_models():
    """Entrenar múltiples modelos para comparar"""
    print("\n🚀 ENTRENANDO MÚLTIPLES MODELOS CON ASL ALPHABET")
    
    # Cargar datos
    X, y, letters = load_asl_alphabet_data()
    
    if len(X) == 0:
        print("❌ No se pudieron cargar datos. Verifica la ruta del dataset.")
        return None
        
    # Preparar datos
    print("3️⃣ Preparando datos...")
    y_categorical = to_categorical(y, 26)
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Train: {X_train.shape[0]} muestras")
    print(f"   Test:  {X_test.shape[0]} muestras")
    
    # Modelos a probar
    models_to_test = [
        (create_minimal_real_cnn(), "Minimal", "asl_minimal_model.h5"),
        (create_simple_real_cnn(), "Simple", "asl_simple_model.h5"), 
        (create_medium_real_cnn(), "Medium", "asl_medium_model.h5"),
        (create_complex_real_cnn(), "Complex", "asl_complex_model.h5")
    ]
    
    results = []
    
    for model, name, filename in models_to_test:
        print(f"\n4️⃣ Entrenando modelo {name}...")
        print(f"   Parámetros: {model.count_params():,}")
        
        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4),
            tf.keras.callbacks.ModelCheckpoint(filename, save_best_only=True)
        ]
        
        # Entrenar
        history = model.fit(
            X_train, y_train,
            batch_size=32,
            epochs=25,  # Menos épocas para ir más rápido
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluar
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"   ✅ {name}: {test_acc:.4f} precisión")
        
        results.append((name, test_acc, filename, model))
    
    # Mostrar resultados
    print("\n📊 RESUMEN DE MODELOS ASL:")
    print("=" * 60)
    for name, accuracy, filename, _ in results:
        print(f"{name:10} | {accuracy:.4f} | {filename}")
    
    # Encontrar el mejor
    best_result = max(results, key=lambda x: x[1])
    print(f"\n🏆 MEJOR MODELO: {best_result[0]} ({best_result[1]:.4f})")
    
    # Copiar el mejor como modelo principal
    best_filename = best_result[2]
    os.system(f'cp {best_filename} sign_language_model.h5')
    print(f"✅ Mejor modelo copiado a sign_language_model.h5")
    
    print(f"\n🎯 AHORA PUEDES PROBAR:")
    print(f"python3 app.py  # Con el mejor modelo")
    print(f"\nO probar modelos específicos:")
    for name, _, filename, _ in results:
        print(f"cp {filename} sign_language_model.h5 && python3 app.py  # Probar {name}")
    
    return results

if __name__ == "__main__":
    results = train_multiple_models()
    
    if results:
        print("\n🎉 ENTRENAMIENTO COMPLETADO")
        print("Se generaron 4 modelos diferentes:")
        for name, accuracy, filename, _ in results:
            print(f"  • {name}: {accuracy:.3f} -> {filename}")
        print("\nEl mejor modelo ya está configurado como sign_language_model.h5")
        print("Ejecuta: python3 app.py")
    else:
        print("❌ Error en el entrenamiento. Verifica las rutas.")