import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Cargar dataset
train_df = pd.read_csv('sign_dataset/sign_mnist_train.csv')
test_df = pd.read_csv('sign_dataset/sign_mnist_test.csv')

# Análisis de distribución de clases
train_counts = train_df['label'].value_counts().sort_index()
test_counts = test_df['label'].value_counts().sort_index()

print("=== Análisis del Dataset ===")
print(f"Total muestras entrenamiento: {len(train_df)}")
print(f"Total muestras prueba: {len(test_df)}")
print()

print("Distribución por letra:")
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
          'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']

for i in range(25):
    train_count = train_counts.get(i, 0)
    test_count = test_counts.get(i, 0)
    letter = labels[i]
    print(f"{letter}: Train={train_count:4d}, Test={test_count:3d}, Total={train_count+test_count:4d}")

# Verificar si hay clases faltantes
missing_labels = []
for i in range(25):
    if i not in train_counts.index:
        missing_labels.append(labels[i])

if missing_labels:
    print(f"\n❌ PROBLEMA: Faltan las letras: {missing_labels}")
else:
    print(f"\n✅ Todas las letras (A-Y) están presentes en el dataset")

# Mostrar algunas muestras para verificar la calidad
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Muestras del Dataset (primeras 10)')

for i in range(10):
    row = i // 5
    col = i % 5
    
    sample = train_df.iloc[i]
    label = sample['label']
    pixels = sample.drop('label').values
    image = pixels.reshape(28, 28)
    
    axes[row, col].imshow(image, cmap='gray')
    axes[row, col].set_title(f'Label: {label} ({labels[label]})')
    axes[row, col].axis('off')

plt.tight_layout()
plt.savefig('dataset_analysis.png')
print(f"\nGráfico guardado como 'dataset_analysis.png'")

# Análisis de balance
print(f"\nAnálisis de balance:")
print(f"Clase más frecuente: {labels[train_counts.idxmax()]} con {train_counts.max()} muestras")
print(f"Clase menos frecuente: {labels[train_counts.idxmin()]} con {train_counts.min()} muestras")
ratio = train_counts.max() / train_counts.min()
print(f"Ratio desbalance: {ratio:.2f}x")

if ratio > 3:
    print("⚠️  ADVERTENCIA: Dataset muy desbalanceado!")