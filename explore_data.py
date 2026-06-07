import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("=== EXPLORACIÓN DEL DATASET ===")

# Cargar datos
train_df = pd.read_csv('sign_dataset/sign_mnist_train.csv')

print(f"Tamaño del dataset: {train_df.shape}")
print(f"Columnas: {train_df.columns[:5].tolist()}... (total: {len(train_df.columns)})")

# Ver distribución de clases
label_counts = train_df['label'].value_counts().sort_index()
print(f"\nClases en el dataset: {sorted(train_df['label'].unique())}")
print(f"Total de clases: {len(train_df['label'].unique())}")

# Mapear a letras (sin J=9)
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
          'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']

print("\nDistribución por letra:")
for original_label, count in label_counts.items():
    if original_label < 9:
        letter = labels[original_label]
    else:
        letter = labels[original_label - 1]  # Skip J
    print(f"{original_label:2d} -> {letter}: {count:4d} muestras")

# Mostrar algunas imágenes
fig, axes = plt.subplots(4, 6, figsize=(12, 8))
fig.suptitle('Muestras del Dataset - Primeras 24 imágenes')

for i in range(24):
    row = i // 6
    col = i % 6
    
    sample = train_df.iloc[i]
    original_label = sample['label']
    pixels = sample.drop('label').values
    image = pixels.reshape(28, 28)
    
    # Mapear etiqueta
    if original_label < 9:
        letter = labels[original_label]
    else:
        letter = labels[original_label - 1]
    
    axes[row, col].imshow(image, cmap='gray')
    axes[row, col].set_title(f'{original_label}→{letter}')
    axes[row, col].axis('off')

plt.tight_layout()
plt.savefig('dataset_exploration.png', dpi=150)
print("\n✅ Gráfico guardado como 'dataset_exploration.png'")

# Estadísticas de píxeles
sample_images = []
for i in range(5):
    pixels = train_df.iloc[i].drop('label').values
    sample_images.append(pixels)

sample_images = np.array(sample_images)
print(f"\nEstadísticas de píxeles:")
print(f"Min: {sample_images.min()}")
print(f"Max: {sample_images.max()}")
print(f"Media: {sample_images.mean():.2f}")
print(f"Desviación estándar: {sample_images.std():.2f}")