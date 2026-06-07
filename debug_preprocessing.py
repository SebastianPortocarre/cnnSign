import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import os

print("=== DEBUG PREPROCESAMIENTO ===")

# Cargar modelo
model = load_model('sign_language_model.h5')
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
          'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

def load_dataset_sample(letter='A'):
    """Cargar una imagen del dataset para comparar"""
    dataset_path = f"ASL ALphabet/asl_alphabet_train/asl_alphabet_train/{letter}/{letter}1.jpg"
    
    if os.path.exists(dataset_path):
        # Cargar como lo hace el entrenamiento
        img = load_img(dataset_path, target_size=(28, 28), color_mode='grayscale')
        img_array = img_to_array(img) / 255.0
        return img_array.reshape(28, 28), img_array.reshape(1, 28, 28, 1)
    else:
        print(f"❌ No se encontró {dataset_path}")
        return None, None

def preprocess_camera_frame(frame):
    """Mismo preprocesamiento que usa la app"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (28, 28))
    normalized = resized.astype(np.float32) / 255.0
    reshaped = normalized.reshape(1, 28, 28, 1)
    return normalized, reshaped

def debug_camera():
    """Debug interactivo con cámara"""
    print("🎥 Iniciando debug de cámara...")
    print("Presiona 'c' para capturar y analizar")
    print("Presiona 'q' para salir")
    
    # Probar diferentes índices de cámara
    camera = None
    for i in [0, 1, 2]:
        print(f"Probando cámara índice {i}...")
        test_cam = cv2.VideoCapture(i)
        if test_cam.isOpened():
            ret, frame = test_cam.read()
            if ret:
                print(f"✅ Cámara {i} funciona: {frame.shape}")
                camera = test_cam
                break
            else:
                print(f"❌ Cámara {i} se abre pero no lee frames")
        test_cam.release()
    
    if camera is None:
        print("❌ No se encontró cámara funcional")
        return
    
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        success, frame = camera.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        roi_size = 200
        x = width - roi_size - 30
        y = 80
        
        roi = frame[y:y+roi_size, x:x+roi_size]
        
        # Dibujar ROI
        cv2.rectangle(frame, (x, y), (x+roi_size, y+roi_size), (0, 255, 0), 2)
        cv2.putText(frame, "ROI - Presiona 'c' para capturar", (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Debug Camera', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # Analizar captura
            analyze_capture(roi)
    
    camera.release()
    cv2.destroyAllWindows()

def analyze_capture(roi_frame):
    """Analizar una captura paso a paso"""
    print("\n🔍 ANALIZANDO CAPTURA...")
    
    if roi_frame.size == 0:
        print("❌ ROI vacío")
        return
    
    # Procesar frame de cámara
    processed_camera, camera_input = preprocess_camera_frame(roi_frame)
    
    # Predecir
    predictions = model.predict(camera_input, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = float(np.max(predictions[0]))
    predicted_letter = labels[predicted_class]
    
    print(f"Predicción: {predicted_letter} ({confidence:.3f})")
    
    # Top 5 predicciones
    top_indices = np.argsort(predictions[0])[-5:][::-1]
    print("Top 5 predicciones:")
    for i, idx in enumerate(top_indices):
        print(f"  {i+1}. {labels[idx]}: {predictions[0][idx]:.3f}")
    
    # Cargar muestra del dataset para comparar
    dataset_img, dataset_input = load_dataset_sample(predicted_letter)
    
    # Crear visualización
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Fila 1: Procesamiento de cámara
    axes[0, 0].imshow(roi_frame)
    axes[0, 0].set_title('ROI Original de Cámara')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY), cmap='gray')
    axes[0, 1].set_title('Convertido a Grayscale')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(processed_camera, cmap='gray')
    axes[0, 2].set_title(f'Procesado 28x28\nPredicción: {predicted_letter} ({confidence:.1%})')
    axes[0, 2].axis('off')
    
    # Fila 2: Comparación con dataset
    if dataset_img is not None:
        axes[1, 0].imshow(dataset_img, cmap='gray')
        axes[1, 0].set_title(f'Dataset: {predicted_letter}')
        axes[1, 0].axis('off')
        
        # Diferencia
        diff = np.abs(processed_camera - dataset_img)
        axes[1, 1].imshow(diff, cmap='hot')
        axes[1, 1].set_title('Diferencia')
        axes[1, 1].axis('off')
        
        # Estadísticas
        axes[1, 2].text(0.1, 0.8, f'Cámara - Stats:', fontsize=12, weight='bold')
        axes[1, 2].text(0.1, 0.7, f'Min: {processed_camera.min():.3f}', fontsize=10)
        axes[1, 2].text(0.1, 0.6, f'Max: {processed_camera.max():.3f}', fontsize=10)
        axes[1, 2].text(0.1, 0.5, f'Mean: {processed_camera.mean():.3f}', fontsize=10)
        
        axes[1, 2].text(0.1, 0.3, f'Dataset - Stats:', fontsize=12, weight='bold')
        axes[1, 2].text(0.1, 0.2, f'Min: {dataset_img.min():.3f}', fontsize=10)
        axes[1, 2].text(0.1, 0.1, f'Max: {dataset_img.max():.3f}', fontsize=10)
        axes[1, 2].text(0.1, 0.0, f'Mean: {dataset_img.mean():.3f}', fontsize=10)
        axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'debug_analysis_{predicted_letter}.png', dpi=150)
    plt.show()
    
    print(f"💾 Análisis guardado como 'debug_analysis_{predicted_letter}.png'")

if __name__ == "__main__":
    debug_camera()