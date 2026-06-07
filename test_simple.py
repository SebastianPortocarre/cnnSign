#!/usr/bin/env python3
import cv2
import numpy as np
from tensorflow.keras.models import load_model

print("🚀 Prueba simple de reconocimiento ASL")

# Cargar modelo
try:
    model = load_model('sign_language_model.h5')
    print("✅ Modelo cargado")
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")
    exit(1)

# Labels ASL
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
          'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

# Función de preprocesamiento
def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (28, 28))
    normalized = resized.astype(np.float32) / 255.0
    reshaped = normalized.reshape(1, 28, 28, 1)
    return reshaped

# Inicializar cámara
cap = None
for i in [0, 1, 2]:
    print(f"Probando cámara {i}...")
    test_cap = cv2.VideoCapture(i)
    if test_cap.isOpened():
        ret, frame = test_cap.read()
        if ret:
            print(f"✅ Cámara {i} funciona: {frame.shape}")
            cap = test_cap
            break
        else:
            test_cap.release()
    else:
        test_cap.release()

if cap is None:
    print("❌ No se encontró cámara funcional")
    exit(1)

# Configurar cámara
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\n🎥 INSTRUCCIONES:")
print("- Pon tu mano en el cuadro VERDE")
print("- Presiona 'q' para salir")
print("- Presiona 'c' para capturar y analizar")
print("- Presiona ESPACIO para pausar/reanudar")

paused = False
capture_count = 0

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Voltear horizontalmente
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        
        # ROI centrado
        roi_size = 150
        x = width // 2 - roi_size // 2
        y = height // 2 - roi_size // 2
        
        # Extraer ROI
        roi = frame[y:y+roi_size, x:x+roi_size]
        
        # Procesar y predecir
        processed = preprocess_frame(roi)
        predictions = model.predict(processed, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        predicted_letter = labels[predicted_class]
        
        # Dibujar ROI
        color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+roi_size, y+roi_size), color, 3)
        
        # Texto de predicción
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 0, 0), -1)
        cv2.putText(frame, f'Letra: {predicted_letter}', (15, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f'Confianza: {confidence:.1%}', (15, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Instrucciones
        cv2.putText(frame, 'Pon tu mano en el cuadro - Q:salir C:capturar ESPACIO:pausa', 
                   (10, height-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Mostrar frame
    cv2.imshow('ASL Recognition Test', frame)
    
    # Manejar teclas
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):  # Espacio para pausar
        paused = not paused
        print(f"{'⏸️  Pausado' if paused else '▶️  Reanudado'}")
    elif key == ord('c'):  # Capturar
        capture_count += 1
        cv2.imwrite(f'capture_{capture_count}.jpg', roi)
        cv2.imwrite(f'capture_processed_{capture_count}.jpg', 
                   (processed[0, :, :, 0] * 255).astype(np.uint8))
        print(f"📸 Captura {capture_count}: {predicted_letter} ({confidence:.1%})")

# Limpiar
cap.release()
cv2.destroyAllWindows()
print("✅ Prueba terminada")