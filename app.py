from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import json

app = Flask(__name__)

model = load_model('sign_language_model.h5')

# Labels para ASL Alphabet (A-Z completo)
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
          'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

# Variable global para la cámara
camera = None

def init_camera():
    """Inicializar cámara de forma segura"""
    global camera
    if camera is not None:
        return camera
        
    # Intentar cámara índice 1 primero
    camera = cv2.VideoCapture(1)
    if camera.isOpened():
        ret, frame = camera.read()
        if ret:
            print("✅ Cámara del laptop (índice 1) funcionando correctamente")
        else:
            print("❌ Cámara del laptop no puede leer frames")
            camera.release()
            camera = cv2.VideoCapture(0)
            print("🔄 Intentando con cámara índice 0")
    else:
        print("❌ No se puede abrir cámara índice 1, usando índice 0")
        camera = cv2.VideoCapture(0)

    # Configurar resolución más baja para mejor compatibilidad
    if camera.isOpened():
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 15)
    
    return camera

def preprocess_frame(frame):
    # El dataset ASL Alphabet usa imágenes reales a color convertidas a grayscale
    # NO necesitamos invertir ni binarizar
    
    # Convertir a escala de grises (como en el dataset)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Redimensionar a 28x28 igual que el entrenamiento
    resized = cv2.resize(gray, (28, 28))
    
    # Debug: guardar imagen procesada
    cv2.imwrite('debug_processed.jpg', resized)
    
    # Normalizar de 0-255 a 0-1 (igual que el entrenamiento)
    normalized = resized.astype(np.float32) / 255.0
    
    # Agregar debug info
    print(f"Debug preprocessing: min={normalized.min():.3f}, max={normalized.max():.3f}, mean={normalized.mean():.3f}")
    
    # Reshape para el modelo (igual que el entrenamiento)
    reshaped = normalized.reshape(1, 28, 28, 1)
    
    return reshaped

def predict_sign(frame):
    processed_frame = preprocess_frame(frame)
    predictions = model.predict(processed_frame, verbose=0)
    
    # Debug: ver las top 3 predicciones
    top_indices = np.argsort(predictions[0])[-3:][::-1]
    print("Top 3 predicciones:")
    for i, idx in enumerate(top_indices):
        if idx < len(labels):  # Verificar que el índice sea válido
            print(f"  {i+1}. {labels[idx]}: {predictions[0][idx]:.3f}")
    
    predicted_class = np.argmax(predictions[0])
    confidence = float(np.max(predictions[0]))
    
    # Verificar que el índice predicho sea válido
    if predicted_class < len(labels):
        return labels[predicted_class], confidence
    else:
        return "Error", 0.0

def generate_frames():
    cam = init_camera()
    if not cam.isOpened():
        return
        
    while True:
        success, frame = cam.read()
        if not success:
            break
        else:
            frame = cv2.flip(frame, 1)
            
            height, width = frame.shape[:2]
            roi_size = 150  # ROI más pequeño para mejor detección
            x = width // 2 - roi_size // 2  # Centrar horizontalmente
            y = height // 2 - roi_size // 2  # Centrar verticalmente
            
            roi = frame[y:y+roi_size, x:x+roi_size]
            
            if roi.size > 0:
                # Debug: guardar ROI para inspección
                cv2.imwrite('debug_roi.jpg', roi)
                
                # Obtener predicción
                predicted_letter, confidence = predict_sign(roi)
                
                # Determinar color basado en confianza
                if confidence > 0.7:
                    color = (0, 255, 0)  # Verde - alta confianza
                elif confidence > 0.4:
                    color = (0, 255, 255)  # Amarillo - confianza media
                else:
                    color = (0, 0, 255)  # Rojo - baja confianza
                
                # Dibujar rectángulo del ROI
                cv2.rectangle(frame, (x, y), (x+roi_size, y+roi_size), color, 3)
                
                # Agregar texto con fondo para mejor legibilidad
                cv2.rectangle(frame, (x, y-80), (x+300, y), (0, 0, 0), -1)
                cv2.putText(frame, f'Letra: {predicted_letter}', (x+5, y-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
                cv2.putText(frame, f'Confianza: {confidence:.1%}', (x+5, y-15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                # Mostrar versión procesada en miniatura
                processed = preprocess_frame(roi)
                processed_display = (processed[0, :, :, 0] * 255).astype(np.uint8)
                processed_display = cv2.resize(processed_display, (100, 100))
                processed_display = cv2.applyColorMap(processed_display, cv2.COLORMAP_JET)
                
                # Colocar imagen procesada en la esquina
                frame[10:110, 10:110] = processed_display
                cv2.putText(frame, 'Procesado', (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Instrucciones
                cv2.putText(frame, 'Coloca tu mano en el cuadro CENTRAL', (20, height-30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f'ROI: {roi_size}x{roi_size} en ({x},{y})', (20, height-60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict', methods=['POST'])
def predict():
    cam = init_camera()
    if not cam.isOpened():
        return jsonify({'error': 'No se pudo inicializar la cámara'})
        
    success, frame = cam.read()
    if success:
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        roi_size = 150  # Mismo tamaño que en generate_frames
        x = width // 2 - roi_size // 2  # Centrar horizontalmente
        y = height // 2 - roi_size // 2  # Centrar verticalmente
        roi = frame[y:y+roi_size, x:x+roi_size]
        
        if roi.size > 0:
            predicted_letter, confidence = predict_sign(roi)
            return jsonify({
                'letter': predicted_letter,
                'confidence': confidence
            })
    return jsonify({'error': 'No se pudo obtener frame'})

def cleanup_camera():
    """Liberar recursos de cámara al cerrar"""
    global camera
    if camera is not None:
        camera.release()
        camera = None

if __name__ == '__main__':
    import atexit
    atexit.register(cleanup_camera)
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n🔄 Cerrando aplicación...")
        cleanup_camera()