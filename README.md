# 🤟 Sistema de Reconocimiento de Señas ASL en Tiempo Real

Este proyecto implementa un sistema de reconocimiento de señas del lenguaje de señas americano (ASL) en tiempo real usando deep learning y visión por computadora.

## 🚀 Características

- **Modelo CNN entrenado** con el dataset Sign Language MNIST
- **Interfaz web en tiempo real** usando Flask y OpenCV
- **Precisión del 97.43%** en el conjunto de prueba
- **Detección automática** de 25 letras del alfabeto ASL (A-Y)
- **Interfaz intuitiva** con feedback visual de confianza

## 📋 Requisitos

- Python 3.8+
- Cámara web
- Las dependencias listadas en `requirements.txt`

## 🛠️ Instalación

1. Clona el repositorio:
```bash
git clone <tu-repositorio>
cd cnnSign
```

2. Crea un entorno virtual:
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\\Scripts\\activate
```

3. Instala las dependencias:
```bash
pip install -r requirements.txt
```

4. Entrena el modelo (si no está entrenado):
```bash
python train_model.py
```

## 🎯 Uso

1. Ejecuta la aplicación:
```bash
python app.py
```

2. Abre tu navegador web y ve a: `http://localhost:5000`

3. Posiciona tu mano en el cuadro verde que aparece en el video

4. Haz las señas del alfabeto ASL y observa las predicciones en tiempo real

## 📁 Estructura del Proyecto

```
cnnSign/
├── app.py                      # Aplicación Flask principal
├── train_model.py             # Script de entrenamiento del modelo
├── requirements.txt           # Dependencias del proyecto
├── sign_language_model.h5     # Modelo CNN entrenado
├── training_history.png       # Gráficos del entrenamiento
├── templates/
│   └── index.html            # Interfaz web HTML
└── sign_dataset/
    ├── sign_mnist_train.csv  # Dataset de entrenamiento
    └── sign_mnist_test.csv   # Dataset de prueba
```

## 🧠 Arquitectura del Modelo

El modelo CNN utiliza la siguiente arquitectura:
- Capas de convolución con filtros de 32 y 64
- Capas de MaxPooling para reducción dimensional
- Capas de Dropout para prevenir overfitting
- Capa densa final con activación softmax para 25 clases

## 📊 Rendimiento

- **Precisión en entrenamiento**: ~97%
- **Precisión en validación**: ~100%
- **Precisión en prueba**: 97.43%
- **Tiempo de predicción**: ~50ms por frame

## 🔧 Personalización

### Modificar la región de interés (ROI):
En `app.py`, puedes ajustar el tamaño y posición del cuadro de detección:
```python
roi_size = 200  # Tamaño del cuadro
x = width - roi_size - 50  # Posición X
y = 50  # Posición Y
```

### Cambiar la frecuencia de predicción:
En `index.html`, modifica el intervalo de actualización:
```javascript
}, 500); // Actualiza cada 500ms
```

## ⚠️ Limitaciones

- Solo reconoce letras estáticas (A-Y), no incluye Z que requiere movimiento
- Requiere buena iluminación para mejores resultados
- Entrenado específicamente con el dataset Sign Language MNIST
- Puede requerir calibración para diferentes usuarios

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:
1. Fork el repositorio
2. Crea una rama para tu feature
3. Commit tus cambios
4. Push a la rama
5. Abre un Pull Request

## 📝 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

## 🙏 Agradecimientos

- Dataset Sign Language MNIST
- TensorFlow/Keras para el framework de deep learning
- OpenCV para procesamiento de imágenes
- Flask para la aplicación web