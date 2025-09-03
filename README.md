# Reconocimiento de Señas (Voz Visible)

Proyecto de reconocimiento de señas en tiempo real usando MediaPipe (pose + manos), TensorFlow/Keras y OpenCV.

El script `inference.py` abre la webcam, extrae landmarks por frame, normaliza exactamente como en el entrenamiento y muestra en pantalla el top-3 de predicciones del modelo `model.h5` según las etiquetas listadas en `labels.txt`.

## Estructura del repositorio

- `inference.py`: inferencia en tiempo real desde webcam (superpone landmarks y predicciones).
- `model.h5`: modelo Keras entrenado (se espera entrada con secuencias de landmarks).
- `labels.txt`: una etiqueta por línea; el orden define el índice de clase del modelo.
- `notebook_entrenamiento.py`: cuaderno (exportado a .py) con el pipeline de dataset, extracción de landmarks, splits y entrenamiento.
- `requirements.txt`: dependencias de Python.
- `data/`:
  - `train_landmarks.csv`, `val_landmarks.csv`: landmarks procesados por secuencia.
  - `train_manifest.csv`, `val_manifest.csv`: manifiestos de videos para los splits.
  - `video_manifest.csv`: manifiesto completo de videos y metadatos.
  - `video_boundaries.csv`: fronteras de movimiento/recortes usados para limpiar frames.

## Requisitos

- Python 3.10 o 3.12 (probado con CPython 3.10/3.12)

Dependencias (ver `requirements.txt`):

- numpy, pandas, opencv-python, mediapipe, tensorflow, scikit-learn, matplotlib, tqdm

En algunas distribuciones puede requerir librerías del sistema para OpenCV:

- Debian/Ubuntu: `sudo apt-get update && sudo apt-get install -y libgl1 v4l-utils`

## Instalación

1. (Opcional) Crear entorno virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Instalar dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Uso: inferencia en tiempo real

1. Verifica que `model.h5` y `labels.txt` estén en la raíz del repo. El orden en `labels.txt` DEBE coincidir con el orden de clases usado al entrenar.

2. Ejecuta la inferencia:

```bash
python inference.py
```

- Se abrirá una ventana con el video de la cámara.
- Se dibujarán los landmarks de pose y manos.
- Cada ~30 frames se actualizará el top-3 de predicciones (configurable).
- Presiona `ESC` para salir.

### Parámetros clave dentro de `inference.py`

- `MAX_SEQ_LENGTH = 60`: longitud de la secuencia usada como ventana de entrada al modelo.
- `PREDICTION_INTERVAL = 30`: predice cada N frames (reduce carga de CPU si lo aumentas).
- Normalización: `normalize_landmarks()` centra en el punto medio de hombros y escala por la distancia entre hombros. Debe coincidir 1:1 con lo usado en el entrenamiento.
- Orden de landmarks: 33 pose + 21 mano izquierda + 21 mano derecha = 75 puntos (x, y, z) → 225 features por frame.

Si tu modelo fue entrenado con una configuración distinta (p. ej., otra longitud de secuencia, diferente normalización u orden de puntos), ajusta estos valores y la función de preprocesamiento para que coincidan.

## Entrenamiento

El cuaderno `notebook_entrenamiento.py` documenta el pipeline:

- Construcción del manifiesto de videos con metadatos (FPS, frames, signer_id).
- División estratificada train/val con prevención de fuga por `signer_id` (opcional).
- Extracción de landmarks con MediaPipe (pose + manos) y recorte por actividad.
- Procesamiento a CSV y carga en DataFrames.
- Entrenamiento de un modelo Keras y guardado como `model.h5`.

Sugerencias:

- Actualiza/valida que la función de normalización y el orden de landmarks del cuaderno sea exactamente el mismo de `inference.py`.
- Tras reentrenar, copia el nuevo `model.h5` y alinea `labels.txt` con el orden de clases usado.

## Archivos de datos (CSV)

- `video_manifest.csv`: rutas a videos y metadatos (fps, n_frames, duration, signer_id, label).
- `train_manifest.csv`, `val_manifest.csv`: subconjuntos estratificados para entrenamiento y validación.
- `video_boundaries.csv`: fronteras de movimiento detectadas para recortar segmentos útiles.
- `train_landmarks.csv`, `val_landmarks.csv`: secuencias de landmarks ya procesadas (normalizadas/padded según pipeline del cuaderno).

Estos archivos permiten reproducir el entrenamiento sin re-extraer de los videos originales si ya existen.

## Solución de problemas

- "Error: Could not open webcam":
  - Verifica que la cámara esté libre y accesible. Prueba con `cv2.VideoCapture(1)` si tienes varias.
  - En Linux: revisa permisos del dispositivo `/dev/video*` (grupo `video`).
- OpenCV no muestra la ventana:
  - Asegura que ejecutas en un entorno con servidor gráfico (no headless). En remoto, usa X11/Wayland forwarding o evita `imshow`.
- ImportError: `libGL.so.1`:
  - Instala `libgl1` (ver requisitos del sistema arriba).
- MediaPipe errores de inicialización GPU:
  - Exporta `MEDIAPIPE_DISABLE_GPU=1` antes de ejecutar si tienes problemas con drivers.
- "Input shape mismatch" al predecir:
  - Verifica que el modelo espera forma `(1, 60, 225)` si usas la config por defecto. Ajusta `MAX_SEQ_LENGTH` o reentrena/convierte el modelo para que coincida.
  - Confirma que el orden pose→mano izquierda→mano derecha y la normalización son idénticos.
- Predicciones incoherentes:
  - Asegura que `labels.txt` está en el mismo orden que durante el entrenamiento. No lo ordenes alfabéticamente.

## Notas

- El archivo `labels.txt` incluido contiene 30 etiquetas (una por línea). `inference.py` detecta el número automáticamente a partir de ese archivo.
- No se provee licencia explícita; usa y distribuye según corresponda a tu proyecto/dataset.

## Agradecimientos

- MediaPipe (Pose, Hands)
- TensorFlow / Keras
- OpenCV
