# %% [code] {"jupyter":{"outputs_hidden":false}}
# PROYECTO VOZ VISIBLE
#

# %% [markdown] {"id":"overview","jupyter":{"outputs_hidden":false}}
# Este cuaderno guía el pipeline completo para reconocer señas a partir de video:
# - Construcción de manifiesto de videos y metadatos
# - Splits estratificados con prevención de fuga por `signer_id`
# - Extracción de landmarks con MediaPipe (recorte de frames inactivos)
# - Procesamiento, padding y guardado en CSV
# - Carga de datos procesados
# - Modelo CNN+BiLSTM y entrenamiento
# #

# %% [markdown] {"id":"toc","jupyter":{"outputs_hidden":false}}
# ## Índice
# 1. Instalación y setup del dataset
# 1.5 Construcción del manifiesto de videos
# 1.6 División estratificada con prevención de fugas
# 2. Extracción de landmarks
# 2.1 Detección de fronteras de movimiento
# 2.2 Visualización paginada de recortes
# 3. Procesamiento de datos (con manifiestos)
# 4. Carga de datos procesados
# 5. Modelo CNN + BiLSTM
# 6. Entrenamiento y evaluación

# %% [markdown] {"id":"b7MXobSaex7i","jupyter":{"outputs_hidden":false}}
# ## Paso 1. Instalación de librerias y Setup del Dataset

# %% [code] {"execution":{"iopub.status.busy":"2025-09-02T13:31:07.199524Z","iopub.execute_input":"2025-09-02T13:31:07.200047Z","iopub.status.idle":"2025-09-02T13:31:44.231733Z","shell.execute_reply.started":"2025-09-02T13:31:07.200023Z","shell.execute_reply":"2025-09-02T13:31:44.231011Z"},"jupyter":{"outputs_hidden":false}}
# Intentar importar mediapipe; si no está, instalarlo de forma programática
try:
    import mediapipe  # type: ignore
except Exception:
    import sys, subprocess

    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "mediapipe", "--quiet"],
            check=False,
        )
        import mediapipe  # type: ignore
    except Exception:
        print(
            "Aviso: no se pudo instalar 'mediapipe' automáticamente. Asegúrate de tenerlo instalado."
        )

# %% [markdown] {"id":"xVACm5rle3nC","jupyter":{"outputs_hidden":false}}
# Configuramos el entorno (Kaggle/local) y localizamos el dataset
# - Busca la carpeta raíz 'Palabras entrenamiento IA' dentro del input de Kaggle.
# - Si no aparece, recorre el árbol de directorios hasta encontrarla.
# - Como último recurso, usa todo el directorio del dataset.
# - Imprime un resumen del contenido encontrado para verificar.

# %% [code] {"id":"-hleUZK9eTPb","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T13:33:10.395781Z","iopub.execute_input":"2025-09-02T13:33:10.396466Z","iopub.status.idle":"2025-09-02T13:33:12.047999Z","shell.execute_reply.started":"2025-09-02T13:33:10.396432Z","shell.execute_reply":"2025-09-02T13:33:12.047201Z"}}
# Fixed dataset setup for Kaggle - working with folders instead of zip files
import os

# Directorios en Kaggle
KAGGLE_DATASET_DIR = "/kaggle/input/30-palabras"
KAGGLE_WORKING_DIR = "/kaggle/working/"

# Enforce deterministic TensorFlow ops (set before importing TensorFlow)
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
# Disable MediaPipe GPU path (Kaggle/CPU-only fix for calculator init failures)
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")


# NUEVO: Resolver directorio de salida absoluto para todos los archivos generados
def _resolve_output_dir(preferred_path=KAGGLE_WORKING_DIR):
    """
    Devuelve un directorio de salida escribible. Prioriza `/kaggle/working` en Kaggle
    y cae a alternativas si no hay permisos.
    """
    import tempfile

    candidates = [
        preferred_path,
        os.environ.get("OUTPUT_DIR"),
        "/kaggle/working",
        "/kaggle/temp",
        "/output",
        os.path.abspath(os.path.join(os.getcwd(), "output")),
        os.path.expanduser("~/output"),
        os.path.join(tempfile.gettempdir(), "output"),
    ]

    for path in candidates:
        if not path:
            continue
        try:
            os.makedirs(path, exist_ok=True)
            test_file = os.path.join(path, ".write_test")
            with open(test_file, "w") as f:
                f.write("ok")
            os.remove(test_file)
            return path
        except Exception:
            continue
    raise RuntimeError("No se pudo crear un directorio de salida escribible.")


# Definir OUTPUT_DIR temprano para uso posterior
OUTPUT_DIR = _resolve_output_dir(KAGGLE_WORKING_DIR)


# NUEVO: encontrar TODAS las rutas que contengan la carpeta objetivo
def _resolve_all_dataset_paths(base_dirs=None, target_folder_names=None):
    """
    Devuelve una lista de rutas que apuntan a carpetas cuyo basename coincide con
    cualquiera de los nombres en `target_folder_names`.

    Orden de prioridad:
    1) Si DATASET_DIR (single) existe -> [DATASET_DIR]
    2) Si DATASET_DIRS (lista separada por :) existe -> todas las que existan
    3) Buscar recursivamente en cada base de `base_dirs` y devolver todas las
       coincidencias encontradas, en orden de exploración.

    Soporta múltiples nombres de carpeta raíz de dataset, p. ej.:
    - "Palabras entrenamiento IA"
    - "data set 30 palabras"

    Si no encuentra ninguna, devuelve lista vacía.
    """
    import os as _os

    # Normalizar nombres objetivo
    if target_folder_names is None:
        target_folder_names = [
            "Palabras entrenamiento IA",
            "data set 30 palabras",
        ]
    if isinstance(target_folder_names, (str, _os.PathLike)):
        target_folder_names = [str(target_folder_names)]
    name_set = {str(n).strip().lower() for n in target_folder_names if n}

    # 1) Single override
    env_single = _os.environ.get("DATASET_DIR") or _os.environ.get("DATASET_PATH")
    if env_single and _os.path.isdir(env_single):
        return [env_single]

    # 2) Multiple overrides colon-separated
    env_multi = _os.environ.get("DATASET_DIRS") or _os.environ.get(
        "DATASET_SEARCH_DIRS"
    )
    paths = []
    if env_multi:
        for p in env_multi.split(":"):
            p = p.strip()
            if p and _os.path.isdir(p):
                paths.append(p)
        # Si ya tenemos rutas válidas específicas, devolverlas
        if paths:
            return paths

    # 3) Búsqueda en bases conocidas
    if base_dirs is None:
        base_dirs = [
            KAGGLE_DATASET_DIR,
            "/kaggle/input",
            _os.getcwd(),
            _os.path.expanduser("~"),
        ]
    if isinstance(base_dirs, (str, _os.PathLike)):
        base_dirs = [str(base_dirs)]

    found = []
    seen = set()
    for base in base_dirs:
        if not base or not _os.path.isdir(base):
            # Intento de crear base inexistente no tiene sentido; pasar
            continue
        # Intentos directos por cada nombre
        for target_name in name_set:
            direct_candidate = _os.path.join(base, target_name)
            if _os.path.isdir(direct_candidate) and direct_candidate not in seen:
                found.append(direct_candidate)
                seen.add(direct_candidate)
        # Búsqueda recursiva
        try:
            for root, dirs, files in _os.walk(base):
                if _os.path.basename(root).strip().lower() in name_set:
                    if root not in seen:
                        found.append(root)
                        seen.add(root)
        except Exception:
            continue
    return found


# Buscar todas las carpetas "Palabras entrenamiento IA" o "data set 30 palabras" en ubicaciones posibles (anidadas)
def _find_30_palabras_roots(search_roots=None):
    if search_roots is None:
        search_roots = [KAGGLE_DATASET_DIR, "/kaggle/input"]
    results = []
    seen = set()
    for base in search_roots:
        if not base or not os.path.isdir(base):
            continue
        try:
            for root, dirs, files in os.walk(base):
                if os.path.basename(root).strip().lower() == "data set 30 palabras":
                    if root not in seen:
                        results.append(root)
                        seen.add(root)
        except Exception:
            continue
    return results


DATASET_PATHS = _resolve_all_dataset_paths(
    base_dirs=[
        KAGGLE_DATASET_DIR,
        "/kaggle/input",
        os.getcwd(),
        os.path.expanduser("~"),
    ],
    target_folder_names=["Palabras entrenamiento IA", "data set 30 palabras"],
)

CSV_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "landmarks.csv")

# Verificar el/los dataset(s)
if DATASET_PATHS:
    print("Datasets detectados:")
    for i, p in enumerate(DATASET_PATHS[:10], start=1):  # mostrar hasta 10
        try:
            items = os.listdir(p)
            print(
                f"  [{i}] {p} ({len(items)} items): {items[:5]}{'...' if len(items) > 5 else ''}"
            )
        except Exception as e:
            print(f"  [{i}] {p} (error al listar: {e})")
    if len(DATASET_PATHS) > 10:
        print(f"  ... y {len(DATASET_PATHS) - 10} más")
else:
    print(
        "⚠️  No se encontraron carpetas 'Palabras entrenamiento IA' en las ubicaciones buscadas."
    )
    print(
        "Define $DATASET_DIR (una ruta) o $DATASET_DIRS (rutas separadas por :) si es necesario."
    )

# %% [markdown] {"id":"import_external","jupyter":{"outputs_hidden":false}}
# ## Opción: Importar archivos ya generados (desde PC/Kaggle)
# - Puedes subir los CSVs a `\u201cData\u201d -> Add data -> Upload\u201d` o arrastrarlos a `"/kaggle/working/import"`.
# - Alternativamente, define `EXTERNAL_IMPORT_DIR` apuntando a la carpeta donde están los CSVs.
# - Activa `IMPORT_EXTERNAL_FILES = True` (o exporta `IMPORT_EXTERNAL_FILES=1`) para copiar y usar estos archivos,
#   y el pipeline saltará los pasos de generación correspondientes.

# %% [code] {"id":"import_external_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T13:33:23.976587Z","iopub.execute_input":"2025-09-02T13:33:23.977364Z","iopub.status.idle":"2025-09-02T13:33:24.004063Z","shell.execute_reply.started":"2025-09-02T13:33:23.977338Z","shell.execute_reply":"2025-09-02T13:33:24.003286Z"}}
import os
import shutil
import pandas as pd

# Paths esperados en OUTPUT_DIR
VIDEO_MANIFEST_CSV_PATH = os.path.join(OUTPUT_DIR, "video_manifest.csv")
TRAIN_MANIFEST_CSV_PATH = os.path.join(OUTPUT_DIR, "train_manifest.csv")
VAL_MANIFEST_CSV_PATH = os.path.join(OUTPUT_DIR, "val_manifest.csv")
TRAIN_LANDMARKS_CSV_PATH = os.path.join(OUTPUT_DIR, "train_landmarks.csv")
VAL_LANDMARKS_CSV_PATH = os.path.join(OUTPUT_DIR, "val_landmarks.csv")
# BOUNDARIES_CSV_PATH se redefine más adelante también, pero lo preparamos aquí
BOUNDARIES_CSV_PATH = os.path.join(OUTPUT_DIR, "video_boundaries.csv")

# Toggle de usuario: poner True para importar (o setear env IMPORT_EXTERNAL_FILES=1)
IMPORT_EXTERNAL_FILES = os.environ.get("IMPORT_EXTERNAL_FILES", "0") == "1"
# Si True, también evitará ejecutar pasos de generación de esos archivos
SKIP_IF_PREEXISTING_OUTPUTS = True

# Directorios donde buscar archivos subidos/adjuntos
EXTERNAL_IMPORT_DIRS = [
    os.environ.get("EXTERNAL_IMPORT_DIR"),
    os.path.join(OUTPUT_DIR, "import"),
    "/kaggle/working/import",
    "/kaggle/working",
    "/kaggle/input",
]

REQUIRED_IMPORT_FILES = [
    "train_landmarks.csv",
    "train_manifest.csv",
    "val_landmarks.csv",
    "val_manifest.csv",
    "video_boundaries.csv",
    "video_manifest.csv",
]

PRELOADED = {"manifest": False, "splits": False, "boundaries": False, "datasets": False}
_IMPORTED_PATHS = {}


def _find_files_by_name(base_dirs, filenames):
    found = {}
    for base in base_dirs:
        if not base or not os.path.isdir(base):
            continue
        try:
            for root, dirs, files in os.walk(base):
                for name in filenames:
                    if name in files and name not in found:
                        found[name] = os.path.join(root, name)
                if len(found) == len(filenames):
                    break
        except Exception:
            continue
    return found


def _copy_into_output(src_path, filename):
    try:
        dest = os.path.join(OUTPUT_DIR, filename)
        if os.path.abspath(src_path) != os.path.abspath(dest):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(src_path, dest)
        return dest
    except Exception as exc:
        print(f"Error copiando {filename}: {exc}")
        return None


def _mark_preloaded_from_disk():
    # Usa archivos ya presentes en OUTPUT_DIR para pre-cargar y saltar pasos
    if os.path.exists(VIDEO_MANIFEST_CSV_PATH):
        try:
            globals()["manifest_df"] = pd.read_csv(VIDEO_MANIFEST_CSV_PATH)
            PRELOADED["manifest"] = True
        except Exception:
            pass
    if os.path.exists(TRAIN_MANIFEST_CSV_PATH) and os.path.exists(
        VAL_MANIFEST_CSV_PATH
    ):
        try:
            globals()["train_manifest"] = pd.read_csv(TRAIN_MANIFEST_CSV_PATH)
            globals()["val_manifest"] = pd.read_csv(VAL_MANIFEST_CSV_PATH)
            PRELOADED["splits"] = True
        except Exception:
            pass
    if os.path.exists(BOUNDARIES_CSV_PATH):
        try:
            globals()["video_boundaries_df"] = pd.read_csv(BOUNDARIES_CSV_PATH)
            PRELOADED["boundaries"] = True
        except Exception:
            pass
    if os.path.exists(TRAIN_LANDMARKS_CSV_PATH) and os.path.exists(
        VAL_LANDMARKS_CSV_PATH
    ):
        globals()["train_csv_path"] = TRAIN_LANDMARKS_CSV_PATH
        globals()["val_csv_path"] = VAL_LANDMARKS_CSV_PATH
        PRELOADED["datasets"] = True


# Marcar preexistentes si se desea saltar pasos
if SKIP_IF_PREEXISTING_OUTPUTS:
    _mark_preloaded_from_disk()

if IMPORT_EXTERNAL_FILES:
    print("Buscando archivos externos para importar...")
    found = _find_files_by_name(EXTERNAL_IMPORT_DIRS, REQUIRED_IMPORT_FILES)
    if not found:
        print("No se encontraron archivos a importar en los directorios de búsqueda.")
    else:
        for fname, src in found.items():
            dest = _copy_into_output(src, fname)
            if dest:
                _IMPORTED_PATHS[fname] = dest

        # Cargar lo importado en variables globales y marcar flags
        if "video_manifest.csv" in _IMPORTED_PATHS:
            manifest_path = _IMPORTED_PATHS["video_manifest.csv"]
            try:
                globals()["manifest_df"] = pd.read_csv(manifest_path)
                PRELOADED["manifest"] = True
            except Exception as e:
                print(f"No se pudo leer {manifest_path}: {e}")

        if (
            "train_manifest.csv" in _IMPORTED_PATHS
            and "val_manifest.csv" in _IMPORTED_PATHS
        ):
            try:
                globals()["train_manifest"] = pd.read_csv(
                    _IMPORTED_PATHS["train_manifest.csv"]
                )
                globals()["val_manifest"] = pd.read_csv(
                    _IMPORTED_PATHS["val_manifest.csv"]
                )
                PRELOADED["splits"] = True
            except Exception as e:
                print(f"No se pudieron leer splits importados: {e}")

        if "video_boundaries.csv" in _IMPORTED_PATHS:
            try:
                globals()["video_boundaries_df"] = pd.read_csv(
                    _IMPORTED_PATHS["video_boundaries.csv"]
                )
                PRELOADED["boundaries"] = True
            except Exception as e:
                print(f"No se pudo leer boundaries importado: {e}")

        if (
            "train_landmarks.csv" in _IMPORTED_PATHS
            and "val_landmarks.csv" in _IMPORTED_PATHS
        ):
            globals()["train_csv_path"] = _IMPORTED_PATHS["train_landmarks.csv"]
            globals()["val_csv_path"] = _IMPORTED_PATHS["val_landmarks.csv"]
            PRELOADED["datasets"] = True

        print("Importación completada. Flags PRELOADED:", PRELOADED)

# %% [markdown] {"id":"fps_duration_stats","jupyter":{"outputs_hidden":false}}
# ## Paso 1.45. Estadísticas de FPS y duración de videos
# Recorre el dataset detectado y calcula FPS estimado, número de frames y duración por video.
# Guarda un CSV con el detalle y muestra estadísticas agregadas.

# %% [code] {"jupyter":{"outputs_hidden":false}}
import os, glob, cv2, numpy as np, pandas as pd

paths_to_scan = DATASET_PATHS if DATASET_PATHS else [KAGGLE_DATASET_DIR]
rows = []
for DATASET_PATH in paths_to_scan:
    if not os.path.exists(DATASET_PATH):
        print(f"DATASET_PATH not found: {DATASET_PATH}")
        continue

    labels = sorted(
        [
            d
            for d in os.listdir(DATASET_PATH)
            if os.path.isdir(os.path.join(DATASET_PATH, d))
        ]
    )

    for label in labels:
        folder = os.path.join(DATASET_PATH, label)
        video_paths = sorted(
            glob.glob(os.path.join(folder, "*.mp4"))
            + glob.glob(os.path.join(folder, "*.mov"))
            + glob.glob(os.path.join(folder, "*.MOV"))
        )
        for vp in video_paths:
            cap = cv2.VideoCapture(vp)
            if not cap.isOpened():
                rows.append(
                    dict(
                        dataset_root=DATASET_PATH,
                        path=vp,
                        label=label,
                        fps=np.nan,
                        n_frames=np.nan,
                        seconds=np.nan,
                        note="open_failed",
                    )
                )
                continue

            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0

            # Fallback FPS estimate if metadata is missing
            if fps <= 1e-6:
                times = []
                for _ in range(60):
                    ok, _ = cap.read()
                    if not ok:
                        break
                    times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
                if len(times) >= 2:
                    dt = np.diff(times)
                    dt = dt[dt > 0]
                    fps = float(1000.0 / np.median(dt)) if len(dt) > 0 else np.nan
                cap.release()
            else:
                cap.release()

            seconds = (n_frames / fps) if (fps and fps > 0 and n_frames > 0) else np.nan
            rows.append(
                dict(
                    dataset_root=DATASET_PATH,
                    path=vp,
                    label=label,
                    fps=float(fps) if fps else np.nan,
                    n_frames=int(n_frames) if n_frames else np.nan,
                    seconds=float(seconds),
                )
            )

# Agregar a DataFrame y reportes
fps_df = pd.DataFrame(rows)
print(f"Videos scanned: {len(fps_df)}")

print("\nFPS stats (Hz):")
print(fps_df["fps"].describe())

print("\nDuration stats (seconds):")
print(fps_df["seconds"].describe())

print("\nFPS counts (rounded):")
print(fps_df["fps"].round().astype("Int64").value_counts().sort_index())

by_label = fps_df.groupby("label")[["fps", "seconds"]].median().sort_values("seconds")
print("\nPer-label median FPS and seconds (first 10):")
print(by_label.head(10))

# Print concise summary instead of saving CSV
fps_clean = fps_df["fps"].dropna()
nframes_clean = fps_df["n_frames"].dropna()
seconds_clean = fps_df["seconds"].dropna()

print("\n=== RESUMEN FPS (Hz) ===")
if not fps_clean.empty:
    print(
        f"Min: {fps_clean.min():.2f}  Max: {fps_clean.max():.2f}  "
        f"Mean: {fps_clean.mean():.2f}  Median: {fps_clean.median():.2f}  "
        f"Std: {fps_clean.std():.2f}"
    )
else:
    print("Sin datos válidos de FPS.")

print("\n=== RESUMEN N_FRAMES ===")
if not nframes_clean.empty:
    print(
        f"Min: {int(nframes_clean.min())}  Max: {int(nframes_clean.max())}  "
        f"Mean: {nframes_clean.mean():.1f}  Median: {nframes_clean.median():.1f}"
    )
else:
    print("Sin datos válidos de número de frames.")

print("\n=== RESUMEN DURACIÓN (s) ===")
if not seconds_clean.empty:
    print(
        f"Min: {seconds_clean.min():.2f}  Max: {seconds_clean.max():.2f}  "
        f"Mean: {seconds_clean.mean():.2f}  Median: {seconds_clean.median():.2f}"
    )
else:
    print("Sin datos válidos de duración.")

# %% [markdown] {"id":"manifest_section","jupyter":{"outputs_hidden":false}}
# # Paso 1.5. Construcción del Manifiesto y Preprocesamiento

# %% [markdown] {"id":"manifest_description","jupyter":{"outputs_hidden":false}}
# Creamos un manifiesto completo con metadatos de todos los videos
# - Recorre cada etiqueta y lista los .mp4.
# - Extrae `fps`, `n_frames`, duración aproximada y `signer_id` (si es posible, desde el nombre).
# - Devuelve un `DataFrame` con columnas: `video_path`, `label`, `fps`, `n_frames`, `signer_id`, `duration`.
# - Robusto a errores por archivo: registra lo posible y continúa.

# %% [code] {"id":"manifest_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T13:34:16.833874Z","iopub.execute_input":"2025-09-02T13:34:16.834134Z","iopub.status.idle":"2025-09-02T13:34:17.120062Z","shell.execute_reply.started":"2025-09-02T13:34:16.834113Z","shell.execute_reply":"2025-09-02T13:34:17.119454Z"}}
import os
import glob
import cv2
import pandas as pd
from collections import defaultdict
import re


def build_video_manifest(dataset_path):
    """
    Construye un manifiesto de videos con metadatos básicos para todo el dataset.

    Recorre cada carpeta de etiqueta dentro de `dataset_path` y para cada archivo .mp4:
    - Lee FPS y número de frames con OpenCV
    - Calcula duración (frames / fps) cuando sea posible
    - Intenta extraer `signer_id` desde el nombre del archivo con patrones comunes
    - Maneja errores por archivo individual sin detener el proceso

    Args:
        dataset_path (str): Ruta al directorio raíz del dataset (contiene subcarpetas por etiqueta).

    Returns:
        pd.DataFrame: Tabla con columnas:
            - video_path (str)
            - label (str)
            - fps (float)
            - n_frames (int)
            - signer_id (str)
            - duration (float)
    Notas:
        - Si no se puede leer el video, `fps` y `n_frames` se establecen a 0.
        - Si no se puede extraer el signer, se usa "unknown".
    """
    manifest_data = []

    # Obtener todas las carpetas de etiquetas
    labels = [
        d
        for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ]
    labels = sorted(labels)

    for label in labels:
        label_path = os.path.join(dataset_path, label)
        video_files = sorted(
            glob.glob(os.path.join(label_path, "*.mp4"))
            + glob.glob(os.path.join(label_path, "*.mov"))
            + glob.glob(os.path.join(label_path, "*.MOV"))
        )

        for video_path in video_files:
            try:
                # Extraer metadatos del video
                cap = cv2.VideoCapture(video_path)
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.release()
                else:
                    fps, n_frames = 0, 0

                # Intentar extraer signer_id del nombre del archivo
                # Asumiendo formato: signerID_word_timestamp.mp4 o similar
                filename = os.path.basename(video_path)
                signer_id = extract_signer_id(filename)

                manifest_data.append(
                    {
                        "video_path": video_path,
                        "label": label,
                        "fps": fps,
                        "n_frames": n_frames,
                        "signer_id": signer_id,
                        "duration": n_frames / fps if fps > 0 else 0,
                    }
                )

            except Exception as e:
                print(f"Error procesando {video_path}: {e}")
                continue

    # Manejar caso vacío de forma robusta
    if not manifest_data:
        return pd.DataFrame(
            columns=[
                "video_path",
                "label",
                "fps",
                "n_frames",
                "signer_id",
                "duration",
            ]
        )

    manifest_df = pd.DataFrame(manifest_data)
    if "signer_id" in manifest_df.columns:
        manifest_df["signer_id"] = manifest_df["signer_id"].fillna("unknown")
    else:
        manifest_df["signer_id"] = "unknown"

    return manifest_df


def extract_signer_id(filename):
    """
    Extrae el identificador de la persona que firma (signer) a partir del nombre de archivo.

    Se prueban patrones comunes de prefijos separados por `_` o `-`, por ejemplo:
    - signer001_word1.mp4 -> signer001
    - user123-sign-abc.mp4 -> user123
    - abc123_video.mp4 -> abc123

    Args:
        filename (str): Nombre del archivo (no la ruta completa).

    Returns:
        str: El `signer_id` detectado o "unknown" si no se encuentra patrón.
    """
    # Patrones comunes para extraer signer ID
    patterns = [
        r"^([a-zA-Z0-9]+)_",  # signer001_word.mp4
        r"^([a-zA-Z0-9]+)-",  # signer001-word.mp4
        r"([a-zA-Z0-9]{3,})_.*",  # cualquier prefijo de 3+ caracteres
    ]

    for pattern in patterns:
        match = re.match(pattern, filename)
        if match:
            return match.group(1)

    return "unknown"  # default si no se puede extraer


# NUEVO: construir manifiesto combinado desde múltiples raíces (con deduplicación)
def build_combined_manifest(dataset_paths):
    """
    Construye y combina manifiestos de múltiples carpetas raíz, deduplicando
    entradas repetidas por clave simple: label + nombre de archivo.
    """
    frames = []
    for root_path in dataset_paths:
        try:
            df = build_video_manifest(root_path)
            if len(df) == 0:
                continue
            df["__rel_key"] = (
                df["label"].astype(str)
                + "/"
                + df["video_path"].apply(lambda p: os.path.basename(p))
            )
            frames.append(df)
        except Exception as exc:
            print(f"Error construyendo manifiesto para {root_path}: {exc}")
            continue
    if not frames:
        return pd.DataFrame(
            columns=["video_path", "label", "fps", "n_frames", "signer_id", "duration"]
        )  # vacío compatible
    combined = pd.concat(frames, ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates("__rel_key", keep="first").drop(
        columns=["__rel_key"]
    )
    after = len(combined)
    if after < before:
        print(f"Deduplicados {before - after} elementos repetidos entre raíces")
    return combined


# Construir el manifiesto
print("Construyendo manifiesto de videos...")
if PRELOADED.get("manifest", False):
    print("Usando manifiesto preexistente/importado.")
else:
    # Reconfirmar rutas detectadas en runtime para mayor robustez
    _detected_paths = DATASET_PATHS
    if not _detected_paths or len(_detected_paths) == 0:
        try:
            _detected_paths = _find_30_palabras_roots(
                [KAGGLE_DATASET_DIR, "/kaggle/input"]
            )
        except Exception:
            _detected_paths = []

    if _detected_paths and len(_detected_paths) > 0:
        if len(_detected_paths) == 1:
            manifest_df = build_video_manifest(_detected_paths[0])
        else:
            print(
                f"Se detectaron {len(_detected_paths)} raíces. Combinando manifiestos..."
            )
            manifest_df = build_combined_manifest(_detected_paths)
    else:
        print("No se detectaron rutas específicas; usando directorio base por defecto.")
        print(
            "⚠️  Asegúrate de que contenga carpetas de etiquetas con .mp4 directamente dentro."
        )
        manifest_df = build_video_manifest(KAGGLE_DATASET_DIR)

    # Guardar el manifiesto
    manifest_path = os.path.join(OUTPUT_DIR, "video_manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)
    print(f"\n✅ Manifiesto guardado en: {manifest_path}")

print(f"Manifiesto construido: {len(manifest_df)} videos")
print(f"Etiquetas únicas: {manifest_df['label'].nunique()}")
print(f"Signers únicos: {manifest_df['signer_id'].nunique()}")

# Mostrar estadísticas del dataset
print("\n=== ESTADÍSTICAS DEL DATASET ===")
print(manifest_df.groupby("label").size().describe())
print("\n=== TOP 10 ETIQUETAS ===")
print(manifest_df.groupby("label").size().sort_values(ascending=False).head(10))
print("\n=== SIGNERS CON MÁS VIDEOS ===")
print(manifest_df.groupby("signer_id").size().sort_values(ascending=False).head(10))

# %% [markdown] {"id":"split_section","jupyter":{"outputs_hidden":false}}
# # Paso 1.6. División Estratificada con Prevención de Fugas

# %% [markdown] {"id":"split_description","jupyter":{"outputs_hidden":false}}
# División de train/val estratificada con prevención de fugas
# - Si hay múltiples videos por `signer_id`, usa `GroupShuffleSplit` para no mezclar personas entre splits.
# - Si no hay repetidos por `signer_id`, usa `train_test_split` estratificado por `label`.
# - Reporta distribución de clases y posibles solapamientos de `signer_id`.

# %% [code] {"id":"split_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T13:34:29.217626Z","iopub.execute_input":"2025-09-02T13:34:29.218185Z","iopub.status.idle":"2025-09-02T13:34:29.929121Z","shell.execute_reply.started":"2025-09-02T13:34:29.218163Z","shell.execute_reply":"2025-09-02T13:34:29.928531Z"}}
from sklearn.model_selection import train_test_split, GroupShuffleSplit

# Nuevo: flag configurable para agrupar por signer en los splits (por defecto desactivado)
SIGNER_AWARE_SPLIT = os.environ.get("SIGNER_AWARE_SPLIT", "0") == "1"


def create_stratified_splits_with_signer_awareness(
    manifest_df, test_size=0.2, random_state=42, signer_aware=True
):
    """
    Crea splits de entrenamiento/validación. Opcionalmente evita fuga por `signer_id`.

    Si `signer_aware=True` y hay múltiples videos por `signer_id`, usa `GroupShuffleSplit`
    para no mezclar personas entre splits. Si `signer_aware=False`, realiza un
    `train_test_split` estratificado por `label` siempre.

    Args:
        manifest_df (pd.DataFrame): Manifiesto con columnas al menos `label` y `signer_id`.
        test_size (float): Proporción destinada a validación.
        random_state (int): Semilla para reproducibilidad.
        signer_aware (bool): Si True, intenta preservar signers por split.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: DataFrames de train y val, respectivamente.
    """

    if not signer_aware:
        print(
            "Usando train_test_split estratificado por etiquetas (sin awareness de signer)..."
        )
        train_df, val_df = train_test_split(
            manifest_df,
            test_size=test_size,
            random_state=random_state,
            stratify=manifest_df["label"],
        )

        # Verificar distribución de etiquetas
        print("\n=== DISTRIBUCIÓN DE ETIQUETAS ===")
        print("Train:")
        print(train_df["label"].value_counts().describe())
        print("\nValidation:")
        print(val_df["label"].value_counts().describe())

        # Fallback de seguridad
        total_n = len(manifest_df)
        val_n = len(val_df)
        expected = int(round(total_n * test_size))
        if val_n < expected * 0.5 or val_n > expected * 1.5:
            print(
                f"\n⚠️  Tamaño de validación inesperado (val={val_n}, esperado~{expected}). Aplicando fallback estratificado por etiquetas."
            )
            train_df, val_df = train_test_split(
                manifest_df,
                test_size=test_size,
                random_state=random_state,
                stratify=manifest_df["label"],
            )
        return train_df, val_df

    # Preparar grupos por signer. Tratar 'unknown' (o vacío) como grupos únicos por fila,
    # de forma que no se concentren en un único grupo gigante.
    signer_series = manifest_df["signer_id"].astype(str).fillna("unknown")
    unknown_mask = signer_series.str.strip().eq("") | signer_series.str.lower().eq(
        "unknown"
    )
    groups = signer_series.copy()
    # Asignar un id único por fila para los 'unknown' (evita agruparlos todos juntos)
    groups.loc[unknown_mask] = "unknown_" + manifest_df.index[unknown_mask].astype(str)

    # Verificar si hay múltiples videos por signer (excluyendo los 'unknown' ya desagrupados)
    group_counts = groups.value_counts()
    signers_with_multiple_videos = group_counts[group_counts > 1]

    print(
        f"Signers con múltiples videos (excluyendo 'unknown'): {len(signers_with_multiple_videos)}"
    )

    if len(signers_with_multiple_videos) > 0:
        print(
            "Aplicando GroupShuffleSplit para evitar leakage por signer (con 'unknown' desagrupado)..."
        )

        # Usar GroupShuffleSplit para mantener videos del mismo signer juntos
        gss = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )

        # Obtener índices para train/val con grupos ajustados
        train_idx, val_idx = next(gss.split(manifest_df, groups=groups))

        train_df = manifest_df.iloc[train_idx].copy()
        val_df = manifest_df.iloc[val_idx].copy()
    else:
        print("Usando train_test_split estratificado por etiquetas...")

        # Split estratificado por etiquetas (sin considerar signers)
        train_df, val_df = train_test_split(
            manifest_df,
            test_size=test_size,
            random_state=random_state,
            stratify=manifest_df["label"],
        )

    # Verificar distribución de etiquetas
    print("\n=== DISTRIBUCIÓN DE ETIQUETAS ===")
    print("Train:")
    print(train_df["label"].value_counts().describe())
    print("\nValidation:")
    print(val_df["label"].value_counts().describe())

    # Fallback de seguridad: si el tamaño de validación es patológico, forzar estratificado simple
    total_n = len(manifest_df)
    val_n = len(val_df)
    expected = int(round(total_n * test_size))
    if val_n < expected * 0.5 or val_n > expected * 1.5:
        print(
            f"\n⚠️  Tamaño de validación inesperado (val={val_n}, esperado~{expected}). Aplicando fallback estratificado por etiquetas."
        )
        train_df, val_df = train_test_split(
            manifest_df,
            test_size=test_size,
            random_state=random_state,
            stratify=manifest_df["label"],
        )

    # Verificar signers no se solapan (si hay múltiples videos por signer)
    if len(signers_with_multiple_videos) > 0:
        train_signers = {
            s for s in train_df["signer_id"] if str(s).lower() != "unknown"
        }
        val_signers = {s for s in val_df["signer_id"] if str(s).lower() != "unknown"}
        overlap = train_signers & val_signers
        print(f"\nSigners en ambos sets (excluyendo 'unknown'): {len(overlap)}")
        if len(overlap) > 0:
            print(f"⚠️  Signers con videos en ambos sets: {overlap}")

    return train_df, val_df


# Crear los splits (a menos que ya estén importados/preexistentes)
if PRELOADED.get("splits", False):
    print("Usando splits preexistentes/importados.")
else:
    print(
        f"Creando splits con signer_aware={SIGNER_AWARE_SPLIT} (0=solo etiquetas, 1=por signer)"
    )
    train_manifest, val_manifest = create_stratified_splits_with_signer_awareness(
        manifest_df, test_size=0.2, signer_aware=SIGNER_AWARE_SPLIT
    )

    # Guardar los splits
    train_manifest_path = os.path.join(OUTPUT_DIR, "train_manifest.csv")
    val_manifest_path = os.path.join(OUTPUT_DIR, "val_manifest.csv")

    train_manifest.to_csv(train_manifest_path, index=False)
    val_manifest.to_csv(val_manifest_path, index=False)

    print(f"\n✅ Splits guardados:")
    print(f"Train manifest: {train_manifest_path}")
    print(f"Val manifest: {val_manifest_path}")

print(f"\n✅ Splits listos:")
print(f"Train: {len(train_manifest)} videos")
print(f"Validation: {len(val_manifest)} videos")
print(f"Total: {len(train_manifest) + len(val_manifest)} videos")

# %% [markdown] {"id":"4JvA1cPpfEC6","jupyter":{"outputs_hidden":false}}
# #Paso 2. Definimos una función para la extracción de landmarks (coordenadas 3d)

# %% [markdown] {"id":"SL2PDn4lfMBi","jupyter":{"outputs_hidden":false}}
# Extracción de landmarks (MediaPipe Pose + Hands): qué hace y por qué es útil
# #
# Qué son "landmarks":
# - Son puntos anatómicos detectados automáticamente en cada frame del video.
# - Usamos 75 puntos: 33 de pose (cuerpo superior) + 21 de mano izquierda + 21 de mano derecha.
# - Cada punto aporta 3 coordenadas (x, y, z), normalizadas a la imagen: 75 × 3 = 225 valores por frame.
# #
# Qué hace el código de la celda siguiente:
# 1) Lee el video frame a frame y lo convierte a RGB (lo que espera MediaPipe).
# 2) Ejecuta dos detectores en cada frame:
#    - Pose (33 puntos).
#    - Manos con handedness: identifica qué mano es izquierda y cuál derecha para colocarlas en el orden correcto.
# 3) Si algún conjunto no se detecta en un frame (por ejemplo, una mano fuera de cuadro), rellena esos 21×3 valores con ceros para mantener dimensión fija.
# 4) Aplica una normalización geométrica:
#    - Centra todas las coordenadas en el punto medio entre los hombros (pose 11 y 12).
#    - Escala por la distancia entre hombros para reducir diferencias de tamaño/distancia a cámara.
# 5) Aplana las 75×3 coordenadas en un vector de 225 y acumula uno por cada frame, produciendo una matriz (num_frames, 225).
# #
# Por qué esto ayuda al modelo:
# - Reduce drásticamente la dimensionalidad frente a los píxeles de la imagen y se concentra en el movimiento relevante.
# - Aporta invariancia a traslación y escala (gracias a la normalización por hombros), haciendo más comparable a distintas personas y cámaras.
# - Proporciona información 3D aproximada (profundidad z) que puede mejorar la discriminación de señas.
# #
# Modos de extracción:
# - Completa: `extract_landmarks_from_video` procesa todos los frames del video.
# - Recortada: `extract_landmarks_from_video_active` primero recorta a la parte "activa" (con movimiento) para acelerar y reducir ruido.
# #
# Salida:
# - Por video, devuelve un `np.ndarray` de forma (num_frames, 225).
# #

# %% [code] {"id":"6ZJIq_hId9wE","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T13:34:42.886109Z","iopub.execute_input":"2025-09-02T13:34:42.886724Z","iopub.status.idle":"2025-09-02T13:34:59.388255Z","shell.execute_reply.started":"2025-09-02T13:34:42.886697Z","shell.execute_reply":"2025-09-02T13:34:59.387654Z"}}
import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
# Use only Pose + Hands (75 points = 33 pose + 21 left + 21 right)
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands


def normalize_landmarks(keypoints):
    """
    Normalize landmarks by:
    - Centering on the midpoint of Mediapipe pose shoulders (landmarks 11: left, 12: right)
    - Scaling by the shoulder distance (L2 norm between landmarks 11 and 12)

    This normalization improves robustness against translation and scale differences
    across videos by anchoring coordinates relative to the torso.

    Args:
        keypoints (list[list[float]] | np.ndarray): List/array of [x, y, z] points
            of shape (N, 3). Works for 75 (pose+hands) or larger (e.g., 543) if face is included.

    Returns:
        np.ndarray: Flattened 1D array (N*3,) with centered and scale-normalized landmarks.
    """
    arr = np.asarray(keypoints, dtype=np.float32).reshape(-1, 3)

    # Ensure pose shoulder indices exist (11 and 12 are within the first 33 pose points)
    if arr.shape[0] <= 12:
        return arr.flatten()

    left_shoulder = arr[11]
    right_shoulder = arr[12]

    midpoint = (left_shoulder + right_shoulder) / 2.0
    arr_centered = arr - midpoint

    shoulder_dist = float(np.linalg.norm(left_shoulder - right_shoulder))
    if shoulder_dist > 1e-6:
        arr_centered = arr_centered / shoulder_dist

    return arr_centered.flatten()


def extract_landmarks_from_video(video_path):
    """
    Extrae secuencias de landmarks 3D usando SOLAMENTE Pose (33) y Manos (21+21) => 75 puntos.

    - Pose: 33 puntos
    - Mano izquierda: 21 puntos
    - Mano derecha: 21 puntos

    Si un conjunto no se detecta en un frame, se rellena con ceros para mantener la dimensión fija.

    Args:
        video_path (str): Ruta al archivo de video (.mp4).

    Returns:
        np.ndarray: Array de forma (num_frames, 75*3) con las coordenadas [x, y, z] aplanadas.
    """
    cap = cv2.VideoCapture(video_path)
    sequence = []

    with (
        mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose,
        mp_hands.Hands(
            max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as hands,
    ):
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            pose_results = pose.process(image)
            hands_results = hands.process(image)

            keypoints = []
            # Pose (33)
            if pose_results.pose_landmarks:
                keypoints.extend(
                    [[lm.x, lm.y, lm.z] for lm in pose_results.pose_landmarks.landmark]
                )
            else:
                keypoints.extend([[0, 0, 0]] * 33)

            # Hands (Left 21, Right 21) - use handedness to map properly
            left_hand = None
            right_hand = None
            if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
                for hand_lm, hand_handedness in zip(
                    hands_results.multi_hand_landmarks, hands_results.multi_handedness
                ):
                    label = hand_handedness.classification[0].label.lower()
                    coords = [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark]
                    if label == "left":
                        left_hand = coords
                    elif label == "right":
                        right_hand = coords

            if left_hand is not None:
                keypoints.extend(left_hand)
            else:
                keypoints.extend([[0, 0, 0]] * 21)

            if right_hand is not None:
                keypoints.extend(right_hand)
            else:
                keypoints.extend([[0, 0, 0]] * 21)

            sequence.append(normalize_landmarks(keypoints))

    cap.release()
    return np.array(sequence)


# Versión con recorte de frames estáticos
def find_sign_boundaries(video_path, movement_threshold=0.008, edge_buffer=2):
    """
    Estima el segmento activo de seña dentro del video usando diferencia inter-frame.

    Calcula diferencias promedio entre frames consecutivos en escala [0-255] y detecta
    el primer y último índice que superan un umbral de movimiento. Añade un `edge_buffer`
    para incluir contexto adicional en los bordes.

    Args:
        video_path (str): Ruta al video.
        movement_threshold (float): Umbral relativo (0-1) aplicado sobre 255.
        edge_buffer (int): Frames adicionales a incluir en cada extremo.

    Returns:
        tuple[int, int]: Índices (start_frame, end_frame) del segmento activo.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0

    ret, prev_frame = cap.read()
    if not ret:
        cap.release()
        return 0, 0

    diffs = []

    # Intento de ruta acelerada por GPU (OpenCV CUDA)
    use_cuda = False
    try:
        # Si OpenCV está compilado con CUDA y hay dispositivo disponible
        use_cuda = hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        use_cuda = False

    if use_cuda:
        try:
            prev_gpu = cv2.cuda_GpuMat()
            prev_gpu.upload(prev_frame)
            prev_gray_gpu = cv2.cuda.cvtColor(prev_gpu, cv2.COLOR_BGR2GRAY)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_gpu = cv2.cuda_GpuMat()
                frame_gpu.upload(frame)
                gray_gpu = cv2.cuda.cvtColor(frame_gpu, cv2.COLOR_BGR2GRAY)
                diff_gpu = cv2.cuda.absdiff(prev_gray_gpu, gray_gpu)

                # Descargar para calcular media (alternativa: cv2.mean tras download)
                diff_cpu = diff_gpu.download()
                diffs.append(float(diff_cpu.mean()))

                prev_gray_gpu = gray_gpu
        except Exception:
            # Fallback a CPU si algo falla en la ruta CUDA
            cap.release()
            cap = cv2.VideoCapture(video_path)
            ret, prev_frame = cap.read()
            if not ret:
                cap.release()
                return 0, 0
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(prev_gray, gray)
                diffs.append(diff.mean())
                prev_gray = gray
    else:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(prev_gray, gray)
            diffs.append(diff.mean())
            prev_gray = gray

    cap.release()

    if not diffs:
        return 0, 0

    # Escala el umbral (diff.mean() ~ 0-255)
    threshold_value = movement_threshold * 255.0
    above = [i for i, v in enumerate(diffs) if v > threshold_value]

    if not above:
        # Si no hay movimiento significativo, usar todo el video
        return 0, len(diffs)

    start = max(0, above[0] - edge_buffer)
    end = min(len(diffs), above[-1] + edge_buffer)
    return start, end


def extract_landmarks_from_video_active(video_path, movement_threshold=0.008):
    """
    Extrae landmarks únicamente del segmento activo de la seña usando SOLO Pose+Manos (75 pts).

    Primero detecta el rango [inicio, fin] de actividad con `find_sign_boundaries`. Luego,
    aplica Pose y Hands para obtener landmarks por frame dentro de ese rango.

    Args:
        video_path (str): Ruta al archivo de video (.mp4).
        movement_threshold (float): Umbral relativo para la detección de actividad.

    Returns:
        np.ndarray: Secuencia (frames_activos, 75*3) con landmarks aplanados.
    """
    start_frame, end_frame = find_sign_boundaries(
        video_path, movement_threshold=movement_threshold
    )
    if end_frame < start_frame:
        start_frame, end_frame = 0, 0

    cap = cv2.VideoCapture(video_path)
    sequence = []

    with (
        mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose,
        mp_hands.Hands(
            max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as hands,
    ):
        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if idx < start_frame:
                idx += 1
                continue
            if idx > end_frame:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            pose_results = pose.process(image)
            hands_results = hands.process(image)

            keypoints = []
            # Pose (33)
            if pose_results.pose_landmarks:
                keypoints.extend(
                    [[lm.x, lm.y, lm.z] for lm in pose_results.pose_landmarks.landmark]
                )
            else:
                keypoints.extend([[0, 0, 0]] * 33)

            # Hands (Left 21, Right 21)
            left_hand = None
            right_hand = None
            if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
                for hand_lm, hand_handedness in zip(
                    hands_results.multi_hand_landmarks, hands_results.multi_handedness
                ):
                    label = hand_handedness.classification[0].label.lower()
                    coords = [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark]
                    if label == "left":
                        left_hand = coords
                    elif label == "right":
                        right_hand = coords

            if left_hand is not None:
                keypoints.extend(left_hand)
            else:
                keypoints.extend([[0, 0, 0]] * 21)

            if right_hand is not None:
                keypoints.extend(right_hand)
            else:
                keypoints.extend([[0, 0, 0]] * 21)

            sequence.append(normalize_landmarks(keypoints))
            idx += 1

    cap.release()
    return np.array(sequence)


def extract_landmarks_from_video_range(video_path, start_frame, end_frame):
    """
    Extrae landmarks de un rango [start_frame, end_frame] usando SOLO Pose+Manos (75 pts),
    sin ejecutar el detector de movimiento. Mantiene el mismo formato de salida.
    """
    if end_frame < start_frame:
        return np.zeros((0, 75 * 3), dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    sequence = []

    with (
        mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose,
        mp_hands.Hands(
            max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as hands,
    ):
        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if idx < start_frame:
                idx += 1
                continue
            if idx > end_frame:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            pose_results = pose.process(image)
            hands_results = hands.process(image)

            keypoints = []
            # Pose (33)
            if pose_results.pose_landmarks:
                keypoints.extend(
                    [[lm.x, lm.y, lm.z] for lm in pose_results.pose_landmarks.landmark]
                )
            else:
                keypoints.extend([[0, 0, 0]] * 33)

            # Hands (Left 21, Right 21)
            left_hand = None
            right_hand = None
            if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
                for hand_lm, hand_handedness in zip(
                    hands_results.multi_hand_landmarks, hands_results.multi_handedness
                ):
                    label = hand_handedness.classification[0].label.lower()
                    coords = [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark]
                    if label == "left":
                        left_hand = coords
                    elif label == "right":
                        right_hand = coords

            if left_hand is not None:
                keypoints.extend(left_hand)
            else:
                keypoints.extend([[0, 0, 0]] * 21)

            if right_hand is not None:
                keypoints.extend(right_hand)
            else:
                keypoints.extend([[0, 0, 0]] * 21)

            sequence.append(normalize_landmarks(keypoints))
            idx += 1

    cap.release()
    return np.array(sequence)


# %% [markdown] {"id":"boundaries_section","jupyter":{"outputs_hidden":false}}
# # Paso 2.1. Detección de Fronteras de Movimiento (separado del convertidor)
# #
# Objetivo
# - Identificar automáticamente el tramo del video donde realmente ocurre la seña (segmento "activo").
# #
# Qué hace el código de la celda siguiente:
# 1) Calcula la diferencia promedio entre frames consecutivos en escala de grises.
# 2) Encuentra el primer y último índice donde esa diferencia supera un umbral (`movement_threshold`).
# 3) Añade un pequeño margen (`edge_buffer`) para no cortar justo en el borde del gesto.
# 4) Repite el proceso para todos los videos del manifiesto y guarda los resultados en `video_boundaries.csv`.
#    - Si el archivo ya existe, se reutiliza para evitar recomputar.
# 5) Incluye una ruta acelerada por GPU (OpenCV CUDA) cuando está disponible, y un fallback CPU si no lo está.
# #
# Por qué esto ayuda:
# - Acelera la extracción de landmarks al omitir partes estáticas del video.
# - Reduce ruido (frames sin gesto) y mejora la calidad de los datos para el modelo.
# - Hace el pipeline más reproducible (los límites se guardan en CSV) y fácil de inspeccionar.
# #
# Consejos:
# - Si recorta demasiado o muy poco, ajuste `movement_threshold`. Valores más altos son más estrictos.
# - Revise visualizaciones antes de entrenar para confirmar que los límites tienen sentido.

# %% [code] {"id":"boundaries_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T13:35:12.369706Z","iopub.execute_input":"2025-09-02T13:35:12.370501Z","iopub.status.idle":"2025-09-02T13:35:12.545066Z","shell.execute_reply.started":"2025-09-02T13:35:12.370477Z","shell.execute_reply":"2025-09-02T13:35:12.544440Z"}}
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import cv2
from tqdm.auto import tqdm as tqdm_progress

BOUNDARIES_CSV_PATH = os.path.join(OUTPUT_DIR, "video_boundaries.csv")


def detect_boundaries_for_manifest(manifest_df, movement_threshold=0.008):
    """
    Recorre el manifiesto y detecta [start_frame, end_frame] por video.
    Guarda los resultados en `video_boundaries.csv` en el working dir.
    """
    if os.path.exists(BOUNDARIES_CSV_PATH):
        print(f"Usando límites preexistentes: {BOUNDARIES_CSV_PATH}")
        return pd.read_csv(BOUNDARIES_CSV_PATH)

    # Prefiltrar a rutas existentes en disco
    _exists_mask = manifest_df["video_path"].apply(lambda p: os.path.exists(p))
    missing = int((~_exists_mask).sum())
    if missing > 0:
        print(
            f"⚠️ {missing} rutas no existen en disco; se omiten en la detección de fronteras."
        )
    df_in = manifest_df[_exists_mask].reset_index(drop=True)
    if len(df_in) == 0:
        print(
            "⚠️ No hay videos válidos para detectar fronteras. Revise las rutas del dataset."
        )
        return pd.DataFrame(
            columns=["video_path", "label", "signer_id", "start_frame", "end_frame"]
        )

    records = []
    print(f"Detectando fronteras de movimiento para {len(df_in)} videos...")
    for _, row in tqdm_progress(df_in.iterrows(), total=len(df_in)):
        vp = row["video_path"]
        try:
            s, e = find_sign_boundaries(vp, movement_threshold=movement_threshold)
        except Exception as exc:
            print(f"Error detectando límites en {vp}: {exc}")
            s, e = 0, 0
        records.append(
            {
                "video_path": vp,
                "label": row["label"],
                "signer_id": row.get("signer_id", "unknown")
                if isinstance(row, dict)
                else row["signer_id"],
                "start_frame": int(s),
                "end_frame": int(e),
            }
        )
    df = pd.DataFrame.from_records(records)
    df.to_csv(BOUNDARIES_CSV_PATH, index=False)
    print(f"✅ Fronteras guardadas en: {BOUNDARIES_CSV_PATH}")
    return df


def preview_boundaries(df, n=5):
    """Muestra una vista previa de algunos límites detectados."""
    print(df.head(n))


def visualize_boundaries_for_video(video_path, start_frame, end_frame, max_markers=60):
    """
    Visualiza una línea de tiempo marcando frames a mantener (verde) y a cortar (rojo).
    No extrae landmarks, sólo muestra los límites precomputados.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"No se puede abrir {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    if total_frames == 0:
        print("Total de frames desconocido; no se visualiza timeline")
        return

    indices = np.linspace(
        0, total_frames - 1, min(max_markers, total_frames), dtype=int
    )
    status = [
        "MANTENER" if (i >= start_frame and i <= end_frame) else "ELIMINAR"
        for i in indices
    ]
    colors = ["green" if s == "MANTENER" else "red" for s in status]
    times = [i / fps for i in indices]

    plt.figure(figsize=(12, 2))
    plt.bar(times, [1] * len(times), color=colors, width=max(times) / len(times))
    plt.axvline(start_frame / fps, color="blue", linestyle="--", linewidth=2)
    plt.axvline(end_frame / fps, color="blue", linestyle="--", linewidth=2)
    plt.title(f"Timeline: {os.path.basename(video_path)}")
    plt.yticks([])
    plt.xlabel("Tiempo (s)")
    plt.tight_layout()
    plt.show()


def visualize_frames_keep_remove(
    video_path,
    start_frame,
    end_frame,
    max_frames=30,
    frames_per_row=10,
    frame_width=160,
    frame_height=120,
):
    """
    Muestra una grilla de frames reales del video con bordes ROJOS para frames
    a eliminar y VERDES para frames a mantener.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"No se puede abrir {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    if total_frames == 0:
        print("Total de frames desconocido; no se visualiza grilla de frames")
        cap.release()
        return

    indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames), dtype=int)
    rows = int(np.ceil(len(indices) / frames_per_row))

    fig, axes = plt.subplots(
        rows, frames_per_row, figsize=(frames_per_row * 2.2, rows * 2.0)
    )
    if rows == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    # Inicializar ejes como ocultos por defecto
    for ax in axes:
        ax.axis("off")

    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue

        frame_resized = cv2.resize(frame, (frame_width, frame_height))
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        keep = idx >= start_frame and idx <= end_frame
        border_color = "green" if keep else "red"
        face_color = "honeydew" if keep else "mistyrose"

        axes[i].imshow(rgb)
        emoji = "🟢" if keep else "🔴"
        axes[i].set_title(
            f"{emoji} F{idx} ({idx / fps:.1f}s)", color=border_color, fontsize=8
        )
        axes[i].set_facecolor(face_color)
        for spine in axes[i].spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.5)
        axes[i].axis("off")

    plt.suptitle(
        f"Frames: {os.path.basename(video_path)}\nRojo = Eliminar | Verde = Mantener",
        fontsize=12,
    )
    plt.tight_layout()
    plt.show()
    cap.release()


def visualize_cut_preview_for_n(df, n=5, max_frames=24):
    """
    Muestra timeline y grilla de frames para los primeros n videos del DataFrame de límites.
    """
    sample = df.head(n)
    for _, r in sample.iterrows():
        vp = r["video_path"]
        s = int(r["start_frame"])
        e = int(r["end_frame"])
        visualize_boundaries_for_video(vp, s, e)
        visualize_frames_keep_remove(vp, s, e, max_frames=max_frames, frames_per_row=8)


# Ejecutar detección de fronteras una sola vez (puede reusarse en siguientes runs)
print("\n=== DETECCIÓN DE FRONTERAS DE MOVIMIENTO ===")
if PRELOADED.get("boundaries", False):
    print("Usando boundaries preexistentes/importados.")
else:
    video_boundaries_df = detect_boundaries_for_manifest(
        manifest_df, movement_threshold=0.008
    )
preview_boundaries(video_boundaries_df)

# %% [code] {"execution":{"iopub.status.busy":"2025-08-26T17:13:16.887159Z","iopub.execute_input":"2025-08-26T17:13:16.887917Z","iopub.status.idle":"2025-08-26T17:13:58.144680Z","shell.execute_reply.started":"2025-08-26T17:13:16.887891Z","shell.execute_reply":"2025-08-26T17:13:58.143844Z"},"jupyter":{"outputs_hidden":false}}
# Ejemplos de visualización (desactivados por defecto para ejecución como script)
# First 5 videos
# show_first_n(video_boundaries_df, n=5, max_frames_per_video=24)

# Next 5 (page 1 = videos 6-10)
# show_page(video_boundaries_df, page_index=1, page_size=5, max_frames_per_video=24)

# Or explicitly with timeline toggle
# visualize_cut_preview_page(video_boundaries_df, page=0, page_size=5, show_timeline=True)

# %% [markdown] {"id":"viz_section","jupyter":{"outputs_hidden":false}}
# # Paso 2.2. Visualización Paginada de Recortes
# #
# Objetivo
# - Ver, de forma rápida, qué frames se conservarían y cuáles se eliminarían según los límites detectados.
# #
# Qué hace el código de la celda siguiente:
# - `visualize_boundaries_for_video`: dibuja una "línea de tiempo" donde el tramo activo aparece entre dos líneas azules; barra verde = mantener, roja = eliminar.
# - `visualize_frames_keep_remove`: muestra una cuadrícula de frames reales coloreada (verde = mantener, rojo = eliminar) para inspección cualitativa.
# - `visualize_cut_preview_page` / `show_first_n` / `show_page`: facilitan navegar por el dataset en "páginas" para revisar varios videos sin saturar la memoria.
# #
# Por qué esto ayuda:
# - Permite auditoría visual antes de procesar o entrenar, para detectar errores de recorte.
# - Ayuda a ajustar `movement_threshold` y `edge_buffer` con evidencia visual.
# #
# Uso:
# - Ejecute estas funciones después de haber generado `video_boundaries_df`.
# - Empiece con `show_first_n(video_boundaries_df, n=5)` y, si todo luce bien, continúe con el resto del pipeline.

# %% [code] {"id":"viz_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T13:35:19.036019Z","iopub.execute_input":"2025-09-02T13:35:19.036311Z","iopub.status.idle":"2025-09-02T13:35:19.043481Z","shell.execute_reply.started":"2025-09-02T13:35:19.036291Z","shell.execute_reply":"2025-09-02T13:35:19.042894Z"}}
import math


def visualize_cut_preview_page(
    df,
    page=0,
    page_size=5,
    max_frames_per_video=24,
    show_timeline=True,
    frames_per_row=8,
):
    """
    Visualiza una página de `page_size` videos (timeline + grilla de frames rojo/verde).

    Args:
        df: DataFrame con columnas video_path, start_frame, end_frame
        page: Índice de página (0=primeros, 1=siguientes, ...)
        page_size: Cuántos videos por página
        max_frames_per_video: Máximo de frames a mostrar por video en la grilla
        show_timeline: Si muestra la timeline además de la grilla
        frames_per_row: Cuántos frames por fila en la grilla
    """
    if df is None or len(df) == 0:
        print(
            "No hay datos de fronteras para visualizar. Ejecuta la detección primero."
        )
        return

    total = len(df)
    total_pages = math.ceil(total / page_size)
    start = page * page_size
    end = min(total, start + page_size)

    if start >= total:
        print(
            f"Página fuera de rango. total={total}, page={page}, page_size={page_size}"
        )
        return

    print(
        f"Mostrando videos {start+1}-{end} de {total} (página {page+1}/{total_pages})"
    )

    subset = df.iloc[start:end]
    for _, r in subset.iterrows():
        vp = r["video_path"]
        s = int(r["start_frame"])
        e = int(r["end_frame"])
        if show_timeline:
            visualize_boundaries_for_video(vp, s, e)
        visualize_frames_keep_remove(
            vp, s, e, max_frames=max_frames_per_video, frames_per_row=frames_per_row
        )


def show_first_n(df, n=5, max_frames_per_video=24):
    visualize_cut_preview_page(
        df, page=0, page_size=n, max_frames_per_video=max_frames_per_video
    )


def show_page(df, page_index, page_size=5, max_frames_per_video=24):
    visualize_cut_preview_page(
        df,
        page=page_index,
        page_size=page_size,
        max_frames_per_video=max_frames_per_video,
    )


# %% [code] {"jupyter":{"outputs_hidden":false}}


# %% [markdown] {"id":"data_processing","jupyter":{"outputs_hidden":false}}
# # Paso 3. Procesamiento de Datos usando Manifiestos

# %% [code] {"id":"data_processing_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T13:35:21.984078Z","iopub.execute_input":"2025-09-02T13:35:21.984352Z","iopub.status.idle":"2025-09-02T14:37:37.520104Z","shell.execute_reply.started":"2025-09-02T13:35:21.984334Z","shell.execute_reply":"2025-09-02T14:37:37.519433Z"}}
import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tqdm import tqdm

# Aceleración/Paralelización
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as _mp
import tensorflow as tf
import hashlib
import shutil
from datetime import datetime

# Flags de control (se pueden configurar via variables de entorno en Kaggle)
DISABLE_MULTIPROCESS = os.environ.get("DISABLE_MULTIPROCESS", "0") == "1"
DEBUG_VERBOSE = os.environ.get("DEBUG_VERBOSE", "0") == "1"

MAX_SEQ_LENGTH = 60


def _process_single_video_for_pool(args):
    """
    Helper para procesamiento en paralelo. Crea su propio contexto de MediaPipe
    dentro del proceso hijo y devuelve (seq, label_idx) o None en caso de error.
    """
    video_path, label_idx, movement_threshold = args
    try:
        seq = extract_landmarks_from_video_active(
            video_path, movement_threshold=movement_threshold
        )
        if seq is not None and len(seq) > 0:
            return (seq, label_idx)
        else:
            if os.environ.get("DEBUG_VERBOSE", "0") == "1":
                try:
                    import sys

                    print(
                        f"[worker] Secuencia vacía para: {video_path}", file=sys.stderr
                    )
                except Exception:
                    pass
            return None
    except Exception as exc:
        if os.environ.get("DEBUG_VERBOSE", "0") == "1":
            try:
                import traceback, sys

                print(f"[worker] Error procesando {video_path}: {exc}", file=sys.stderr)
                traceback.print_exc()
            except Exception:
                pass
        return None


def process_videos_from_manifest_parallel(
    manifest_df, label2idx, movement_threshold=0.008, max_workers=None
):
    """
    Procesa videos usando múltiples procesos en paralelo.

    Args:
        manifest_df: DataFrame del manifiesto con videos a procesar
        label2idx: Diccionario de mapeo label -> índice
        movement_threshold: Umbral para el recorte de silencios
        max_workers: Número de procesos (por defecto, cores-1)

    Returns:
        tuple: (X, y) - secuencias y etiquetas
    """
    # Filtrar a rutas existentes antes de procesar
    exists_mask = manifest_df["video_path"].apply(lambda p: os.path.exists(p))
    missing = int((~exists_mask).sum())
    if missing > 0:
        print(
            f"⚠️ {missing} videos con ruta inexistente serán omitidos (procesamiento paralelo)."
        )
    manifest_df = manifest_df[exists_mask].reset_index(drop=True)
    if len(manifest_df) == 0:
        print(
            "⚠️ 0 videos con rutas válidas. Configure DATASET_DIR/DATASET_DIRS para apuntar al dataset."
        )
        return [], []

    # Fallback a modo secuencial si se solicita o si max_workers==1
    if DISABLE_MULTIPROCESS or (max_workers == 1):
        print("Ejecutando en modo SECUENCIAL (DISABLE_MULTIPROCESS=1)")
        return process_videos_from_manifest_sequential(
            manifest_df, label2idx, movement_threshold=movement_threshold
        )

    if max_workers is None:
        cpu_count = os.cpu_count() or 2
        max_workers = max(1, cpu_count - 1)

    X, y = [], []

    args_list = [
        (row["video_path"], label2idx[row["label"]], movement_threshold)
        for _, row in manifest_df.iterrows()
    ]

    futures = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for args in args_list:
            futures.append(executor.submit(_process_single_video_for_pool, args))

        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                result = future.result()
            except Exception as exc:
                if DEBUG_VERBOSE:
                    print(f"Hilo de proceso falló: {exc}")
                continue
            if result is not None:
                seq, label_idx = result
                X.append(seq)
                y.append(label_idx)

    if len(X) == 0:
        print(
            "⚠️ No se procesó ningún video. Si estás en Kaggle, intenta exportar DISABLE_MULTIPROCESS=1 para usar modo secuencial."
        )
    else:
        print(
            f"✅ {len(X)} videos procesados exitosamente (paralelo, workers={max_workers})"
        )
    return X, y


def process_videos_from_manifest_sequential(
    manifest_df, label2idx, movement_threshold=0.008
):
    """
    Procesa videos de forma secuencial (útil en Kaggle cuando multiproceso presenta problemas).
    """
    # Filtrar rutas existentes
    exists_mask = manifest_df["video_path"].apply(lambda p: os.path.exists(p))
    missing = int((~exists_mask).sum())
    if missing > 0:
        print(
            f"⚠️ {missing} videos con ruta inexistente serán omitidos (procesamiento secuencial)."
        )
    manifest_df = manifest_df[exists_mask].reset_index(drop=True)
    if len(manifest_df) == 0:
        return [], []

    X, y = [], []
    for _, row in tqdm(manifest_df.iterrows(), total=len(manifest_df)):
        vp = row["video_path"]
        try:
            seq = extract_landmarks_from_video_active(
                vp, movement_threshold=movement_threshold
            )
            if seq is not None and len(seq) > 0:
                X.append(seq)
                y.append(label2idx[row["label"]])
            else:
                if DEBUG_VERBOSE:
                    print(f"Secuencia vacía tras extracción: {vp}")
        except Exception as exc:
            print(f"Error procesando {vp}: {exc}")
            continue
    print(f"✅ {len(X)} videos procesados exitosamente (secuencial)")
    return X, y


def pad_sequences_tf_gpu(
    sequences, maxlen, padding="post", truncating="post", dtype="float32"
):
    """
    Padding usando TensorFlow (puede aprovechar GPU si está disponible).
    Devuelve un np.ndarray para mantener compatibilidad con el resto del pipeline.
    """
    if len(sequences) == 0:
        return np.zeros((0, maxlen, 225), dtype=dtype)

    feature_dim = sequences[0].shape[1]

    if truncating == "post":
        truncated = [seq[:maxlen] for seq in sequences]
    else:
        truncated = [seq[-maxlen:] for seq in sequences]

    ragged = tf.ragged.constant(truncated, ragged_rank=1)
    padded = ragged.to_tensor(shape=[len(truncated), maxlen, feature_dim])
    return padded.numpy().astype(dtype)


def _extract_and_save_single_video(args):
    """
    Extrae landmarks para un video y los guarda como .npy. Devuelve un registro dict.
    """
    (
        video_path,
        label,
        signer_id,
        movement_threshold,
        base_dir,
        start_frame,
        end_frame,
    ) = args
    try:
        if start_frame is not None and end_frame is not None:
            seq = extract_landmarks_from_video_range(video_path, start_frame, end_frame)
        else:
            seq = extract_landmarks_from_video_active(
                video_path, movement_threshold=movement_threshold
            )
        if len(seq) == 0:
            return None
        # Nombre estable usando hash de la ruta del video
        vid_hash = hashlib.md5(video_path.encode("utf-8")).hexdigest()[:12]
        out_name = f"{vid_hash}.npy"
        out_path = os.path.join(base_dir, out_name)
        np.save(out_path, seq)
        return {
            "video_path": video_path,
            "label": label,
            "signer_id": signer_id,
            "seq_len": int(seq.shape[0]),
            "n_features": int(seq.shape[1]),
            "npy_path": out_path,
            "start_frame": int(start_frame) if start_frame is not None else None,
            "end_frame": int(end_frame) if end_frame is not None else None,
        }
    except Exception as e:
        print(f"Error en extracción cache {video_path}: {e}")
        return None


def build_or_load_base_cache(manifest_df, movement_threshold=0.008):
    """
    Construye (si no existe) o carga un cache base de secuencias extraídas.

    - Guarda cada secuencia como .npy en `landmark_cache/`
    - Crea `base_landmarks.csv` con mapeo: video_path, label, signer_id, seq_len, n_features, npy_path
    """
    base_dir = os.path.join(OUTPUT_DIR, "landmark_cache")
    base_csv_path = os.path.join(OUTPUT_DIR, "base_landmarks.csv")

    os.makedirs(base_dir, exist_ok=True)

    if os.path.exists(base_csv_path):
        print(f"Usando cache existente: {base_csv_path}")
        base_df = pd.read_csv(base_csv_path)
        return base_df, base_csv_path

    print("Construyendo cache base de landmarks (una sola vez)...")
    # Intentar mapear límites si existen
    boundaries_map = None
    if "video_boundaries_df" in globals() and video_boundaries_df is not None:
        boundaries_map = {
            r["video_path"]: (int(r["start_frame"]), int(r["end_frame"]))
            for _, r in video_boundaries_df.iterrows()
        }

    args = []
    for _, row in manifest_df.iterrows():
        vp = row["video_path"]
        label = row.get("label", None) if isinstance(row, dict) else row["label"]
        signer = (
            row.get("signer_id", "unknown")
            if isinstance(row, dict)
            else row["signer_id"]
        )
        if boundaries_map and vp in boundaries_map:
            s, e = boundaries_map[vp]
        else:
            s, e = None, None
        args.append((vp, label, signer, movement_threshold, base_dir, s, e))

    records = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        futures = [ex.submit(_extract_and_save_single_video, a) for a in args]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            rec = fut.result()
            if rec is not None:
                records.append(rec)

    base_df = pd.DataFrame.from_records(records)
    base_df.to_csv(base_csv_path, index=False)
    print(f"✅ Cache base guardado en: {base_csv_path} (registros: {len(base_df)})")
    return base_df, base_csv_path


def duplicate_base_csv(base_csv_path):
    """
    Crea una copia del base CSV con timestamp para reinicios sin reprocesar.
    """
    if not os.path.exists(base_csv_path):
        print(f"No existe base CSV para copiar: {base_csv_path}")
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    copy_path = base_csv_path.replace(".csv", f"_{ts}.copy.csv")
    shutil.copy2(base_csv_path, copy_path)
    print(f"Copia creada: {copy_path}")
    return copy_path


def load_sequences_from_base(base_df, subset_manifest, label2idx):
    """
    Carga secuencias desde el cache base (.npy) para un subconjunto del manifiesto.
    """
    path_to_row = {row["video_path"]: row for _, row in base_df.iterrows()}
    X, y = [], []
    missing = 0
    for _, row in subset_manifest.iterrows():
        vp = row["video_path"]
        if vp not in path_to_row:
            missing += 1
            continue
        rec = path_to_row[vp]
        try:
            seq = np.load(rec["npy_path"], allow_pickle=False)
            if len(seq) > 0:
                X.append(seq)
                y.append(label2idx[row["label"]])
        except Exception as e:
            print(f"Error cargando cache {rec['npy_path']}: {e}")
            continue
    if missing > 0:
        print(
            f"⚠️  {missing} videos no encontrados en cache base. (Considere reconstruir cache)"
        )
    return X, y


# Crear diccionario de etiquetas (del manifiesto completo)
all_labels = sorted(manifest_df["label"].unique())
label2idx = {label: idx for idx, label in enumerate(all_labels)}
print(f"Diccionario de etiquetas: {label2idx}")

# Procesar train set (paralelo)
if PRELOADED.get("datasets", False):
    print("\n=== SALTANDO PROCESAMIENTO: datasets ya importados/preexistentes ===")
    # Asegurar que paths estén definidos
    train_csv_path = globals().get(
        "train_csv_path", os.path.join(OUTPUT_DIR, "train_landmarks.csv")
    )
    val_csv_path = globals().get(
        "val_csv_path", os.path.join(OUTPUT_DIR, "val_landmarks.csv")
    )
else:
    print("\n=== PROCESANDO TRAIN SET (SECUENCIAL) ===")
    X_train_seq, y_train = process_videos_from_manifest_sequential(
        train_manifest, label2idx, movement_threshold=0.008
    )

    print("\n=== PROCESANDO VALIDATION SET (SECUENCIAL) ===")
    X_val_seq, y_val = process_videos_from_manifest_sequential(
        val_manifest, label2idx, movement_threshold=0.008
    )

    print(f"\n=== RESULTADOS DEL PROCESAMIENTO ===")
    print(f"Train: {len(X_train_seq)} videos")
    print(f"Validation: {len(X_val_seq)} videos")
    print(f"Total: {len(X_train_seq) + len(X_val_seq)} videos")

    if len(X_train_seq) == 0 and len(X_val_seq) == 0:
        print(
            "⚠️ No se obtuvieron secuencias. Reduce movement_threshold (p.ej. 0.006) o verifica las rutas de video."
        )

    # =============================
    # Padding de secuencias (TensorFlow GPU)
    # =============================
    print("\n=== APLICANDO PADDING (TF GPU) ===")

    # Train set
    X_train_pad = pad_sequences_tf_gpu(
        X_train_seq,
        maxlen=MAX_SEQ_LENGTH,
        padding="post",
        truncating="post",
        dtype="float32",
    )
    print(f"Train padding shape: {X_train_pad.shape}")

    # Validation set
    X_val_pad = pad_sequences_tf_gpu(
        X_val_seq,
        maxlen=MAX_SEQ_LENGTH,
        padding="post",
        truncating="post",
        dtype="float32",
    )
    print(f"Val padding shape: {X_val_pad.shape}")

    # Guardar los datasets procesados
    train_csv_path = os.path.join(OUTPUT_DIR, "train_landmarks.csv")
    val_csv_path = os.path.join(OUTPUT_DIR, "val_landmarks.csv")

    # Train
    n_samples_train, n_frames, n_features = X_train_pad.shape
    X_train_reshaped = X_train_pad.reshape((n_samples_train, n_frames * n_features))
    train_df = pd.DataFrame(X_train_reshaped)
    train_df["label"] = y_train
    train_df.to_csv(train_csv_path, index=False)

    # Validation
    n_samples_val, _, _ = X_val_pad.shape
    X_val_reshaped = X_val_pad.reshape((n_samples_val, n_frames * n_features))
    val_df = pd.DataFrame(X_val_reshaped)
    val_df["label"] = y_val
    val_df.to_csv(val_csv_path, index=False)

    print(f"\n✅ Datasets exportados:")
    print(f"Train: {train_csv_path}")
    print(f"Validation: {val_csv_path}")

# %% [markdown] {"id":"augmentation_section","jupyter":{"outputs_hidden":false}}
# # Paso 3.6: Aumentación de Datos en Tiempo de Entrenamiento

# %% [code] {"id":"augmentation_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T14:52:43.529420Z","iopub.execute_input":"2025-09-02T14:52:43.529722Z","iopub.status.idle":"2025-09-02T14:52:43.544982Z","shell.execute_reply.started":"2025-09-02T14:52:43.529702Z","shell.execute_reply":"2025-09-02T14:52:43.544420Z"}}
import numpy as np
import tensorflow as tf


def augment_sequence(
    sequence, jitter_prob=0.8, drop_prob=0.5, noise_std=0.002, drop_rate=0.15
):
    """
    Realiza aumentaciones on-the-fly sobre una secuencia de landmarks.

    - Maneja datos "base" (225 features) y "derivatives" (675 features).
    - Jitter de coordenadas: con prob 0.8 agrega ruido Gaussiano (std=0.002) SOLO a posiciones.
      Si la entrada es de 675 features, recalcula velocidad y aceleración desde las posiciones jitreadas.
    - Frame drop aleatorio: con prob 0.5 elimina un porcentaje de frames (controlado por drop_rate) si hay > 10 frames,
      y luego repone tamaño original con padding de ceros (post-padding) para mantener longitud fija.

    Args:
        sequence (np.ndarray): (n_frames, n_features) con n_features en {225, 675}
        jitter_prob (float): Probabilidad de aplicar jitter a posiciones
        drop_prob (float): Probabilidad de aplicar eliminación de frames
        noise_std (float): Desviación estándar del ruido Gaussiano
        drop_rate (float): Proporción de frames a eliminar cuando se activa el drop (por ejemplo, 0.15 = 15%).

    Returns:
        np.ndarray: Secuencia aumentada con la MISMA forma que la entrada.
    """
    if not isinstance(sequence, np.ndarray):
        sequence = np.asarray(sequence)

    seq = sequence.astype(np.float32, copy=True)
    n_frames, n_features = seq.shape
    if n_features not in (225, 675):
        return seq  # formato desconocido; no modificar

    is_derivatives = n_features == 675

    # Separar posiciones
    if is_derivatives:
        positions = seq[:, :225].copy()
    else:
        positions = seq.copy()

    # 1) Coordinate Jitter (posiciones solamente)
    if np.random.rand() < jitter_prob:
        noise = np.random.normal(loc=0.0, scale=noise_std, size=positions.shape).astype(
            np.float32
        )
        positions = positions + noise

    # 2) Random Frame Drop (porcentaje controlado por drop_rate si hay > 10 frames)
    current_len = positions.shape[0]
    target_len = n_frames
    if current_len > 10 and np.random.rand() < drop_prob:
        num_drop = max(1, int(round(drop_rate * current_len)))
        drop_indices = np.random.choice(
            current_len, size=num_drop, replace=False
        ).astype(int)
        keep_mask = np.ones(current_len, dtype=bool)
        keep_mask[drop_indices] = False
        positions = positions[keep_mask]

    # Recalcular (o construir) derivatives si corresponde
    if is_derivatives:
        # Velocidad (Δ)
        velocity = np.diff(positions, axis=0)
        velocity = np.pad(velocity, ((1, 0), (0, 0)), mode="constant")
        # Aceleración (ΔΔ)
        acceleration = np.diff(velocity, axis=0)
        acceleration = np.pad(acceleration, ((1, 0), (0, 0)), mode="constant")
        features = np.concatenate([positions, velocity, acceleration], axis=1).astype(
            np.float32
        )
    else:
        features = positions.astype(np.float32)

    # Asegurar longitud fija (post-padding con ceros)
    cur = features.shape[0]
    feat_dim = features.shape[1]
    if cur < target_len:
        pad = np.zeros((target_len - cur, feat_dim), dtype=features.dtype)
        features = np.concatenate([features, pad], axis=0)
    elif cur > target_len:
        features = features[:target_len]

    return features.astype(np.float32)


def make_train_dataset(
    X,
    y,
    batch_size=64,
    seed=None,
    enable_augment=False,
    jitter_prob=0.8,
    drop_prob=0.5,
    noise_std=0.002,
    drop_rate=0.15,
):
    """
    Crea un tf.data.Dataset para entrenamiento con shuffle, augment y prefetch.
    Configurado para ejecución determinista: orden de procesamiento y barajado reproducibles.
    Se puede desactivar la aumentación aleatoria con `enable_augment=False` o fijar probabilidades en 0.

    Parámetros relevantes de aumentación:
    - jitter_prob: probabilidad de aplicar jitter a posiciones
    - drop_prob: probabilidad de activar la eliminación de frames
    - drop_rate: porcentaje de frames a eliminar cuando se activa (p. ej. 0.15 = 15%)
    """
    X = X.astype(np.float32)
    y = y.astype(np.int32)
    seq_len = X.shape[1]
    n_features = X.shape[2]

    if seed is None:
        seed = globals().get("SEED", 42)

    ds = tf.data.Dataset.from_tensor_slices((X, y))

    opts = tf.data.Options()
    opts.experimental_deterministic = True
    ds = ds.with_options(opts)

    ds = ds.shuffle(buffer_size=len(X), seed=seed, reshuffle_each_iteration=True)

    # If augmentation is disabled (or probs are zero), bypass the map entirely
    if (not enable_augment) or (jitter_prob == 0.0 and drop_prob == 0.0):
        ds = ds.batch(batch_size)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    def _py_augment(x):
        def _do_aug(t):
            return augment_sequence(
                t,
                jitter_prob=jitter_prob,
                drop_prob=drop_prob,
                noise_std=noise_std,
                drop_rate=drop_rate,
            ).astype(np.float32)

        aug = tf.py_function(func=_do_aug, inp=[x], Tout=tf.float32)
        aug.set_shape((seq_len, n_features))
        return aug

    def _map_fn(x, y):
        x = _py_augment(x)
        return x, y

    # Use single-threaded map for strict determinism
    ds = ds.map(_map_fn, num_parallel_calls=1)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def make_val_dataset(X, y, batch_size=64):
    """Crea un tf.data.Dataset para validación (sin augment) en modo determinista."""
    X = X.astype(np.float32)
    y = y.astype(np.int32)
    ds = tf.data.Dataset.from_tensor_slices((X, y))

    opts = tf.data.Options()
    opts.experimental_deterministic = True
    ds = ds.with_options(opts)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# %% [markdown] {"id":"load_processed_data","jupyter":{"outputs_hidden":false}}
# # Paso 4. Cargar los Datos Procesados

# %% [code] {"id":"load_data_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T14:52:47.268105Z","iopub.execute_input":"2025-09-02T14:52:47.268567Z","iopub.status.idle":"2025-09-02T14:52:51.373575Z","shell.execute_reply.started":"2025-09-02T14:52:47.268544Z","shell.execute_reply":"2025-09-02T14:52:51.372995Z"}}
import pandas as pd
import numpy as np

# Cargar los datasets procesados
print("Cargando datasets procesados...")

# Train
train_df = pd.read_csv(train_csv_path)
y_train = train_df["label"].values
X_train_flat = train_df.drop(columns=["label"]).values
# Ensure MAX_SEQ_LENGTH is set correctly to 60
MAX_SEQ_LENGTH = 60
N_FEATURES = int(X_train_flat.shape[1] / MAX_SEQ_LENGTH)
X_train_base = X_train_flat.reshape((X_train_flat.shape[0], MAX_SEQ_LENGTH, N_FEATURES))

# Validation
val_df = pd.read_csv(val_csv_path)
y_val = val_df["label"].values
X_val_flat = val_df.drop(columns=["label"]).values
X_val_base = X_val_flat.reshape((X_val_flat.shape[0], MAX_SEQ_LENGTH, N_FEATURES))

print("Formas originales después de cargar y reformar (sin derivadas):")
print(f"Train: {X_train_base.shape}, labels: {y_train.shape}")
print(f"Validation: {X_val_base.shape}, labels: {y_val.shape}")

# Usar dataset base (sin derivadas)
X_train = X_train_base
X_val = X_val_base

# Verificar distribución de clases
from collections import Counter

print(f"\nDistribución train: {Counter(y_train)}")
print(f"Distribución val: {Counter(y_val)}")

# %% [markdown] {"id":"repro_section","jupyter":{"outputs_hidden":false}}
# ## Nota: Reproducibilidad (semillas)
# Fijamos semillas para resultados reproducibles de NumPy, Python y TensorFlow.

# %% [code] {"id":"repro_code","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T14:52:54.172440Z","iopub.execute_input":"2025-09-02T14:52:54.172800Z","iopub.status.idle":"2025-09-02T14:52:54.177239Z","shell.execute_reply.started":"2025-09-02T14:52:54.172777Z","shell.execute_reply":"2025-09-02T14:52:54.176679Z"}}
import os as _os
import random as _random
import numpy as _np
import tensorflow as tf

SEED = 42
_os.environ["PYTHONHASHSEED"] = str(SEED)
_np.random.seed(SEED)
_random.seed(SEED)
tf.random.set_seed(SEED)

# %% [markdown] {"id":"FPWqNTbKY1oK","jupyter":{"outputs_hidden":false}}
# # Paso 5. Construcción/Definición del modelo

# %% [code] {"id":"_D0_0OaQY5MC","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T14:52:56.066257Z","iopub.execute_input":"2025-09-02T14:52:56.066842Z","iopub.status.idle":"2025-09-02T14:52:56.091524Z","shell.execute_reply.started":"2025-09-02T14:52:56.066821Z","shell.execute_reply":"2025-09-02T14:52:56.090764Z"}}
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization
from tensorflow.keras.layers import (
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    MultiHeadAttention,
    LayerNormalization,
    Lambda,
    Multiply,
    Input,
    Softmax,
    Add,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers

num_classes = len(np.unique(np.concatenate([y_train, y_val])))


def build_tcn_model(
    seq_len, feat_dim, num_classes, n_blocks=4, filters=128, kernel_size=5, dropout=0.2
):
    inputs = Input(shape=(seq_len, feat_dim))
    x = inputs

    dilations = [1, 2, 4, 8]
    for i, d in enumerate(dilations[: max(1, min(n_blocks, len(dilations)))]):
        y = Conv1D(
            filters,
            kernel_size,
            padding="causal",
            dilation_rate=d,
            activation="relu",
            kernel_regularizer=regularizers.l2(1e-4),
        )(x)
        y = LayerNormalization(epsilon=1e-6)(y)
        y = Dropout(0.3)(y)
        y = Conv1D(
            filters, 1, padding="same", kernel_regularizer=regularizers.l2(1e-4)
        )(y)
        if x.shape[-1] != filters:
            x = Conv1D(
                filters, 1, padding="same", kernel_regularizer=regularizers.l2(1e-4)
            )(x)
        x = Add()([x, y])

    x = GlobalAveragePooling1D()(x)
    x = Dropout(dropout)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    optimizer = Adam(learning_rate=1e-3)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# NUEVO: Modelo Transformer pequeño para secuencias de landmarks


def build_transformer_model(
    seq_len,
    feat_dim,
    num_classes,
    d_model=128,
    num_heads=4,
    ff_dim=256,
    num_layers=2,
    dropout=0.2,
):
    inputs = Input(shape=(seq_len, feat_dim))
    x = Dense(d_model)(inputs)

    # Positional embeddings (entrenables) con broadcasting sobre batch
    pos_indices = tf.range(start=0, limit=seq_len, delta=1)
    pos_emb_layer = tf.keras.layers.Embedding(input_dim=seq_len, output_dim=d_model)
    pos_emb = pos_emb_layer(pos_indices)  # (seq_len, d_model)
    pos_emb = tf.expand_dims(pos_emb, axis=0)  # (1, seq_len, d_model)
    x = Add()([x, pos_emb])

    key_dim_per_head = max(1, d_model // num_heads)

    for _ in range(num_layers):
        attn_out = MultiHeadAttention(
            num_heads=num_heads, key_dim=key_dim_per_head, dropout=dropout
        )(x, x)
        x = Add()([x, attn_out])
        x = LayerNormalization(epsilon=1e-6)(x)

        ffn = Dense(ff_dim, activation="relu")(x)
        ffn = Dropout(dropout)(ffn)
        ffn = Dense(d_model)(ffn)
        x = Add()([x, ffn])
        x = LayerNormalization(epsilon=1e-6)(x)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(dropout)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    optimizer = Adam(learning_rate=1e-3)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# %% [markdown] {"id":"QQKFvMEWY_yC","jupyter":{"outputs_hidden":false}}
# # Paso 6. Entrenamiento

# %% [markdown] {"id":"train_explanation","jupyter":{"outputs_hidden":false}}
# En este paso entrenamos el modelo con:
# - `epochs=500`: para permitir convergencia; usar EarlyStopping/ReduceLROnPlateau para regular.
# - `batch_size=64`: tamaño de lote moderado.
# - `validation_data`: monitoriza pérdida y exactitud sobre validación.
# Puede ajustar `epochs`, `batch_size` y los callbacks según recursos y tamaño del dataset.

# %% [code] {"id":"MDrBKvTDY93a","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T14:52:58.106983Z","iopub.execute_input":"2025-09-02T14:52:58.107224Z","iopub.status.idle":"2025-09-02T14:55:32.384553Z","shell.execute_reply.started":"2025-09-02T14:52:58.107209Z","shell.execute_reply":"2025-09-02T14:55:32.383975Z"}}
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

callbacks = [
    EarlyStopping(patience=60, restore_best_weights=True, monitor="val_loss"),
    ReduceLROnPlateau(factor=0.5, patience=8),
]

# Default/global augmentation settings (used as fallbacks)
AUGMENT_ENABLED = False  # Cambia a True para activar jitter y frame drop por defecto
JITTER_PROB = 0.8 if AUGMENT_ENABLED else 0.0
DROP_PROB = 0.5 if AUGMENT_ENABLED else 0.0
DROP_RATE = 0.15  # valor por defecto usado si el experimento no lo sobrescribe
print(
    f"Training augmentation default: {AUGMENT_ENABLED} (jitter={JITTER_PROB}, drop={DROP_PROB}, drop_rate={DROP_RATE})"
)

# Experimentos con configuración de aumentación por modelo
# - transformer_small: aumentación más agresiva (noise_std=0.004, drop_rate=0.15)
# - tcn_base: aumentación más suave (noise_std=0.002, drop_rate=0.10)
experiments = [
    (
        "tcn_base",
        X_train_base,
        X_val_base,
        {
            "enable": True,
            "jitter_prob": 0.6,
            "drop_prob": 0.4,
            "noise_std": 0.002,
            "drop_rate": 0.10,
        },
    ),
    (
        "transformer_small",
        X_train_base,
        X_val_base,
        {
            "enable": True,
            "jitter_prob": 0.9,
            "drop_prob": 0.5,
            "noise_std": 0.004,
            "drop_rate": 0.15,
        },
    ),
]

results = {}
trained_models = {}
for name, Xtr, Xva, aug_cfg in experiments:
    print(f"\n=== Entrenando {name} ===")
    seq_len = Xtr.shape[1]
    feat_dim = Xtr.shape[2]

    if name.startswith("tcn"):
        model_exp = build_tcn_model(
            seq_len,
            feat_dim,
            num_classes,
            n_blocks=4,
            filters=128,
            kernel_size=5,
            dropout=0.2,
        )
    elif name.startswith("transformer"):
        model_exp = build_transformer_model(
            seq_len,
            feat_dim,
            num_classes,
            d_model=128,
            num_heads=4,
            ff_dim=256,
            num_layers=2,
            dropout=0.2,
        )
    else:
        raise ValueError(f"Modelo no reconocido: {name}")

    # Determinar configuración de aumentación por experimento
    enable_aug = aug_cfg.get("enable", AUGMENT_ENABLED)
    jitter = aug_cfg.get("jitter_prob", JITTER_PROB)
    drop_p = aug_cfg.get("drop_prob", DROP_PROB)
    noise = aug_cfg.get("noise_std", 0.002)
    drop_r = aug_cfg.get("drop_rate", DROP_RATE)
    print(
        f"Augment settings -> enable={enable_aug}, jitter={jitter}, drop={drop_p}, noise_std={noise}, drop_rate={drop_r}"
    )

    # Construir datasets
    train_ds = make_train_dataset(
        Xtr,
        y_train,
        batch_size=64,
        seed=SEED,
        enable_augment=enable_aug,
        jitter_prob=jitter,
        drop_prob=drop_p,
        noise_std=noise,
        drop_rate=drop_r,
    )
    val_ds = make_val_dataset(Xva, y_val, batch_size=64)

    history = model_exp.fit(
        train_ds,
        validation_data=val_ds,
        epochs=200,
        callbacks=callbacks,
        verbose=1,
    )

    val_loss, val_acc = model_exp.evaluate(val_ds, verbose=0)
    results[name] = {"val_loss": float(val_loss), "val_acc": float(val_acc)}
    trained_models[name] = model_exp
    print(f"{name} -> val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}")

print("\nResumen resultados:")
for k, v in results.items():
    print(f"{k}: acc={v['val_acc']:.4f}, loss={v['val_loss']:.4f}")

# Seleccionar automáticamente el mejor modelo por val_acc para test/export
best_model_name = (
    max(results.keys(), key=lambda k: results[k]["val_acc"]) if results else None
)
if best_model_name is not None:
    model_exp = trained_models[best_model_name]
    print(
        f"\nUsando el mejor modelo para test/export: {best_model_name} -> acc={results[best_model_name]['val_acc']:.4f}, loss={results[best_model_name]['val_loss']:.4f}"
    )

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Exportar modelo

# %% [code] {"execution":{"iopub.status.busy":"2025-09-02T15:05:28.706800Z","iopub.execute_input":"2025-09-02T15:05:28.707079Z","iopub.status.idle":"2025-09-02T15:05:28.829412Z","shell.execute_reply.started":"2025-09-02T15:05:28.707060Z","shell.execute_reply":"2025-09-02T15:05:28.828811Z"},"jupyter":{"outputs_hidden":false}}
from tensorflow.keras.models import save_model
import numpy as np

# Exportar modelo en H5
model_path = "modelo_final.h5"
save_model(model_exp, model_path)
print(f"Modelo guardado en: {model_path}")

# Exportar labels en TXT con los nombres de las palabras (en orden de índice)
if "label2idx" in globals():
    # Ordenar por índice para asegurar que la línea N corresponde a la clase N
    labels_to_export = [
        label for label, idx in sorted(label2idx.items(), key=lambda item: item[1])
    ]
else:
    # Fallback si no se encuentra el mapeo: exportar los índices numéricos
    print("⚠️ 'label2idx' no encontrado. Exportando índices numéricos a labels.txt.")
    labels_to_export = np.unique(y_train)

with open("labels.txt", "w", encoding="utf-8") as f:
    for lbl in labels_to_export:
        f.write(str(lbl) + "\n")

print("Labels guardados en: labels.txt")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # PASO 7 - TEST

# %% [code] {"id":"uG7tPK8i14Ek","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T15:02:49.539120Z","iopub.execute_input":"2025-09-02T15:02:49.539414Z","iopub.status.idle":"2025-09-02T15:02:55.420348Z","shell.execute_reply.started":"2025-09-02T15:02:49.539395Z","shell.execute_reply":"2025-09-02T15:02:55.419522Z"}}
import os
import glob
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp

# --- Configuración del Directorio ---
# Puedes sobrescribir con una variable de entorno: export TEST_VIDEOS_DIR=/ruta/a/videos
TEST_VIDEOS_DIR = os.environ.get("TEST_VIDEOS_DIR") or "/kaggle/input/video-test2/"

# --- Configuración del Modelo ---
model_to_test = globals().get("model_exp", None)
if model_to_test is None:
    raise RuntimeError(
        "Modelo no encontrado ('model_exp'). Entrena el modelo antes de ejecutar el test."
    )

# --- Invertir el diccionario de etiquetas ---
if "label2idx" not in globals():
    raise RuntimeError(
        "Diccionario 'label2idx' no encontrado. Ejecuta las celdas de procesamiento/entrenamiento primero."
    )
idx2label = {idx: label for label, idx in label2idx.items()}


def visualize_landmarks_sampled(
    video_path,
    start_frame,
    end_frame,
    num_frames=6,
    frame_width=320,
    frame_height=240,
    frames_per_row=3,
):
    """
    Muestra una grilla con varios frames del segmento activo [start_frame, end_frame]
    con landmarks de Pose y Manos dibujados (misma configuración que en entrenamiento).
    """
    import math

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"   ⚠️ No se puede abrir {video_path} para visualización")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total == 0:
        print("   ⚠️ Total de frames desconocido; no se visualizarán frames")
        cap.release()
        return

    s = max(0, int(start_frame))
    e = (
        min(total - 1, int(end_frame))
        if end_frame is not None and total > 0
        else total - 1
    )
    if e < s:
        s, e = 0, min(total - 1, 0)

    num = max(1, min(num_frames, (e - s + 1)))
    indices = np.linspace(s, e, num=num, dtype=int)

    frames = []
    with (
        mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose,
        mp_hands.Hands(
            max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as hands,
    ):
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            pose_results = pose.process(image)
            hands_results = hands.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Dibujar pose
            if pose_results and pose_results.pose_landmarks is not None:
                mp_drawing.draw_landmarks(
                    image,
                    pose_results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(80, 22, 10), thickness=2, circle_radius=3
                    ),
                    mp_drawing.DrawingSpec(
                        color=(80, 44, 121), thickness=2, circle_radius=2
                    ),
                )

            # Dibujar manos
            if hands_results and hands_results.multi_hand_landmarks:
                for hand_lm in hands_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image,
                        hand_lm,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(
                            color=(121, 22, 76), thickness=2, circle_radius=3
                        ),
                        mp_drawing.DrawingSpec(
                            color=(121, 44, 250), thickness=2, circle_radius=2
                        ),
                    )

            # Redimensionar para display
            image_resized = cv2.resize(image, (frame_width, frame_height))
            frames.append((image_resized, f"F{idx}"))

    cap.release()

    if not frames:
        print("   ⚠️ No se pudieron generar frames con landmarks para visualización")
        return

    rows = int(math.ceil(len(frames) / frames_per_row))
    fig, axes = plt.subplots(
        rows, frames_per_row, figsize=(frames_per_row * 3.4, rows * 2.8)
    )
    if rows == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for i, (img, title) in enumerate(frames):
        axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[i].set_title(title, fontsize=9)
        axes[i].axis("off")

    plt.suptitle(f"Landmarks: {os.path.basename(video_path)}", fontsize=12)
    plt.tight_layout()
    plt.show()


# --- Buscar archivos de video ---
test_video_files = sorted(
    glob.glob(os.path.join(TEST_VIDEOS_DIR, "*.mp4"))
    + glob.glob(os.path.join(TEST_VIDEOS_DIR, "*.mov"))
    + glob.glob(os.path.join(TEST_VIDEOS_DIR, "*.MOV"))
)

if not test_video_files:
    print(f"📂 No se encontraron videos en '{TEST_VIDEOS_DIR}'.")
    print("Define $TEST_VIDEOS_DIR o coloca videos .mp4 o .mov en esa carpeta.")
else:
    print(
        f"✅ Se encontraron {len(test_video_files)} videos para probar en '{TEST_VIDEOS_DIR}'."
    )
    print("-" * 30)

    for video_path in test_video_files:
        video_filename = os.path.basename(video_path)
        print(f"\n▶️  Procesando video: {video_filename}")

        # 1) Visualización de landmarks en varios frames del segmento activo
        s_vis, e_vis = find_sign_boundaries(video_path, movement_threshold=0.008)
        visualize_landmarks_sampled(
            video_path,
            s_vis,
            e_vis,
            num_frames=6,
            frame_width=320,
            frame_height=240,
            frames_per_row=3,
        )

        # 2) Extracción de landmarks EXACTAMENTE como en entrenamiento (Pose+Manos, 75*3 = 225, normalizados por hombros)
        try:
            seq = extract_landmarks_from_video_active(
                video_path, movement_threshold=0.008
            )
        except Exception as exc:
            print(f"   ⚠️ Error extrayendo landmarks: {exc}")
            print("-" * 30)
            continue

        if seq is None or len(seq) == 0:
            print("   ⚠️ Secuencia vacía (no se detectaron landmarks). Saltando.")
            print("-" * 30)
            continue

        # Asegurar tipo y aplicar padding a MAX_SEQ_LENGTH (mismo que entrenamiento)
        seq = seq.astype(np.float32)
        X_pad = pad_sequences_tf_gpu(
            [seq],
            maxlen=MAX_SEQ_LENGTH,
            padding="post",
            truncating="post",
            dtype="float32",
        )

        # Validar dimensión de features frente al modelo
        if (
            hasattr(model_to_test, "input_shape")
            and model_to_test.input_shape is not None
        ):
            model_feat_dim = model_to_test.input_shape[-1]
            if model_feat_dim is not None and int(model_feat_dim) != int(
                X_pad.shape[-1]
            ):
                print(
                    f"   ⚠️ Dimensión de features distinta a la del modelo: modelo={model_feat_dim}, entrada={X_pad.shape[-1]}"
                )
                print(
                    "   Verifica que el entrenamiento usó SOLO Pose+Manos (225 features)."
                )

        # Predicción
        probs = model_to_test.predict(X_pad, verbose=0)[0]
        top_indices = np.argsort(probs)[::-1][:5]

        print("   ✨ Top 5 Predicciones:")
        for i, idx in enumerate(top_indices, 1):
            label = idx2label.get(int(idx), f"cls_{int(idx)}")
            confidence = float(probs[idx])
            print(f"   {i}. '{label}' (Confianza: {confidence:.2%})")
        print("-" * 30)

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T15:04:01.295414Z","iopub.execute_input":"2025-09-02T15:04:01.295786Z","iopub.status.idle":"2025-09-02T15:04:01.305954Z","shell.execute_reply.started":"2025-09-02T15:04:01.295765Z","shell.execute_reply":"2025-09-02T15:04:01.305342Z"}}


def show_random_videos_with_landmarks_and_predictions(
    num_videos=3,
    random_state=None,
    manifest=None,
    movement_threshold=0.008,
    frames_per_video=6,
    frames_per_row=3,
    frame_width=320,
    frame_height=240,
):
    """
    Muestra, para 'num_videos' ejemplos aleatorios del dataset, una grilla de frames
    con landmarks (Pose + Manos) dibujados y reporta la etiqueta real y las top-4
    predicciones del modelo con porcentajes.

    Args:
        num_videos (int): cantidad de videos a muestrear aleatoriamente.
        random_state (int|None): semilla para reproducibilidad.
        manifest (pd.DataFrame|None): DataFrame con columnas 'video_path' y 'label'.
            Si es None, se usa 'manifest_df' global.
        movement_threshold (float): umbral para detectar segmento activo.
        frames_per_video (int): cantidad de frames a visualizar por video.
        frames_per_row (int): cantidad de columnas en la grilla por video.
        frame_width (int): ancho de cada frame visualizado.
        frame_height (int): alto de cada frame visualizado.
    """
    import pandas as _pd

    if model_to_test is None:
        raise RuntimeError(
            "No hay modelo cargado en 'model_to_test'. Entrena antes de previsualizar."
        )

    df = manifest if manifest is not None else globals().get("manifest_df", None)
    if df is None or len(df) == 0:
        raise RuntimeError("No hay manifiesto disponible para muestrear videos.")

    # Filtrar solo entradas con ruta existente
    df_ok = df[df["video_path"].apply(lambda p: os.path.exists(p))]
    if len(df_ok) == 0:
        raise RuntimeError("Ninguna ruta de video del manifiesto existe en disco.")

    sample_df = df_ok.sample(n=min(num_videos, len(df_ok)), random_state=random_state)

    for _, row in sample_df.iterrows():
        vp = row["video_path"]
        gt_label = row["label"]
        print(f"\n🎞️  Video: {os.path.basename(vp)} | GT: {gt_label}")

        # Visualización del segmento activo
        s_vis, e_vis = find_sign_boundaries(vp, movement_threshold=movement_threshold)
        visualize_landmarks_sampled(
            vp,
            s_vis,
            e_vis,
            num_frames=frames_per_video,
            frame_width=frame_width,
            frame_height=frame_height,
            frames_per_row=frames_per_row,
        )

        # Extracción igual que entrenamiento para predicción
        try:
            seq = extract_landmarks_from_video_active(
                vp, movement_threshold=movement_threshold
            )
        except Exception as exc:
            print(f"   ⚠️ Error extrayendo landmarks: {exc}")
            continue

        if seq is None or len(seq) == 0:
            print("   ⚠️ Secuencia vacía; no se puede predecir.")
            continue

        X_pad = pad_sequences_tf_gpu(
            [seq.astype(np.float32)],
            maxlen=MAX_SEQ_LENGTH,
            padding="post",
            truncating="post",
            dtype="float32",
        )

        # Predicción y top-4
        probs = model_to_test.predict(X_pad, verbose=0)[0]
        top_k = 4
        top_indices = np.argsort(probs)[::-1][:top_k]
        print("   ✨ Top predicciones:")
        for rank, idx in enumerate(top_indices, 1):
            label = idx2label.get(int(idx), f"cls_{int(idx)}")
            confidence = float(probs[idx])
            print(f"   {rank}. {label}: {confidence:.2%}")


# Ejemplo de uso (descomentá para ejecutar):
# show_random_videos_with_landmarks_and_predictions(num_videos=3, random_state=42)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Paso 8. Análisis de Errores y Métricas por Etiqueta
# #
# En esta sección evaluamos el modelo sobre el conjunto de validación para entender:
# - Métricas por clase (precision, recall, F1, soporte)
# - Matriz de confusión (cruda y normalizada por filas)
# - Clases con mejor/peor desempeño
# - Principales confusiones (pares etiqueta-verdadera vs etiqueta-predicha)
# - Top-1 y Top-3 accuracy globales

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T15:04:06.708357Z","iopub.execute_input":"2025-09-02T15:04:06.708643Z","iopub.status.idle":"2025-09-02T15:04:08.717127Z","shell.execute_reply.started":"2025-09-02T15:04:06.708599Z","shell.execute_reply":"2025-09-02T15:04:08.716355Z"}}
import numpy as _np
import pandas as _pd
import os as _os
import matplotlib.pyplot as _plt

# Dependencias para métricas
from sklearn.metrics import (
    classification_report as _classification_report,
    confusion_matrix as _confusion_matrix,
    accuracy_score as _accuracy_score,
    top_k_accuracy_score as _top_k_accuracy_score,
)

# Intentar usar seaborn para mejores gráficas; fallback a matplotlib si no está
try:
    import seaborn as _sns  # type: ignore

    _HAS_SNS = True
except Exception:
    _HAS_SNS = False

# Validaciones de variables necesarias
if "model_exp" not in globals() or model_exp is None:
    raise RuntimeError(
        "Modelo no disponible en 'model_exp'. Entrena antes de ejecutar el análisis."
    )
if "X_val" not in globals() or "y_val" not in globals():
    raise RuntimeError(
        "Datos de validación no cargados. Ejecuta la sección de carga de datos (Paso 4)."
    )
if "label2idx" not in globals():
    raise RuntimeError(
        "Diccionario 'label2idx' no encontrado. Ejecuta el procesamiento para construirlo."
    )

# Nombres/orden de clases consistentes con índices
_class_names = [lbl for lbl, idx in sorted(label2idx.items(), key=lambda kv: kv[1])]
_num_classes = len(_class_names)

# Predicciones y probabilidades
_val_probs = model_exp.predict(X_val, batch_size=64, verbose=0)
_val_pred = _np.argmax(_val_probs, axis=1)

# Top-k metrics
_top1_acc = _accuracy_score(y_val, _val_pred)
_top3_acc = _top_k_accuracy_score(
    y_val, _val_probs, k=min(3, _num_classes), labels=list(range(_num_classes))
)
print(f"Top-1 Accuracy (val): {_top1_acc:.4f}")
print(f"Top-3 Accuracy (val): {_top3_acc:.4f}")

# Reporte por clase
_report_dict = _classification_report(
    y_true=y_val,
    y_pred=_val_pred,
    target_names=_class_names,
    output_dict=True,
    zero_division=0,
)
_report_df = _pd.DataFrame(_report_dict).T

# Extraer métricas por clase (filtrar filas especiales como 'accuracy', 'macro avg', 'weighted avg')
_per_class_df = (
    _report_df.loc[[name for name in _class_names if name in _report_df.index]]
    .reset_index()
    .rename(columns={"index": "label"})
)

# Matriz de confusión
_cm = _confusion_matrix(y_val, _val_pred, labels=list(range(_num_classes)))
_cm_norm = _cm.astype("float")
row_sums = _cm_norm.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1.0  # evitar división por cero
_cm_norm = _cm_norm / row_sums

# Guardar a disco
_eval_dir = _os.path.join(OUTPUT_DIR, "eval")
_os.makedirs(_eval_dir, exist_ok=True)
_report_csv = _os.path.join(_eval_dir, "classification_report_per_class.csv")
_cm_csv = _os.path.join(_eval_dir, "confusion_matrix_counts.csv")
_cm_norm_csv = _os.path.join(_eval_dir, "confusion_matrix_normalized.csv")
_per_class_df.to_csv(_report_csv, index=False)
_pd.DataFrame(_cm, index=_class_names, columns=_class_names).to_csv(_cm_csv)
_pd.DataFrame(_cm_norm, index=_class_names, columns=_class_names).to_csv(_cm_norm_csv)
print(f"Reportes guardados en: {_eval_dir}")

# Mostrar resumen de clases peor/mejor (por recall)
_per_class_sorted = _per_class_df.sort_values(by="recall", ascending=True)
print("\n=== Peores 10 clases por recall ===")
print(
    _per_class_sorted[["label", "precision", "recall", "f1-score", "support"]].head(10)
)
print("\n=== Mejores 10 clases por recall ===")
print(
    _per_class_sorted[["label", "precision", "recall", "f1-score", "support"]].tail(10)
)

# Gráfica: Recall por clase (ordenado)
_plt.figure(figsize=(12, max(4, 0.25 * len(_per_class_sorted))))
if _HAS_SNS:
    _sns.barplot(data=_per_class_sorted, y="label", x="recall", palette="viridis")
else:
    _plt.barh(
        _per_class_sorted["label"], _per_class_sorted["recall"], color="steelblue"
    )
_plt.title("Recall por clase (validación) - orden ascendente")
_plt.xlabel("Recall")
_plt.ylabel("Etiqueta")
_plt.xlim(0, 1)
_plt.tight_layout()
_plt.show()

# Gráfica: Matriz de confusión normalizada (por fila)
_plt.figure(figsize=(max(6, 0.35 * _num_classes), max(5, 0.35 * _num_classes)))
if _HAS_SNS:
    _sns.heatmap(
        _cm_norm,
        annot=False,
        cmap="Blues",
        xticklabels=_class_names,
        yticklabels=_class_names,
        vmin=0.0,
        vmax=1.0,
        cbar=True,
        square=True,
    )
else:
    _plt.imshow(_cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    _plt.xticks(ticks=range(_num_classes), labels=_class_names, rotation=90)
    _plt.yticks(ticks=range(_num_classes), labels=_class_names)
_plt.title("Matriz de confusión (normalizada por fila) - Validación")
_plt.xlabel("Predicción")
_plt.ylabel("Etiqueta verdadera")
_plt.tight_layout()
_plt.show()

# Principales confusiones (pares más frecuentes y su tasa relativa)
_records = []
_support = _cm.sum(axis=1)
for i_true in range(_num_classes):
    for j_pred in range(_num_classes):
        if i_true == j_pred:
            continue
        count = int(_cm[i_true, j_pred])
        if count <= 0:
            continue
        rate = float(count) / float(_support[i_true]) if _support[i_true] > 0 else 0.0
        _records.append(
            {
                "true_label": _class_names[i_true],
                "pred_label": _class_names[j_pred],
                "count": count,
                "rate": rate,
            }
        )
_confusions_df = _pd.DataFrame.from_records(_records)
_confusions_df = _confusions_df.sort_values(by=["rate", "count"], ascending=False)
_confusions_csv = _os.path.join(_eval_dir, "top_confusions.csv")
_confusions_df.to_csv(_confusions_csv, index=False)

print("\n=== Principales confusiones (top 15 por tasa relativa) ===")
print(_confusions_df.head(15))
print(f"Confusiones guardadas en: {_confusions_csv}")

# Resumen global
print("\n=== Resumen Global ===")
print(f"Clases: {_num_classes}")
print(f"Muestras de validación: {len(y_val)}")
print(f"Top-1 acc: {_top1_acc:.4f} | Top-3 acc: {_top3_acc:.4f}")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Paso 8.1. Clases con menos videos y conteos específicos (2, 3 y 4)
# #
# Esta celda imprime:
# - Las clases con menos videos en el dataset (y cuántas son)
# - La cantidad de clases con exactamente 2, 3 y 4 videos (y ejemplos de sus nombres)

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-09-02T15:04:15.486256Z","iopub.execute_input":"2025-09-02T15:04:15.486961Z","iopub.status.idle":"2025-09-02T15:04:15.523942Z","shell.execute_reply.started":"2025-09-02T15:04:15.486931Z","shell.execute_reply":"2025-09-02T15:04:15.523112Z"}}
# Usar el manifiesto global si está disponible; si no, fallback a train+val manifest
_df_source = globals().get("manifest_df", None)
if _df_source is None:
    if "train_manifest" in globals() and "val_manifest" in globals():
        try:
            _df_source = pd.concat([train_manifest, val_manifest], ignore_index=True)
            if "video_path" in _df_source.columns:
                _df_source = _df_source.drop_duplicates(subset=["video_path"])
        except Exception:
            _df_source = None

if _df_source is None or len(_df_source) == 0:
    raise RuntimeError(
        "No hay datos de manifiesto disponibles para calcular conteos por clase."
    )

_label_counts = _df_source.groupby("label").size().sort_values()
_total_classes = int(_label_counts.shape[0])
_min_count = int(_label_counts.min()) if _total_classes > 0 else 0
_labels_min = _label_counts[_label_counts == _min_count].index.tolist()

print(f"Total de clases: {_total_classes}")
print(f"Conteo mínimo por clase: {_min_count}")
print(f"Cantidad de clases con {_min_count} videos: {len(_labels_min)}")

_max_show = 50
if len(_labels_min) > 0:
    _show = _labels_min[:_max_show]
    print(
        f"Clases con {_min_count} videos (primeras {len(_show)} de {len(_labels_min)}):"
    )
    print(", ".join(map(str, _show)) + (" ..." if len(_labels_min) > _max_show else ""))

for _k in [2, 3, 4]:
    _nk = int((_label_counts == _k).sum())
    print(f"Clases con exactamente {_k} videos: {_nk}")
    if _nk > 0:
        _labels_k = _label_counts[_label_counts == _k].index.tolist()
        _showk = _labels_k[:_max_show]
        print(
            f" - Ejemplos (primeras {len(_showk)} de {_nk}): "
            + ", ".join(map(str, _showk))
            + (" ..." if _nk > _max_show else "")
        )

# Distribución completa de #videos por clase (value_counts de los conteos)
_dist = _label_counts.value_counts().sort_index()
print("\nDistribución de #videos por clase (conteo -> #clases):")
for _cnt, _ncls in _dist.items():
    print(f"{int(_cnt)} -> {int(_ncls)}")

print("\nTabla (primeras 20 clases con menos videos):")
print(_label_counts.head(20))

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Paso 8.2. Detección de videos duplicados (exactos y por contenido)
# #
# Objetivo:
# - Detectar videos duplicados aunque tengan nombres distintos
# - Dos niveles:
#   - Duplicados exactos por hash de archivo (MD5)
#   - Duplicados por contenido usando un fingerprint visual muestreando frames
# - Genera reportes CSV y un manifiesto deduplicado opcional.

# %% [code] {"jupyter":{"outputs_hidden":false}}
import os as __os
import cv2 as __cv2
import hashlib as __hashlib
import numpy as __np
import pandas as __pd
from tqdm.auto import tqdm as __tqdm

# Fuente del manifiesto
__src_manifest = globals().get("manifest_df", None)
if __src_manifest is None:
    if "train_manifest" in globals() and "val_manifest" in globals():
        try:
            __src_manifest = __pd.concat(
                [train_manifest, val_manifest], ignore_index=True
            )
            if "video_path" in __src_manifest.columns:
                __src_manifest = __src_manifest.drop_duplicates(subset=["video_path"])
        except Exception:
            __src_manifest = None

if __src_manifest is None or len(__src_manifest) == 0:
    raise RuntimeError("No hay manifiesto disponible para detectar duplicados.")

# Filtrar solo rutas existentes
__src_manifest = __src_manifest[
    __src_manifest["video_path"].apply(lambda p: __os.path.exists(p))
].reset_index(drop=True)
if len(__src_manifest) == 0:
    raise RuntimeError(
        "Ninguna ruta de video existe en disco para análisis de duplicados."
    )


def __compute_file_md5(path, chunk_size=8 * 1024 * 1024):
    h = __hashlib.md5()
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def __compute_video_fingerprint(path, n_samples=8, resize=24):
    """
    Fingerprint simple por contenido:
    - Muestra n_samples frames equiespaciados
    - Convierte a gris, redimensiona a (resize x resize)
    - Promedia los frames y binariza por la mediana -> vector de bits -> hex
    Robusto a cambios menores; suficiente para detectar copias idénticas/re-encodes simples.
    """
    cap = __cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    total = int(cap.get(__cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return None
    idxs = __np.linspace(
        0, max(0, total - 1), num=min(n_samples, max(1, total)), dtype=int
    )
    acc = None
    count = 0
    for idx in idxs:
        cap.set(__cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = __cv2.cvtColor(frame, __cv2.COLOR_BGR2GRAY)
        small = __cv2.resize(gray, (resize, resize), interpolation=__cv2.INTER_AREA)
        small = small.astype("float32")
        if acc is None:
            acc = small
        else:
            acc += small
        count += 1
    cap.release()
    if acc is None or count == 0:
        return None
    avg = acc / float(count)
    med = __np.median(avg)
    bits = (avg > med).astype("uint8").flatten()
    # Convertir bits a hex
    # Agrupar de 8 en 8
    if bits.size % 8 != 0:
        pad = 8 - (bits.size % 8)
        bits = __np.pad(bits, (0, pad), constant_values=0)
    byts = __np.packbits(bits)
    return byts.tobytes().hex()


print("Analizando duplicados exactos (MD5) y por contenido (fingerprint)...")
__records = []
for _, r in __tqdm(__src_manifest.iterrows(), total=len(__src_manifest)):
    vp = r["video_path"]
    lbl = r.get("label", None) if isinstance(r, dict) else r["label"]
    md5 = __compute_file_md5(vp)
    fp = __compute_video_fingerprint(vp, n_samples=8, resize=24)
    try:
        size_bytes = __os.path.getsize(vp)
    except Exception:
        size_bytes = None
    __records.append(
        {
            "video_path": vp,
            "label": lbl,
            "file_md5": md5,
            "fingerprint": fp,
            "size_bytes": size_bytes,
        }
    )

__dup_df = __pd.DataFrame.from_records(__records)

# Grupos por MD5 exacto
__groups_md5 = __dup_df.groupby("file_md5") if "file_md5" in __dup_df.columns else []
__dup_exact = [g for k, g in __groups_md5 if k and len(g) > 1]

# Grupos por fingerprint (idéntico)
__groups_fp = (
    __dup_df.groupby("fingerprint") if "fingerprint" in __dup_df.columns else []
)
__dup_fp = [g for k, g in __groups_fp if k and len(g) > 1]

# Directorio de salida
__dedup_dir = __os.path.join(OUTPUT_DIR, "dedup")
__os.makedirs(__dedup_dir, exist_ok=True)

# Guardar reportes
__exact_csv = __os.path.join(__dedup_dir, "duplicates_exact_md5.csv")
__content_csv = __os.path.join(__dedup_dir, "duplicates_content_fingerprint.csv")
if len(__dup_exact) > 0:
    __pd.concat(__dup_exact, ignore_index=True).to_csv(__exact_csv, index=False)
else:
    # Guardar CSV vacío con columnas
    __pd.DataFrame(columns=__dup_df.columns).to_csv(__exact_csv, index=False)

if len(__dup_fp) > 0:
    __pd.concat(__dup_fp, ignore_index=True).to_csv(__content_csv, index=False)
else:
    __pd.DataFrame(columns=__dup_df.columns).to_csv(__content_csv, index=False)

print(f"Reportes duplicados guardados en: {__dedup_dir}")
print(
    f" - Duplicados exactos (md5): {sum(len(g) for g in __dup_exact)} entradas en {len(__dup_exact)} grupos"
)
print(
    f" - Duplicados por contenido: {sum(len(g) for g in __dup_fp)} entradas en {len(__dup_fp)} grupos"
)

# Construir manifiesto deduplicado (prioriza MD5, luego fingerprint)
__keep_mask = __np.ones(len(__dup_df), dtype=bool)
# Marcar todos los duplicados excepto el primero en cada grupo
for k, g in __groups_md5:
    if not k or len(g) <= 1:
        continue
    idxs = list(g.index)
    for ix in idxs[1:]:
        __keep_mask[ix] = False

for k, g in __groups_fp:
    if not k or len(g) <= 1:
        continue
    idxs = [ix for ix in g.index if __keep_mask[ix]]
    if len(idxs) <= 1:
        continue
    for ix in idxs[1:]:
        __keep_mask[ix] = False

__dedup_manifest = __src_manifest.copy()
__dedup_manifest["__keep"] = __keep_mask
__dedup_manifest = (
    __dedup_manifest[__dedup_manifest["__keep"]]
    .drop(columns=["__keep"])
    .reset_index(drop=True)
)

__manifest_dedup_path = __os.path.join(OUTPUT_DIR, "video_manifest_dedup.csv")
__dedup_manifest.to_csv(__manifest_dedup_path, index=False)

print(f"Manifiesto deduplicado guardado en: {__manifest_dedup_path}")
print(
    f"Original: {len(__src_manifest)} | Sin duplicados: {len(__dedup_manifest)} | Removidos: {len(__src_manifest) - len(__dedup_manifest)}"
)


# Muestras de grupos más grandes
def __preview_groups(title, groups, max_groups=5):
    print(f"\n{title} (hasta {max_groups} grupos):")
    shown = 0
    for k, g in (
        __dup_df.groupby("file_md5")
        if title.startswith("MD5")
        else __dup_df.groupby("fingerprint")
    ):
        if not k or len(g) <= 1:
            continue
        print(f" - Grupo '{k[:16]}...' tamaño {len(g)}")
        for _, row in g.head(5).iterrows():
            print(f"    [{row.get('label','?')}] {row['video_path']}")
        shown += 1
        if shown >= max_groups:
            break


__preview_groups("MD5 duplicados", __dup_exact)
__preview_groups("Fingerprint duplicados", __dup_fp)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Paso 8.3. Conteo de clases después de eliminar duplicados
# #
# Esta celda calcula y muestra los conteos por clase usando el manifiesto deduplicado,
# compara contra el original, y guarda CSVs con los resultados.

# %% [code] {"jupyter":{"outputs_hidden":false}}
import os as ___os
import pandas as ___pd

# Cargar manifiesto original
___orig_df = globals().get("manifest_df", None)
if ___orig_df is None:
    if "train_manifest" in globals() and "val_manifest" in globals():
        try:
            ___orig_df = pd.concat([train_manifest, val_manifest], ignore_index=True)
            if "video_path" in ___orig_df.columns:
                ___orig_df = ___orig_df.drop_duplicates(subset=["video_path"])
        except Exception:
            ___orig_df = None

if ___orig_df is None or len(___orig_df) == 0:
    raise RuntimeError("No hay manifiesto original disponible para comparar.")

# Cargar manifiesto deduplicado desde disco
___dedup_path = ___os.path.join(OUTPUT_DIR, "video_manifest_dedup.csv")
if not ___os.path.exists(___dedup_path):
    raise RuntimeError(
        "No existe 'video_manifest_dedup.csv'. Ejecuta la celda de deduplicación (Paso 8.2)."
    )
___dedup_df = ___pd.read_csv(___dedup_path)

# Asegurar columnas mínimas
for _col in ["label", "video_path"]:
    if _col not in ___dedup_df.columns or _col not in ___orig_df.columns:
        raise RuntimeError(f"Falta la columna requerida '{_col}' en los manifiestos.")

# Conteos por clase
___counts_orig = ___orig_df.groupby("label").size().rename("orig_count").reset_index()
___counts_dedup = (
    ___dedup_df.groupby("label").size().rename("dedup_count").reset_index()
)

# Merge y deltas
___counts_merged = ___counts_orig.merge(
    ___counts_dedup, on="label", how="outer"
).fillna(0)
___counts_merged["orig_count"] = ___counts_merged["orig_count"].astype(int)
___counts_merged["dedup_count"] = ___counts_merged["dedup_count"].astype(int)
___counts_merged["delta"] = (
    ___counts_merged["dedup_count"] - ___counts_merged["orig_count"]
)

# Resumen global
___n_videos_orig = int(len(___orig_df))
___n_videos_dedup = int(len(___dedup_df))
___n_classes_orig = int(___counts_orig.shape[0])
___n_classes_dedup = int(___counts_dedup.shape[0])

print(
    f"Videos -> original: {___n_videos_orig} | deduplicado: {___n_videos_dedup} | removidos: {___n_videos_orig - ___n_videos_dedup}"
)
print(f"Clases  -> original: {___n_classes_orig} | deduplicado: {___n_classes_dedup}")

# Clases con mínimo conteo (post-dedup)
___label_counts_dedup = ___counts_dedup.set_index("label")["dedup_count"].sort_values()
___min_count_dedup = (
    int(___label_counts_dedup.min()) if len(___label_counts_dedup) > 0 else 0
)
___labels_min_dedup = ___label_counts_dedup[
    ___label_counts_dedup == ___min_count_dedup
].index.tolist()
print(f"\nConteo mínimo por clase (post-dedup): {___min_count_dedup}")
print(
    f"Cantidad de clases con {___min_count_dedup} videos (post-dedup): {len(___labels_min_dedup)}"
)
print(
    "Ejemplos (hasta 50):",
    ", ".join(___labels_min_dedup[:50])
    + (" ..." if len(___labels_min_dedup) > 50 else ""),
)

for __k in [2, 3, 4]:
    __nk = int((___label_counts_dedup == __k).sum())
    print(f"Clases con exactamente {__k} videos (post-dedup): {__nk}")
    if __nk > 0:
        __labels_k = ___label_counts_dedup[___label_counts_dedup == __k].index.tolist()
        print(
            " - Ejemplos (hasta 50):",
            ", ".join(__labels_k[:50]) + (" ..." if __nk > 50 else ""),
        )

# Top clases con mayor reducción
___reduced = ___counts_merged.sort_values("delta").head(10)
print("\nTop clases con mayor reducción de videos (delta más negativo):")
print(___reduced[["label", "orig_count", "dedup_count", "delta"]])

# Guardar CSVs
___eval_dir = ___os.path.join(OUTPUT_DIR, "eval")
___os.makedirs(___eval_dir, exist_ok=True)
___counts_orig_path = ___os.path.join(___eval_dir, "label_counts_original.csv")
___counts_dedup_path = ___os.path.join(___eval_dir, "label_counts_dedup.csv")
___counts_delta_path = ___os.path.join(___eval_dir, "label_counts_delta.csv")
___counts_orig.to_csv(___counts_orig_path, index=False)
___counts_dedup.to_csv(___counts_dedup_path, index=False)
___counts_merged.to_csv(___counts_delta_path, index=False)
print(
    f"Guardado: {___counts_orig_path}\n         {___counts_dedup_path}\n         {___counts_delta_path}"
)

___eval_dir = ___os.path.join(OUTPUT_DIR, "eval")
___os.makedirs(___eval_dir, exist_ok=True)
___counts_orig_path = ___os.path.join(___eval_dir, "label_counts_original.csv")
___counts_dedup_path = ___os.path.join(___eval_dir, "label_counts_dedup.csv")
___counts_delta_path = ___os.path.join(___eval_dir, "label_counts_delta.csv")
___counts_orig.to_csv(___counts_orig_path, index=False)
___counts_dedup.to_csv(___counts_dedup_path, index=False)
___counts_merged.to_csv(___counts_delta_path, index=False)
print(
    f"Guardado: {___counts_orig_path}\n         {___counts_dedup_path}\n         {___counts_delta_path}"
)


def sanity_check_video_open(manifest_df, max_check=10):
    """Chequeo rápido de apertura de videos con OpenCV en una muestra."""
    try:
        sample = manifest_df.head(max_check)
        total = len(sample)
        ok = 0
        bad = []
        for vp in sample["video_path"].tolist():
            cap = cv2.VideoCapture(vp)
            opened = cap.isOpened()
            cap.release()
            if opened:
                ok += 1
            else:
                bad.append(vp)
        print(
            f"Sanity check OpenCV: {ok}/{total} videos abren correctamente en la muestra."
        )
        if ok == 0 and total > 0:
            print(
                "⚠️ Ningún video de la muestra se pudo abrir. Verifica la ruta de datos añadida en Kaggle -> Add data."
            )
    except Exception as exc:
        if DEBUG_VERBOSE:
            print(f"Sanity check falló: {exc}")
