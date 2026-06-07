"""
==================================================================
 Fish Classifier v3 - EfficientNetV2B0 a 320x320 (MULTI-OUTPUT)
 Trabajo Terminal - ESCOM
==================================================================

CAMBIOS RESPECTO A v2:
  * NUEVA CLASE "Otras" (dataset_otras: salmon, atun, etc).
    Total: 5 clases en orden alfabetico:
      Huachinango / Otras / Robalo / Sierra / Tilapia
  * Modelo MULTI-OUTPUT:
       - species : softmax 5 clases (especie)
       - edible  : softmax 2 clases (comestible / NO comestible)
    La etiqueta "edible" se deriva de malos.txt:
       - Si el nombre del archivo aparece en malos.txt --> NO comestible
       - En caso contrario                            --> comestible
    Lineas en blanco y espacios en malos.txt se IGNORAN.
  * EXPANSION del dataset_otras: como contiene MUY pocas imagenes
    (200 vs ~2000 de las otras clases), se generan augmentaciones
    persistentes (rotaciones, flips, brillo, contraste, recortes,
    ruido gaussiano, mascaras / cutout, blur, color-jitter) hasta
    llegar a TARGET_OTRAS_COUNT, balanceando el dataset.
  * CALLBACK DE PROGRESO EN VIVO: tras cada epoca se actualiza
    training_curves.png en disco con accuracy/loss de ambas cabezas.
  * Copia automatica de fish_classifier_float16.tflite y
    class_names.txt al directorio de assets de la app Kotlin.

    pip install tensorflow>=2.13 scikit-learn matplotlib seaborn pillow
"""

import os
import io
import json
import shutil
import random
import math
import numpy as np
import tensorflow as tf
import matplotlib
# -----------------------------------------------------------------
#  Backend matplotlib: ventanas en VIVO en pantalla vs solo PNG
# -----------------------------------------------------------------
# LIVE_DISPLAY=True intentara abrir ventanas interactivas (TkAgg /
# Qt5Agg / QtAgg) que se redibujan despues de cada epoca. Esto sirve
# para GRABAR VIDEO de la fase de entrenamiento y mostrar al sinodal
# la evolucion de:
#   - curvas de accuracy / loss / learning rate
#   - histogramas de pesos
#   - drift (||W_t - W_(t-1)||_2) por capa por epoca  -> evidencia
#     directa de que capas permanecen congeladas (transfer learning)
#     vs cuales se estan actualizando.
#
# Si no hay backend GUI disponible (entrenamiento en servidor sin
# display), se cae automaticamente a "Agg" y todo se guarda como PNG.
LIVE_DISPLAY = True
_backend_chosen = None
if LIVE_DISPLAY:
    for _be in ("TkAgg", "Qt5Agg", "QtAgg", "Qt4Agg"):
        try:
            matplotlib.use(_be, force=True)
            _backend_chosen = _be
            break
        except Exception:
            continue
if _backend_chosen is None:
    matplotlib.use("Agg")
    LIVE_DISPLAY = False
    print("[MPL] Backend GUI no disponible -> Agg (solo PNG).")
else:
    print(f"[MPL] Backend interactivo: {_backend_chosen} (ventanas en vivo).")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from collections import Counter
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# =================================================================
# 0. CONFIGURACION
# =================================================================
SEED          = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

# Carpetas fuente (estructura plana, las imagenes estan dentro)
DATA_DIRS = {
    "Huachinango": "dataset_huachinango",
    "Otras":       "dataset_otras",      # clase rechazo
    "Robalo":      "dataset_robalo",
    "Sierra":      "dataset_sierra",
    "Tilapia":     "dataset_tilapia",
}
CLASSES     = sorted(DATA_DIRS.keys())          # ['Huachinango','Otras','Robalo','Sierra','Tilapia']
NUM_CLASSES = len(CLASSES)
OTRAS_IDX   = CLASSES.index("Otras")

# Cabeza binaria comestible / no-comestible
EDIBLE_CLASSES = ["NoComestible", "Comestible"]   # idx 0 = malo, idx 1 = bueno
NUM_EDIBLE     = len(EDIBLE_CLASSES)

# Archivo con los nombres de imagenes NO comestibles
MALOS_FILE  = Path("malos.txt")

# Resolucion
IMG_SIZE    = (320, 320)
BATCH_SIZE  = 24    # con 6 GB VRAM (RTX 4050) + FP16 cabe; bajar a 16 si OOM

# ---------- GPU / aceleracion ----------
REQUIRE_GPU = True     # aborta el script si no hay GPU CUDA
USE_XLA     = False    # XLA desactivado: cudatoolkit de conda-forge NO trae
                       # libdevice.10.bc -> error "libdevice not found".
                       # FP16+GPU ya da el grueso del speedup; XLA aporta ~15% extra.
                       # Para habilitarlo: instala cuda-nvcc y exporta XLA_FLAGS.
USE_MIXED_PRECISION = True   # FP16 forward/backward; FP32 pesos

EPOCHS_HEAD = 10
EPOCHS_FINE = 30
LR_HEAD     = 1e-3
LR_FINE     = 1e-5
FINE_TUNE_LAYERS = 60

VAL_SPLIT   = 0.10
TEST_SPLIT  = 0.10
SHUFFLE_BUF = 2048
AUTOTUNE    = tf.data.AUTOTUNE
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Cross Validation
USE_KFOLD   = False
N_FOLDS     = 5

# ---------- EXPANSION dataset_otras ----------
# La clase "Otras" empieza con ~200 imagenes; las otras tienen ~2000.
# Se generan augmentaciones persistentes hasta llegar a este numero:
TARGET_OTRAS_COUNT = 1800
AUG_PREFIX         = "aug_"           # prefijo de archivos sinteticos generados
SKIP_AUG_IF_ENOUGH = True             # si ya hay >= TARGET, no regenerar

# ---------- App Kotlin (destino del modelo final) ----------
KOTLIN_APP_ASSETS = Path(
    r"C:\Users\jebed\AndroidStudioProjects\TrabajoTerminal\app\src\main\assets"
)
# Permite override por variable de entorno (CI/otras maquinas)
_env_assets = os.environ.get("KOTLIN_APP_ASSETS_DIR")
if _env_assets:
    KOTLIN_APP_ASSETS = Path(_env_assets)

# Salidas
OUT_DIR        = Path(".")
BEST_MODEL_H5  = OUT_DIR / "best_model.keras"   # formato nativo Keras (recomendado)
FEATURE_MODEL  = OUT_DIR / "feature_extractor.keras"
TFLITE_FP32    = OUT_DIR / "fish_classifier.tflite"
TFLITE_FP16    = OUT_DIR / "fish_classifier_float16.tflite"
CLASSES_TXT    = OUT_DIR / "class_names.txt"
EDIBLE_TXT     = OUT_DIR / "edible_names.txt"
CURVES_PNG     = OUT_DIR / "training_curves.png"
LIVE_PNG       = OUT_DIR / "training_curves_live.png"
CM_PNG         = OUT_DIR / "confusion_matrix.png"
CM_EDIBLE_PNG  = OUT_DIR / "confusion_matrix_edible.png"
HISTORY_JSON   = OUT_DIR / "training_history.json"

# Visualizaciones de la arquitectura (se generan ANTES del entrenamiento)
ARCH_PNG_TOP   = OUT_DIR / "arquitectura_top.png"       # vista alto-nivel (backbone como bloque)
ARCH_PNG_FULL  = OUT_DIR / "arquitectura_completa.png"  # expand_nested=True (todas las capas)
ARCH_PNG_CUSTOM= OUT_DIR / "arquitectura_diagrama.png"  # diagrama matplotlib custom (fallback)
ARCH_SUMMARY   = OUT_DIR / "model_summary.txt"          # model.summary() en texto
LAYER_TABLE_PNG= OUT_DIR / "tabla_capas.png"            # tabla visual con stats por capa
LR_PNG         = OUT_DIR / "learning_rate.png"          # LR a lo largo del entrenamiento
WEIGHTS_PNG    = OUT_DIR / "weights_live.png"           # snapshot de la ventana de pesos
DRIFT_PNG      = OUT_DIR / "weights_drift_heatmap.png"  # heatmap drift por capa x epoca (reporte)

# ---------- Grabacion de video de entrenamiento ----------
# Guarda un PNG numerado por epoca en frames/ para convertir a video con ffmpeg:
#   ffmpeg -framerate 4 -i frames/curves_%04d.png -c:v libx264 -pix_fmt yuv420p training.mp4
RECORD_FRAMES = True
FRAMES_DIR    = OUT_DIR / "frames"

# Renderiza las ventanas matplotlib solo cada N epocas (reduce carga de CPU).
# Con RENDER_EVERY=2 la PC trabaja ~50 % menos en visualizaciones.
RENDER_EVERY  = 2

# =================================================================
# 1. GPU + Mixed Precision + XLA
# =================================================================
def _print_gpu_install_help():
    """Imprime instrucciones para habilitar GPU si no se detecto."""
    print("\n" + "=" * 78)
    print("  COMO HABILITAR LA GPU EN WINDOWS (RTX 4050)")
    print("=" * 78)
    print("  TF a partir de 2.11 NO soporta GPU nativo en Windows.")
    print("  Opciones:")
    print()
    print("  OPCION A (recomendado, Windows nativo, TF 2.10):")
    print("    conda create -n TT_gpu python=3.10 -y")
    print("    conda activate TT_gpu")
    print("    conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0 -y")
    print("    pip install \"tensorflow<2.11\" scikit-learn matplotlib seaborn pillow pydot")
    print("    # Verifica con:")
    print("    python -c \"import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))\"")
    print()
    print("  OPCION B (futuro-proof, WSL2 + TF moderno):")
    print("    Instalar WSL2 Ubuntu, dentro:")
    print("    pip install tensorflow[and-cuda] scikit-learn matplotlib seaborn pillow pydot")
    print()
    print("  OPCION C (DirectML, lento, no recomendado):")
    print("    pip install tensorflow-cpu tensorflow-directml-plugin")
    print("=" * 78)

def setup_gpu():
    print(f"[TF ] version : {tf.__version__}")
    print(f"[TF ] CUDA built-in : {tf.test.is_built_with_cuda()}")

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("\n*** ATENCION: NO SE DETECTO GPU ***")
        print("    El entrenamiento sera EXTREMADAMENTE lento (CPU).")
        _print_gpu_install_help()
        if REQUIRE_GPU:
            raise SystemExit(
                "\n[FATAL] REQUIRE_GPU=True y no hay GPU detectada. "
                "Configura CUDA siguiendo las instrucciones de arriba, "
                "o pon REQUIRE_GPU=False en la cabecera del script para "
                "permitir entrenar en CPU."
            )
        return

    # GPU detectada: configurarla
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception as e:
            print(f"[GPU] set_memory_growth fallo: {e}")

    print(f"[GPU] {len(gpus)} dispositivo(s) detectado(s).")
    for i, g in enumerate(gpus):
        try:
            d = tf.config.experimental.get_device_details(g)
            name = d.get("device_name", "desconocido")
            cc   = d.get("compute_capability", None)
            cc_s = f"{cc[0]}.{cc[1]}" if cc else "?"
            print(f"[GPU]   [{i}] {name}  | compute_capability={cc_s}")
        except Exception:
            print(f"[GPU]   [{i}] {g.name}")

    # Mixed precision FP16 (Tensor Cores)
    if USE_MIXED_PRECISION:
        try:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            print("[GPU] Mixed precision FP16 activada (Tensor Cores).")
        except Exception as e:
            print(f"[GPU] Mixed precision no disponible: {e}")

    # XLA JIT compilation (fusiona ops, hasta +25% velocidad)
    if USE_XLA:
        try:
            tf.config.optimizer.set_jit(True)
            print("[GPU] XLA JIT compilation activada.")
        except Exception as e:
            print(f"[GPU] XLA no disponible: {e}")

setup_gpu()

# =================================================================
# 2. LECTURA DE malos.txt (peces NO comestibles)
# =================================================================
def load_malos_set(path: Path = MALOS_FILE):
    """
    Lee malos.txt y devuelve un set con nombres de archivo
    (en minusculas, sin path). Ignora lineas en blanco / espacios.
    """
    if not path.exists():
        print(f"[MALOS] {path} no existe. Se asumira que NO hay 'no comestibles'.")
        return set()
    s = set()
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:               # ignora vacias
                continue
            if line.startswith("#"):   # comentarios
                continue
            s.add(line.lower())
    print(f"[MALOS] {len(s)} imagenes marcadas como NO comestibles en {path}")
    return s

MALOS_SET = load_malos_set()

def edibility_label(filename: str) -> int:
    """0 = NO comestible (esta en malos.txt) | 1 = Comestible"""
    return 0 if Path(filename).name.lower() in MALOS_SET else 1

# =================================================================
# 3. EXPANSION (AUGMENTACION PERSISTENTE) DE dataset_otras
# =================================================================
def _pil_random_augment(img: Image.Image, rng: random.Random) -> Image.Image:
    """
    Aplica un combo aleatorio de transformaciones fuertes sobre una
    imagen PIL. Pensado para diversificar dataset_otras.
    """
    img = img.convert("RGB")

    # 1. Flip horizontal (50%)
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)

    # 2. Flip vertical (20%) — Otras no necesita conservar orientacion natural
    if rng.random() < 0.2:
        img = ImageOps.flip(img)

    # 3. Rotacion +-25
    angle = rng.uniform(-25, 25)
    img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))

    # 4. Recorte + resize (zoom in / out)
    if rng.random() < 0.7:
        W, H = img.size
        zoom = rng.uniform(0.75, 1.0)        # quedarse con 75-100%
        cw, ch = int(W * zoom), int(H * zoom)
        x0 = rng.randint(0, W - cw) if W > cw else 0
        y0 = rng.randint(0, H - ch) if H > ch else 0
        img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BILINEAR)

    # 5. Brillo / contraste / saturacion / color
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.65, 1.35))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.65, 1.35))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.55, 1.45))
    if rng.random() < 0.3:
        img = ImageEnhance.Sharpness(img).enhance(rng.uniform(0.5, 1.8))

    # 6. Blur gaussiano leve (20%)
    if rng.random() < 0.20:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.4)))

    # 7. Ruido gaussiano (40%)
    if rng.random() < 0.40:
        arr = np.array(img).astype(np.float32)
        noise = np.random.normal(0, rng.uniform(5, 18), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    # 8. Cutout / mascara rectangular (35%)
    if rng.random() < 0.35:
        arr = np.array(img)
        H, W = arr.shape[:2]
        n_holes = rng.randint(1, 3)
        for _ in range(n_holes):
            hh = rng.randint(int(H * 0.08), int(H * 0.25))
            ww = rng.randint(int(W * 0.08), int(W * 0.25))
            y0 = rng.randint(0, H - hh)
            x0 = rng.randint(0, W - ww)
            fill = rng.choice([0, 128, 255])
            arr[y0:y0+hh, x0:x0+ww] = fill
        img = Image.fromarray(arr)

    return img

def expand_otras_dataset(target=TARGET_OTRAS_COUNT, prefix=AUG_PREFIX):
    """
    Genera variantes augmentadas de las imagenes de dataset_otras
    hasta tener >= target archivos. Persistente en disco (idempotente).
    """
    src_dir = Path(DATA_DIRS["Otras"])
    if not src_dir.exists():
        print(f"[AUG-OTRAS] {src_dir} no existe. Skipping.")
        return

    all_files = [p for p in src_dir.iterdir()
                 if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    originals = [p for p in all_files if not p.name.startswith(prefix)]
    augs      = [p for p in all_files if p.name.startswith(prefix)]
    current   = len(all_files)
    print(f"[AUG-OTRAS] originales={len(originals)}  augmentadas={len(augs)}  total={current}  target={target}")

    if SKIP_AUG_IF_ENOUGH and current >= target:
        print("[AUG-OTRAS] Ya hay suficientes imagenes. Skipping generacion.")
        return

    if not originals:
        print("[AUG-OTRAS] ERROR: no hay imagenes originales en dataset_otras.")
        return

    needed = target - current
    print(f"[AUG-OTRAS] Generando {needed} variantes augmentadas...")
    rng = random.Random(SEED)

    # Empezamos la numeracion despues de la ultima existente
    existing_nums = []
    for p in augs:
        try:
            existing_nums.append(int(p.stem.split("_")[-1]))
        except ValueError:
            pass
    start_idx = (max(existing_nums) + 1) if existing_nums else 0

    pad = 6
    for i in range(needed):
        src = rng.choice(originals)
        try:
            with Image.open(src) as im:
                out = _pil_random_augment(im, rng)
        except Exception as e:
            print(f"  [WARN] no se pudo abrir {src}: {e}")
            continue
        idx = start_idx + i
        dst = src_dir / f"{prefix}{idx:0{pad}d}.jpg"
        try:
            out.save(dst, format="JPEG", quality=88)
        except Exception as e:
            print(f"  [WARN] no se pudo guardar {dst}: {e}")
            continue
        if (i + 1) % 200 == 0:
            print(f"  [{i+1}/{needed}] -> {dst.name}")

    final_total = sum(1 for _ in src_dir.iterdir()
                      if _.is_file() and _.suffix.lower() in SUPPORTED_EXTS)
    print(f"[AUG-OTRAS] Listo. dataset_otras tiene ahora {final_total} imagenes.")

print("\n[AUG-OTRAS] Verificando expansion del dataset 'Otras'...")
expand_otras_dataset()

# =================================================================
# 4. RECOLECCION DE PATHS Y ETIQUETAS (especie + comestibilidad)
# =================================================================
def collect_dataset():
    """
    Recorre dataset_<especie>/ y devuelve:
      paths   : np.ndarray[str]
      species : np.ndarray[int]   (0..NUM_CLASSES-1)
      edible  : np.ndarray[int]   (0=NO comestible, 1=comestible)
    """
    paths, species, edible = [], [], []
    for cls_idx, cls in enumerate(CLASSES):
        d = Path(DATA_DIRS[cls])
        if not d.exists():
            raise FileNotFoundError(f"Carpeta inexistente: {d}")
        n, n_malos = 0, 0
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                paths.append(str(p))
                species.append(cls_idx)
                e = edibility_label(p.name)
                edible.append(e)
                if e == 0:
                    n_malos += 1
                n += 1
        print(f"  [{cls_idx}] {cls:<14} -> {n:>5} imgs ({d})   (no-comestibles: {n_malos})")
    return (np.array(paths),
            np.array(species, dtype=np.int32),
            np.array(edible,  dtype=np.int32))

print("\n[DATA] Escaneando carpetas...")
all_paths, all_species, all_edible = collect_dataset()
print(f"[DATA] Total: {len(all_paths)} imagenes en {NUM_CLASSES} clases.")
print(f"[DATA] Comestibilidad global -> "
      f"comestibles={int((all_edible==1).sum())}  "
      f"no-comestibles={int((all_edible==0).sum())}\n")

# Class weights para la cabeza de especie (compensa Sierra y Otras)
cw_species = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=all_species,
)
SPECIES_WEIGHTS = {i: float(w) for i, w in enumerate(cw_species)}
print("[BALANCE] Class weights (species):")
for i, cls in enumerate(CLASSES):
    print(f"   {cls:<14} : {SPECIES_WEIGHTS[i]:.3f}  ({int((all_species==i).sum())} imgs)")

# Pesos por muestra para la cabeza de comestibilidad (compensa
# que hay muchas mas "comestibles" que "no comestibles").
cw_edible = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_EDIBLE),
    y=all_edible,
)
EDIBLE_WEIGHTS = {i: float(w) for i, w in enumerate(cw_edible)}
print("[BALANCE] Class weights (edible):")
for i, cls in enumerate(EDIBLE_CLASSES):
    print(f"   {cls:<14} : {EDIBLE_WEIGHTS[i]:.3f}  ({int((all_edible==i).sum())} imgs)")

# =================================================================
# 5. PIPELINE tf.data (multi-output)
# =================================================================
def decode_and_resize(path, sp, ed, sw):
    raw   = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMG_SIZE, method="bilinear", antialias=True)
    image = tf.cast(image, tf.float32)
    return image, sp, ed, sw

# Data augmentation conservadora (aplicada SOLO durante training)
data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(height_factor=(-0.10, 0.10),
                                   width_factor=(-0.10, 0.10)),
        tf.keras.layers.RandomBrightness(0.15),
        tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomTranslation(0.08, 0.08),
    ],
    name="augment_pipeline",
)

def _to_multi_output(image, sp, ed, sw):
    """Reempaqueta para entrenamiento multi-salida con sample_weights por cabeza."""
    # x, (y_species, y_edible), (sw_species, sw_edible)
    sw_species = sw                        # ya es class_weight de especie
    # sw_edible se calcula a partir del label de comestibilidad
    sw_edible  = tf.gather(
        tf.constant([EDIBLE_WEIGHTS[0], EDIBLE_WEIGHTS[1]], dtype=tf.float32),
        ed,
    )
    return image, {"species": sp, "edible": ed}, {"species": sw_species, "edible": sw_edible}

def make_dataset(paths, species, edible, training=False, batch_size=BATCH_SIZE):
    # sample_weight por especie (vector pre-calculado)
    sw_array = np.array([SPECIES_WEIGHTS[s] for s in species], dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, species, edible, sw_array))
    if training:
        ds = ds.shuffle(SHUFFLE_BUF, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_and_resize, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)
    if training:
        ds = ds.map(
            lambda x, sp, ed, sw: (data_augmentation(x, training=True), sp, ed, sw),
            num_parallel_calls=AUTOTUNE,
        )
    ds = ds.map(_to_multi_output, num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

# =================================================================
# 6. ARQUITECTURA (multi-output: species + edible)
# =================================================================
def build_model():
    """EfficientNetV2B0 + dos cabezas: species (5) y edible (2)."""
    base = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMG_SIZE, 3),
        include_preprocessing=True,
    )
    base.trainable = False

    inputs    = tf.keras.Input(shape=(*IMG_SIZE, 3), name="input_image")
    x         = base(inputs, training=False)
    x         = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x         = tf.keras.layers.Dropout(0.30, name="dropout_backbone")(x)
    features  = tf.keras.layers.Dense(256, activation="relu",
                                      name="feature_vector",
                                      dtype="float32")(x)

    # ---- Cabeza 1: ESPECIE ----
    sp        = tf.keras.layers.Dropout(0.25, name="dropout_species")(features)
    species_out = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax",
                                        name="species", dtype="float32")(sp)

    # ---- Cabeza 2: COMESTIBLE ----
    ed        = tf.keras.layers.Dropout(0.25, name="dropout_edible")(features)
    ed        = tf.keras.layers.Dense(64, activation="relu",
                                      name="edible_dense",
                                      dtype="float32")(ed)
    edible_out = tf.keras.layers.Dense(NUM_EDIBLE, activation="softmax",
                                       name="edible", dtype="float32")(ed)

    model = tf.keras.Model(inputs, [species_out, edible_out],
                           name="fish_classifier_v3")
    return model, base

# =================================================================
# 6b. VISUALIZACION DE LA ARQUITECTURA (antes de entrenar)
# =================================================================
def _draw_custom_architecture(model, save_path):
    """
    Diagrama matplotlib que NO requiere graphviz: muestra el grafo
    a alto-nivel con cajas, formas (shape) y tipo de cada capa.
    Util cuando plot_model() falla por falta de pydot/graphviz.
    """
    layers = []
    for layer in model.layers:
        try:
            shape = layer.output_shape
        except Exception:
            shape = None
        try:
            params = layer.count_params()
        except Exception:
            params = 0
        layers.append({
            "name":    layer.name,
            "kind":    layer.__class__.__name__,
            "shape":   shape,
            "params":  params,
        })

    n = len(layers)
    fig_h = max(8, 0.42 * n)
    fig, ax = plt.subplots(figsize=(13, fig_h))
    ax.set_xlim(0, 10); ax.set_ylim(0, n + 1); ax.axis("off")
    ax.set_title("Arquitectura del modelo (alto-nivel)", fontsize=15,
                 fontweight="bold", pad=12)

    palette = {
        "InputLayer":       "#dbeafe",
        "Functional":       "#fde68a",   # backbone EfficientNet
        "Model":            "#fde68a",
        "GlobalAveragePooling2D": "#bbf7d0",
        "Dense":            "#c4b5fd",
        "Dropout":          "#fbcfe8",
        "BatchNormalization": "#fcd34d",
        "Activation":       "#fdba74",
    }
    default_color = "#e5e7eb"

    for i, L in enumerate(layers):
        y = n - i
        color = palette.get(L["kind"], default_color)
        # Caja
        ax.add_patch(plt.Rectangle((0.4, y - 0.4), 9.2, 0.78,
                                   facecolor=color, edgecolor="#374151",
                                   linewidth=1.2))
        # Texto: nombre / tipo
        ax.text(0.55, y, f"{L['name']}  ({L['kind']})",
                fontsize=9.5, va="center", ha="left", fontweight="bold")
        # Texto: shape + params
        shape_str = str(L["shape"]) if L["shape"] else "?"
        ax.text(9.45, y, f"{shape_str}  |  {L['params']:,} params",
                fontsize=9, va="center", ha="right", color="#1f2937")
        # Flecha hacia abajo (excepto en la ultima)
        if i < n - 1:
            ax.annotate("", xy=(5, y - 0.45), xytext=(5, y - 0.05),
                        arrowprops=dict(arrowstyle="->", color="#374151",
                                        lw=1.2))

    # Leyenda
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    labels  = list(palette.keys())
    ax.legend(handles, labels, loc="lower center", ncol=4,
              bbox_to_anchor=(0.5, -0.04), fontsize=8, frameon=False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[ARCH] Diagrama custom: {save_path}")

def _draw_layer_stats_table(model, save_path):
    """Tabla visual con # de capas por tipo y conteo de parametros."""
    types = {}
    total_params = 0
    trainable = 0
    for layer in model.layers:
        t = layer.__class__.__name__
        try:
            p = layer.count_params()
        except Exception:
            p = 0
        types.setdefault(t, {"count": 0, "params": 0})
        types[t]["count"]  += 1
        types[t]["params"] += p
        total_params += p

    try:
        trainable = sum(tf.keras.backend.count_params(w)
                        for w in model.trainable_weights)
    except Exception:
        trainable = 0

    rows = sorted(types.items(), key=lambda kv: -kv[1]["params"])
    n = len(rows)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * n + 2.5)))
    ax.axis("off")
    ax.set_title("Composicion del modelo - capas y parametros",
                 fontsize=14, fontweight="bold")

    headers = ["Tipo de capa", "# instancias", "Parametros", "% del total"]
    data = []
    for t, info in rows:
        pct = (info["params"] / total_params * 100) if total_params else 0
        data.append([t, str(info["count"]), f"{info['params']:,}", f"{pct:.1f}%"])
    data.append(["", "", "", ""])
    data.append(["TOTAL", str(len(model.layers)),
                 f"{total_params:,}", "100.0%"])
    data.append(["Entrenables (actual)", "-",
                 f"{trainable:,}",
                 f"{(trainable/total_params*100 if total_params else 0):.1f}%"])

    table = ax.table(cellText=data, colLabels=headers,
                     loc="center", cellLoc="left",
                     colColours=["#1f2937"] * 4)
    for j in range(4):
        table[(0, j)].get_text().set_color("white")
        table[(0, j)].get_text().set_fontweight("bold")
    # Resaltar las dos ultimas filas (TOTAL y Entrenables)
    last = len(data)
    for j in range(4):
        table[(last, j)].set_facecolor("#fee2e2")
        table[(last - 1, j)].set_facecolor("#fef3c7")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[ARCH] Tabla de capas: {save_path}")

def visualize_architecture(model):
    """
    Genera tres salidas:
      1. model_summary.txt           - texto plano de model.summary()
      2. arquitectura_top.png        - plot_model con expand_nested=False
      3. arquitectura_completa.png   - plot_model con expand_nested=True
      4. arquitectura_diagrama.png   - fallback matplotlib (siempre se crea)
      5. tabla_capas.png             - resumen de capas por tipo
    """
    print("\n" + "=" * 78)
    print("  VISUALIZANDO ARQUITECTURA")
    print("=" * 78)

    # 1. summary en texto
    with open(ARCH_SUMMARY, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda s: f.write(s + "\n"), line_length=120)
    print(f"[ARCH] Resumen texto: {ARCH_SUMMARY}")

    # 2 y 3. plot_model (si hay graphviz/pydot)
    try:
        tf.keras.utils.plot_model(
            model, to_file=str(ARCH_PNG_TOP),
            show_shapes=True, show_layer_names=True,
            expand_nested=False, dpi=110, rankdir="TB",
        )
        print(f"[ARCH] Vista alto-nivel: {ARCH_PNG_TOP}")
    except Exception as e:
        print(f"[ARCH] plot_model(top) fallo ({e}). Usa graphviz+pydot para habilitar.")

    try:
        tf.keras.utils.plot_model(
            model, to_file=str(ARCH_PNG_FULL),
            show_shapes=True, show_layer_names=True,
            expand_nested=True, dpi=80, rankdir="TB",
        )
        print(f"[ARCH] Vista completa: {ARCH_PNG_FULL}")
    except Exception as e:
        print(f"[ARCH] plot_model(full) fallo ({e}).")

    # 4. Diagrama custom (siempre funciona)
    try:
        _draw_custom_architecture(model, ARCH_PNG_CUSTOM)
    except Exception as e:
        print(f"[ARCH] Diagrama custom fallo: {e}")

    # 5. Tabla de capas
    try:
        _draw_layer_stats_table(model, LAYER_TABLE_PNG)
    except Exception as e:
        print(f"[ARCH] Tabla de capas fallo: {e}")

    # Estadisticas en consola
    total = model.count_params()
    trainable = sum(tf.keras.backend.count_params(w)
                    for w in model.trainable_weights)
    non_trainable = total - trainable
    print(f"\n[ARCH] Total layers     : {len(model.layers)}")
    print(f"[ARCH] Total params     : {total:,}")
    print(f"[ARCH] Trainable params : {trainable:,}")
    print(f"[ARCH] Frozen params    : {non_trainable:,}")

# =================================================================
# 7. CALLBACK DE PROGRESO VISUAL EN VIVO
# =================================================================
class LivePlotCallback(tf.keras.callbacks.Callback):
    """
    Actualiza un PNG con curvas de entrenamiento despues de cada epoca.
    Incluye accuracy/loss de ambas cabezas (species + edible).
    Tambien imprime un resumen amistoso por consola.
    """
    def __init__(self, save_path=LIVE_PNG, history_json=HISTORY_JSON,
                 phase_split=None, display=None):
        super().__init__()
        self.save_path  = Path(save_path)
        self.history_json = Path(history_json)
        self.phase_split = phase_split
        # display=None -> hereda LIVE_DISPLAY global. Si es True, la
        # figura matplotlib se MANTIENE ABIERTA en pantalla entre epocas
        # (en lugar de cerrarse despues de guardar el PNG), permitiendo
        # grabar video del entrenamiento.
        self.display    = LIVE_DISPLAY if display is None else display
        self.fig        = None  # figura persistente (solo si display=True)
        self.logs_acc = {}      # key -> list of values across all epochs
        self._epoch_count = 0

    def on_train_begin(self, logs=None):
        # No reseteamos: queremos acumular entre fase head y fase fine-tune.
        pass

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        # Keras a veces incluye 'lr' en logs (via ReduceLROnPlateau) y a veces no.
        # Lo capturamos aparte para evitar duplicados:
        captured_lr = None
        try:
            captured_lr = float(tf.keras.backend.get_value(
                self.model.optimizer.learning_rate))
        except Exception:
            pass
        # Append todas las metricas de logs EXCEPTO 'lr' (lo guardamos manualmente)
        for k, v in logs.items():
            if k == "lr":
                continue
            self.logs_acc.setdefault(k, []).append(float(v))
        if captured_lr is not None:
            self.logs_acc.setdefault("lr", []).append(captured_lr)
        # Persistir snapshot json (util para reanudar / depurar)
        try:
            with open(self.history_json, "w") as f:
                json.dump(self.logs_acc, f, indent=2)
        except Exception:
            pass
        self._epoch_count += 1
        if self._epoch_count % RENDER_EVERY == 0 or self._epoch_count == 1:
            self._render(epoch + 1)
        self._print_pretty(epoch + 1, logs)

    def _print_pretty(self, epoch_num, logs):
        sp_acc  = logs.get("species_accuracy", float("nan"))
        sp_val  = logs.get("val_species_accuracy", float("nan"))
        ed_acc  = logs.get("edible_accuracy", float("nan"))
        ed_val  = logs.get("val_edible_accuracy", float("nan"))
        loss    = logs.get("loss", float("nan"))
        vloss   = logs.get("val_loss", float("nan"))
        bar_sp  = self._bar(sp_val)
        bar_ed  = self._bar(ed_val)
        print(
            f"  >>> EPOCA {epoch_num:>3} | "
            f"loss={loss:6.3f}/{vloss:<6.3f} | "
            f"species acc={sp_acc:.3f}/{sp_val:.3f} {bar_sp} | "
            f"edible acc={ed_acc:.3f}/{ed_val:.3f} {bar_ed}"
        )

    @staticmethod
    def _bar(v, width=20):
        if v is None or math.isnan(v):
            return "[?" + " " * (width - 1) + "]"
        v = max(0.0, min(1.0, v))
        filled = int(round(v * width))
        return "[" + "#" * filled + "." * (width - filled) + "]"

    def _render(self, epochs_done):
        h = self.logs_acc
        if not h:
            return
        # `ep` representa el rango global de epocas (usado para axvspan / axvline).
        # Si hay series con distinta longitud (por ejemplo, lr que pudo agregarse
        # mas tarde), tomamos la MAXIMA longitud disponible.
        max_len = max(len(v) for v in h.values()) if h else 0
        if max_len == 0:
            return
        ep = list(range(1, max_len + 1))

        # ---------- METRICAS RESUMEN ----------
        def _last(k):
            return h.get(k, [float("nan")])[-1]
        def _best(k, mode="max"):
            if k not in h or not h[k]: return float("nan")
            return max(h[k]) if mode == "max" else min(h[k])

        sp_val_now  = _last("val_species_accuracy")
        sp_val_best = _best("val_species_accuracy", "max")
        ed_val_now  = _last("val_edible_accuracy")
        ed_val_best = _best("val_edible_accuracy", "max")
        loss_now    = _last("val_loss")
        loss_best   = _best("val_loss", "min")

        # ---------- LAYOUT 3x2 (con KPI banner arriba) ----------
        # Si LIVE_DISPLAY=True reusamos la misma figura entre epocas para
        # que la ventana en pantalla se ACTUALICE (no se cree una nueva).
        if self.display:
            if self.fig is None:
                self.fig = plt.figure(figsize=(15, 11), num="Curvas en vivo")
                try:
                    self.fig.canvas.manager.set_window_title(
                        "Fish Classifier v3 - Curvas (en vivo)")
                except Exception:
                    pass
                plt.show(block=False)
            else:
                try:
                    self.fig.clear()
                except Exception:
                    try:
                        plt.close(self.fig)
                    except Exception:
                        pass
                    self.fig = plt.figure(figsize=(15, 11), num="Curvas en vivo")
                    try:
                        self.fig.canvas.manager.set_window_title(
                            "Fish Classifier v3 - Curvas (en vivo)")
                    except Exception:
                        pass
                    plt.show(block=False)
            fig = self.fig
        else:
            fig = plt.figure(figsize=(15, 11))
        fig.suptitle(
            f"Fish Classifier v3 - Entrenamiento en vivo  |  EPOCA {epochs_done}",
            fontsize=15, fontweight="bold",
        )

        # KPI banner: 3 cajas grandes con mejores valores actuales
        kpi_ax = fig.add_axes([0.05, 0.90, 0.90, 0.07])
        kpi_ax.axis("off")
        kpi_boxes = [
            ("ESPECIE val_acc",
             f"{sp_val_now:.3f}",
             f"mejor: {sp_val_best:.3f}", "#3b82f6"),
            ("COMESTIBLE val_acc",
             f"{ed_val_now:.3f}",
             f"mejor: {ed_val_best:.3f}", "#10b981"),
            ("LOSS val (total)",
             f"{loss_now:.4f}",
             f"min: {loss_best:.4f}",     "#ef4444"),
        ]
        for i, (lbl, val, sub, color) in enumerate(kpi_boxes):
            x0 = 0.02 + 0.33 * i
            kpi_ax.add_patch(plt.Rectangle((x0, 0), 0.30, 1.0,
                                           transform=kpi_ax.transAxes,
                                           facecolor=color, alpha=0.12,
                                           edgecolor=color, linewidth=1.5))
            kpi_ax.text(x0 + 0.15, 0.78, lbl, transform=kpi_ax.transAxes,
                        ha="center", va="center", fontsize=10,
                        fontweight="bold", color="#1f2937")
            kpi_ax.text(x0 + 0.15, 0.45, val, transform=kpi_ax.transAxes,
                        ha="center", va="center", fontsize=20,
                        fontweight="bold", color=color)
            kpi_ax.text(x0 + 0.15, 0.15, sub, transform=kpi_ax.transAxes,
                        ha="center", va="center", fontsize=9, color="#6b7280")

        # ---------- 6 PANELES (3 filas x 2 cols) ----------
        gs = fig.add_gridspec(3, 2, left=0.07, right=0.97,
                              top=0.86, bottom=0.05, hspace=0.45, wspace=0.20)
        axes = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(3)]

        def _plot(ax, keys, labels, title, ylim=None, percent=False,
                  yscale=None, annotate_best=None):
            colors = ["#2563eb", "#dc2626", "#059669", "#d97706"]
            best_marker_done = False
            for i, (k, lab) in enumerate(zip(keys, labels)):
                if k in h and h[k]:
                    # Robustez: usar el rango de epocas que coincide con la
                    # longitud de la serie (por si alguna serie es mas corta/larga)
                    series = h[k]
                    ep_local = list(range(1, len(series) + 1))
                    ax.plot(ep_local, series, lw=2.2, label=lab,
                            color=colors[i % len(colors)])
                    # Marca el ultimo punto
                    ax.scatter([ep_local[-1]], [series[-1]],
                               color=colors[i % len(colors)],
                               s=55, zorder=5, edgecolor="white", linewidth=1.5)
                    # Anotar mejor (solo en una serie)
                    if annotate_best == k and len(h[k]) > 1:
                        if annotate_best.endswith("loss"):
                            best_v = min(h[k]); best_e = h[k].index(best_v) + 1
                        else:
                            best_v = max(h[k]); best_e = h[k].index(best_v) + 1
                        if not best_marker_done:
                            ax.scatter([best_e], [best_v], marker="*",
                                       s=200, color="gold", zorder=6,
                                       edgecolor="#374151", linewidth=1)
                            ax.annotate(f"mejor: {best_v:.3f} (ep {best_e})",
                                        xy=(best_e, best_v),
                                        xytext=(8, 8), textcoords="offset points",
                                        fontsize=8, color="#374151",
                                        bbox=dict(boxstyle="round,pad=0.3",
                                                  facecolor="lemonchiffon",
                                                  alpha=0.9, edgecolor="goldenrod"))
                            best_marker_done = True
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoca", fontsize=9)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="best", framealpha=0.9)
            if ylim: ax.set_ylim(*ylim)
            if percent:
                ax.set_yticks(np.linspace(0, 1, 11))
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v*100:.0f}%"))
            if yscale:
                ax.set_yscale(yscale)
            if self.phase_split and len(ep) >= self.phase_split:
                ax.axvspan(self.phase_split + 0.5, max(ep) + 0.5,
                           color="orange", alpha=0.07)
                ax.axvline(self.phase_split + 0.5, ls="--", color="orange",
                           alpha=0.7, lw=1.3)
                ax.text(self.phase_split + 0.5, ax.get_ylim()[1],
                        " fine-tune ", fontsize=8, color="orange",
                        va="top", ha="left",
                        bbox=dict(facecolor="white", edgecolor="orange",
                                  boxstyle="round,pad=0.2", alpha=0.85))

        # Fila 1: especie (accuracy + loss)
        _plot(axes[0][0],
              ["species_accuracy", "val_species_accuracy"],
              ["Train", "Val"],
              "ESPECIE - Accuracy (Huachinango/Otras/Robalo/Sierra/Tilapia)",
              ylim=(0, 1.0), percent=True,
              annotate_best="val_species_accuracy")
        _plot(axes[0][1],
              ["species_loss", "val_species_loss"],
              ["Train", "Val"],
              "ESPECIE - Loss",
              annotate_best="val_species_loss")

        # Fila 2: comestible (accuracy + loss)
        _plot(axes[1][0],
              ["edible_accuracy", "val_edible_accuracy"],
              ["Train", "Val"],
              "COMESTIBLE - Accuracy",
              ylim=(0, 1.0), percent=True,
              annotate_best="val_edible_accuracy")
        _plot(axes[1][1],
              ["edible_loss", "val_edible_loss"],
              ["Train", "Val"],
              "COMESTIBLE - Loss",
              annotate_best="val_edible_loss")

        # Fila 3: loss total + learning rate
        _plot(axes[2][0],
              ["loss", "val_loss"],
              ["Train (sum)", "Val (sum)"],
              "LOSS TOTAL (species + 0.4 * edible)",
              annotate_best="val_loss")
        if "lr" in h:
            _plot(axes[2][1],
                  ["lr"], ["learning rate"],
                  "LEARNING RATE", yscale="log")
        else:
            axes[2][1].axis("off")
            axes[2][1].text(0.5, 0.5, "(learning rate no disponible)",
                            ha="center", va="center", fontsize=10,
                            color="#9ca3af", transform=axes[2][1].transAxes)

        try:
            fig.savefig(self.save_path, dpi=100, bbox_inches="tight",
                        facecolor="white")
        except Exception as e:
            print(f"  [LIVEPLOT] no se pudo guardar: {e}")
        if RECORD_FRAMES:
            try:
                FRAMES_DIR.mkdir(exist_ok=True)
                fig.savefig(FRAMES_DIR / f"curves_{epochs_done:04d}.png",
                            dpi=100, bbox_inches="tight", facecolor="white")
            except Exception:
                pass
        if self.display:
            # Refrescar ventana en pantalla sin bloquear el entrenamiento
            try:
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(0.01)
            except Exception:
                pass
        else:
            plt.close(fig)

# =================================================================
# 7b. CALLBACK DE PESOS EN VIVO  (histogramas + drift heatmap)
# =================================================================
class LiveWeightsCallback(tf.keras.callbacks.Callback):
    """
    Ventana matplotlib EN PANTALLA que muestra, despues de cada epoca,
    la evolucion de los pesos del modelo. Pensada para grabar VIDEO del
    entrenamiento y evidenciar al sinodal:
        - cuales capas estan CONGELADAS    (drift = 0  -> transfer learning)
        - cuales capas se ESTAN ACTUALIZANDO (drift > 0 -> cabezas)
        - como cambia la distribucion de pesos a lo largo de las epocas

    Cuatro paneles en una sola ventana (16 x 10 in):
      A) Histogramas de pesos de capas seleccionadas (overlay step, colormap
         viridis). Se redibujan cada epoca para ver el "ensanchamiento /
         desplazamiento" de la distribucion.
      B) MAPA DE CALOR DE DRIFT  (la NUEVA visualizacion propuesta):
            log(1 + || W_t - W_(t-1) ||_2)   por capa por epoca
         Las filas de capas congeladas se quedan NEGRAS (drift=0); las
         cabezas entrenables aparecen calientes desde la epoca 1 y se
         atenuan conforme la red converge.
      C) Trayectoria de la norma L2 de los pesos por capa
         (linea solida para entrenable, linea punteada para congelada).
         Permite ver de un vistazo cual capa se mueve.
      D) Lista de capas monitoreadas con su estado FROZEN / TRAINABLE,
         numero de parametros y drift de la ultima epoca, mas KPIs de
         params entrenables vs congelados.

    Tambien guarda dos PNGs en disco (WEIGHTS_PNG, DRIFT_PNG) para
    incluirlos en el reporte como evidencia objetiva.

    El callback NO altera la dinamica de entrenamiento: solo lee pesos
    al final de cada epoca (operacion O(#params) muy barata).
    """

    def __init__(self, save_weights=WEIGHTS_PNG, save_drift=DRIFT_PNG,
                 display=None, max_layers=10):
        super().__init__()
        self.save_weights = Path(save_weights)
        self.save_drift   = Path(save_drift)
        self.display      = LIVE_DISPLAY if display is None else display
        self.max_layers   = max_layers

        self.selected     = []   # list of (tag, layer_ref)
        self.prev_weights = {}   # layer.name -> [np.ndarray, ...]
        self.drift_hist   = {}   # layer.name -> [float] (L2 delta por epoca)
        self.norm_hist    = {}   # layer.name -> [float] (||W||_2 por epoca)
        self.fig          = None
        self._epoch_count = 0

    def _select_layers(self):
        """
        Devuelve hasta max_layers capas representativas:
          - 3 capas DENTRO del backbone (primera, intermedia, ultima) para
            mostrar VISUALMENTE que sus pesos no cambian en fase 1 (drift=0)
          - todas las capas de la cabeza (top-level) con pesos:
            feature_vector, edible_dense, species, edible
        """
        chosen = []

        # 1. Capas frozen representativas del backbone (Functional)
        for layer in self.model.layers:
            inner_layers = getattr(layer, "layers", None)
            if not inner_layers:
                continue
            inner_w = [l for l in inner_layers
                       if l.weights and len(l.get_weights()) > 0]
            if not inner_w:
                continue
            picks_idx = [0, len(inner_w) // 2, len(inner_w) - 1]
            seen = set()
            for idx in picks_idx:
                if idx in seen:
                    continue
                seen.add(idx)
                l = inner_w[idx]
                tag = "ENTRENABLE" if l.trainable else "CONGELADA"
                chosen.append((tag, l))

        # 2. Capas top-level con pesos (cabezas)
        for layer in self.model.layers:
            if getattr(layer, "layers", None):
                continue
            if not layer.weights:
                continue
            tag = "ENTRENABLE" if layer.trainable else "CONGELADA"
            chosen.append((tag, layer))

        return chosen[:self.max_layers]

    def on_train_begin(self, logs=None):
        # Reseleccionar al inicio de cada fase: en fase 2 (fine-tune) varias
        # capas del backbone pasan a ser entrenables.
        self.selected = self._select_layers()
        # Snapshot inicial de cada capa monitoreada
        for tag, layer in self.selected:
            try:
                self.prev_weights[layer.name] = [w.copy() for w in layer.get_weights()]
            except Exception:
                self.prev_weights[layer.name] = []
            self.drift_hist.setdefault(layer.name, [])
            self.norm_hist.setdefault(layer.name, [])

        if self.display:
            plt.ion()
            if self.fig is None:
                self.fig = plt.figure(figsize=(16, 10), num="Pesos en vivo")
                try:
                    self.fig.canvas.manager.set_window_title(
                        "Fish Classifier v3 - Pesos (en vivo)")
                except Exception:
                    pass
                plt.show(block=False)

    def on_epoch_end(self, epoch, logs=None):
        # Calcular drift L2 contra el snapshot anterior y norma actual
        for tag, layer in self.selected:
            try:
                ws = layer.get_weights()
            except Exception:
                ws = []
            prev = self.prev_weights.get(layer.name, [])

            delta_l2 = 0.0
            curr_l2  = 0.0
            if ws:
                if prev and len(prev) == len(ws):
                    for w_new, w_old in zip(ws, prev):
                        try:
                            delta_l2 += float(np.linalg.norm(w_new - w_old))
                        except Exception:
                            pass
                try:
                    curr_l2 = float(np.linalg.norm(ws[0]))
                except Exception:
                    curr_l2 = 0.0
                # Refrescar snapshot
                try:
                    self.prev_weights[layer.name] = [w.copy() for w in ws]
                except Exception:
                    pass

            self.drift_hist[layer.name].append(delta_l2)
            self.norm_hist[layer.name].append(curr_l2)

        self._epoch_count += 1
        if self._epoch_count % RENDER_EVERY == 0 or self._epoch_count == 1:
            self._render(epoch + 1)

    # ---------------------------- RENDER ----------------------------
    def _render(self, ep):
        if not self.selected:
            return

        # Figura: reusar si display=True, fresca si no
        if self.display:
            if self.fig is None:
                self.fig = plt.figure(figsize=(16, 10), num="Pesos en vivo")
                plt.show(block=False)
            else:
                try:
                    self.fig.clear()
                except Exception:
                    try:
                        plt.close(self.fig)
                    except Exception:
                        pass
                    self.fig = plt.figure(figsize=(16, 10), num="Pesos en vivo")
                    plt.show(block=False)
            fig = self.fig
        else:
            fig = plt.figure(figsize=(16, 10))

        fig.suptitle(
            f"Pesos del modelo - Evolucion en vivo  |  EPOCA {ep}",
            fontsize=14, fontweight="bold",
        )
        gs = fig.add_gridspec(2, 2, left=0.06, right=0.97,
                              top=0.92, bottom=0.07,
                              hspace=0.40, wspace=0.30)
        ax_hist  = fig.add_subplot(gs[0, 0])
        ax_drift = fig.add_subplot(gs[0, 1])
        ax_traj  = fig.add_subplot(gs[1, 0])
        ax_stat  = fig.add_subplot(gs[1, 1])

        colors = plt.cm.viridis(np.linspace(0, 1, max(1, len(self.selected))))

        # ---------------- PANEL A: histogramas ----------------
        for i, (tag, layer) in enumerate(self.selected):
            try:
                ws = layer.get_weights()
            except Exception:
                ws = []
            if not ws:
                continue
            w_flat = ws[0].ravel()
            # Submuestreo para capas grandes (mantiene render fluido)
            if w_flat.size > 50_000:
                idx = np.random.choice(w_flat.size, 50_000, replace=False)
                w_flat = w_flat[idx]
            short = layer.name if len(layer.name) <= 22 else layer.name[:20] + ".."
            label = f"[{tag[:4]}] {short}"
            ax_hist.hist(w_flat, bins=50, alpha=0.7, label=label,
                         color=colors[i], histtype="step", linewidth=1.6)
        ax_hist.set_title(f"Distribucion de pesos por capa  (ep {ep})",
                          fontsize=11, fontweight="bold")
        ax_hist.set_xlabel("Valor del peso")
        ax_hist.set_ylabel("Frecuencia")
        ax_hist.legend(fontsize=7, loc="upper right", framealpha=0.85)
        ax_hist.grid(alpha=0.3)

        # ---------------- PANEL B: drift heatmap ----------------
        layer_names = [l.name for _, l in self.selected]
        drift_matrix = np.array([self.drift_hist[ln] for ln in layer_names],
                                dtype=float)
        if drift_matrix.size:
            display_matrix = np.log1p(drift_matrix)
            im = ax_drift.imshow(display_matrix, aspect="auto", cmap="hot",
                                 interpolation="nearest")
            ax_drift.set_yticks(range(len(layer_names)))
            yticklabels = [
                f"[{tag[:4]}] {(l.name if len(l.name) <= 20 else l.name[:18]+'..')}"
                for tag, l in self.selected
            ]
            ax_drift.set_yticklabels(yticklabels, fontsize=7)
            ax_drift.set_xlabel("Epoca")
            if drift_matrix.shape[1] > 1:
                ax_drift.set_xticks(range(drift_matrix.shape[1]))
                ax_drift.set_xticklabels(range(1, drift_matrix.shape[1] + 1),
                                         fontsize=7)
            ax_drift.set_title(
                "DRIFT de pesos  log(1 + ||W_t - W_(t-1)||_2)\n"
                "filas oscuras = congeladas | filas claras = entrenandose",
                fontsize=10, fontweight="bold")
            try:
                cbar = fig.colorbar(im, ax=ax_drift, fraction=0.045, pad=0.02)
                cbar.ax.tick_params(labelsize=7)
            except Exception:
                pass
        else:
            ax_drift.axis("off")
            ax_drift.text(0.5, 0.5, "(esperando primera epoca...)",
                          ha="center", va="center", color="#9ca3af")

        # ---------------- PANEL C: trayectoria ||W||_2 ----------------
        for i, (tag, layer) in enumerate(self.selected):
            ys = self.norm_hist.get(layer.name, [])
            if not ys:
                continue
            xs = list(range(1, len(ys) + 1))
            lw = 2.4 if tag.startswith("ENTRENABLE") else 1.2
            ls = "-"  if tag.startswith("ENTRENABLE") else "--"
            short = layer.name if len(layer.name) <= 22 else layer.name[:20] + ".."
            ax_traj.plot(xs, ys, lw=lw, linestyle=ls, color=colors[i],
                         label=f"[{tag[:4]}] {short}")
        ax_traj.set_title("Trayectoria de ||W||_2 por capa\n"
                          "(solido = entrenable, punteado = congelada)",
                          fontsize=10, fontweight="bold")
        ax_traj.set_xlabel("Epoca")
        ax_traj.set_ylabel("Norma L2 de los pesos")
        ax_traj.grid(alpha=0.3)
        ax_traj.legend(fontsize=7, loc="best", framealpha=0.85)

        # ---------------- PANEL D: estado y KPIs ----------------
        ax_stat.axis("off")
        try:
            trainable = sum(int(tf.keras.backend.count_params(w))
                            for w in self.model.trainable_weights)
            total = int(self.model.count_params())
        except Exception:
            trainable, total = 0, 0
        frozen = total - trainable
        pct_t  = (trainable / total * 100.0) if total else 0.0

        ax_stat.text(0.5, 0.97, f"EPOCA {ep} - Estado de las capas",
                     ha="center", fontsize=12, fontweight="bold",
                     transform=ax_stat.transAxes)
        ax_stat.text(0.5, 0.89,
                     f"Total params: {total:,}    "
                     f"|    ENTRENABLES: {trainable:,} ({pct_t:.2f}%)    "
                     f"|    CONGELADOS: {frozen:,} ({100-pct_t:.2f}%)",
                     ha="center", fontsize=9, color="#1f2937",
                     transform=ax_stat.transAxes,
                     bbox=dict(facecolor="#f3f4f6", edgecolor="#9ca3af",
                               boxstyle="round,pad=0.4"))

        y_start = 0.80
        line_h  = 0.075
        for i, (tag, layer) in enumerate(self.selected):
            y = y_start - i * line_h
            if y < 0.02:
                break
            color = "#059669" if tag.startswith("ENTRENABLE") else "#6b7280"
            bg    = "#d1fae5" if tag.startswith("ENTRENABLE") else "#e5e7eb"
            try:
                params = int(layer.count_params())
            except Exception:
                params = 0
            last_drift = (self.drift_hist.get(layer.name) or [0.0])[-1]
            ax_stat.add_patch(plt.Rectangle((0.02, y - 0.028), 0.96, 0.058,
                                            transform=ax_stat.transAxes,
                                            facecolor=bg, edgecolor=color,
                                            linewidth=1.2))
            ax_stat.text(0.04, y, f"[{tag}]",
                         transform=ax_stat.transAxes,
                         fontsize=8, color=color,
                         fontweight="bold", va="center")
            short = layer.name if len(layer.name) <= 32 else layer.name[:30] + ".."
            ax_stat.text(0.22, y, short,
                         transform=ax_stat.transAxes,
                         fontsize=9, va="center")
            ax_stat.text(0.60, y, f"{params:,} params",
                         transform=ax_stat.transAxes,
                         fontsize=8, va="center", color="#374151")
            ax_stat.text(0.85, y, f"drift={last_drift:.2e}",
                         transform=ax_stat.transAxes,
                         fontsize=8, va="center", color=color,
                         fontweight="bold")

        # ---------------- Persistencia en disco (PNGs) ----------------
        try:
            fig.savefig(self.save_weights, dpi=100, bbox_inches="tight",
                        facecolor="white")
        except Exception:
            pass
        if RECORD_FRAMES:
            try:
                FRAMES_DIR.mkdir(exist_ok=True)
                fig.savefig(FRAMES_DIR / f"weights_{ep:04d}.png",
                            dpi=100, bbox_inches="tight", facecolor="white")
            except Exception:
                pass
        # Heatmap aislado mas grande (para incluir en el reporte)
        try:
            fig2, ax2 = plt.subplots(figsize=(11, 6))
            mat = np.array([self.drift_hist[ln] for ln in layer_names],
                           dtype=float)
            if mat.size:
                im2 = ax2.imshow(np.log1p(mat), aspect="auto", cmap="hot")
                ax2.set_yticks(range(len(layer_names)))
                ax2.set_yticklabels(
                    [f"[{tag[:4]}] {l.name[:26]}" for tag, l in self.selected],
                    fontsize=8)
                ax2.set_xlabel("Epoca")
                ax2.set_xticks(range(mat.shape[1]))
                ax2.set_xticklabels(range(1, mat.shape[1] + 1), fontsize=8)
                ax2.set_title(
                    "Heatmap de drift de pesos por capa por epoca\n"
                    "filas oscuras = capas congeladas (transfer learning)\n"
                    "filas claras  = capas entrenables, actualizandose",
                    fontsize=11, fontweight="bold")
                fig2.colorbar(im2, ax=ax2, label="log(1 + ||deltaW||_2)")
                fig2.tight_layout()
                fig2.savefig(self.save_drift, dpi=140, bbox_inches="tight",
                             facecolor="white")
            plt.close(fig2)
        except Exception as e:
            print(f"  [WEIGHTS] heatmap aislado fallo: {e}")

        # ---------------- Refresco de ventana ----------------
        if self.display:
            try:
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(0.01)
            except Exception:
                pass
        else:
            plt.close(fig)

# =================================================================
# 8. CALLBACKS estandar (checkpoint, ES, LR, TB)
# =================================================================
def make_callbacks(model_path, log_dir, live_cb, weights_cb=None):
    """
    Callbacks estandar del entrenamiento.

    live_cb    : LivePlotCallback        (curvas de loss/accuracy en pantalla)
    weights_cb : LiveWeightsCallback     (histogramas + drift heatmap en pantalla)

    Ambos callbacks SOLO leen estado del modelo (no alteran gradientes,
    no cambian la dinamica de entrenamiento). Existen para que el sinodal
    pueda observar EN VIVO el progreso durante la grabacion del video.

    TensorBoard sigue activo con histogram_freq=1 para conservar tambien
    histogramas oficiales (utiles para incluir en el reporte despues).
    """
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            save_best_only=True,
            monitor="val_species_accuracy",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_species_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1),
        live_cb,
    ]
    if weights_cb is not None:
        cbs.append(weights_cb)
    return cbs

# =================================================================
# 9. ENTRENAMIENTO POR FASES (multi-output)
# =================================================================
def train_one_split(X_train, y_sp_train, y_ed_train,
                    X_val,   y_sp_val,   y_ed_val,
                    fold_tag="single", model_path=BEST_MODEL_H5):
    train_ds = make_dataset(X_train, y_sp_train, y_ed_train, training=True)
    val_ds   = make_dataset(X_val,   y_sp_val,   y_ed_val,   training=False)

    model, base = build_model()
    if fold_tag == "single":
        model.summary(line_length=95)
        # Genera diagramas de arquitectura ANTES de empezar a entrenar
        visualize_architecture(model)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir   = f"logs/fish_{fold_tag}_{timestamp}"

    # Callbacks de visualizacion EN VIVO (ventanas matplotlib persistentes
    # cuando LIVE_DISPLAY=True). El primero muestra curvas accuracy/loss;
    # el segundo muestra histogramas de pesos + drift heatmap por capa.
    live_cb    = LivePlotCallback(phase_split=EPOCHS_HEAD)
    weights_cb = LiveWeightsCallback()
    cbs        = make_callbacks(model_path, log_dir, live_cb,
                                weights_cb=weights_cb)

    # FASE 1: head
    print("\n" + "=" * 78)
    print(f"  [{fold_tag}] FASE 1: head (base congelada)")
    print("=" * 78)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_HEAD),
        loss={
            "species": "sparse_categorical_crossentropy",
            "edible":  "sparse_categorical_crossentropy",
        },
        loss_weights={"species": 1.0, "edible": 0.4},
        metrics={
            "species": "accuracy",
            "edible":  "accuracy",
        },
        # weighted_metrics={} silencia el WARNING de Keras al recibir
        # sample_weight: indica que las metricas reportadas NO incluyen
        # ponderacion (queremos accuracy "puro" para interpretacion).
        weighted_metrics=[],
    )
    h1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        callbacks=cbs,
        verbose=1,
    )

    # FASE 2: fine-tune
    base.trainable = True
    cutoff = len(base.layers) - FINE_TUNE_LAYERS
    for i, layer in enumerate(base.layers):
        layer.trainable = (i >= cutoff)
    print(f"\n[FT] Desbloqueadas {FINE_TUNE_LAYERS} de {len(base.layers)} capas.")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_FINE),
        loss={
            "species": "sparse_categorical_crossentropy",
            "edible":  "sparse_categorical_crossentropy",
        },
        loss_weights={"species": 1.0, "edible": 0.4},
        metrics={
            "species": "accuracy",
            "edible":  "accuracy",
        },
        weighted_metrics=[],   # ver nota en fase 1
    )
    print("\n" + "=" * 78)
    print(f"  [{fold_tag}] FASE 2: fine-tuning (LR={LR_FINE})")
    print("=" * 78)
    h2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS_HEAD + EPOCHS_FINE,
        initial_epoch=len(h1.epoch),
        callbacks=cbs,
        verbose=1,
    )

    history = {k: h1.history.get(k, []) + h2.history.get(k, []) for k in
               set(h1.history) | set(h2.history)}
    return model, history

# =================================================================
# 10. CURVAS FINALES (PNG estatico)
# =================================================================
def plot_final_curves(history, phase_split, save_path=CURVES_PNG):
    if not history:
        return
    n = len(history.get("species_accuracy", []))
    if n == 0:
        return
    epochs = range(1, n + 1)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Fish Classifier v3 - Curvas de Entrenamiento",
                 fontsize=15, fontweight="bold")

    def _plot(ax, k_tr, k_va, title):
        if k_tr in history:
            ax.plot(epochs, history[k_tr], lw=2, label="Train")
        if k_va in history:
            ax.plot(epochs, history[k_va], lw=2, label="Val")
        ax.axvline(phase_split, ls="--", color="gray", alpha=0.7,
                   label=f"fine-tune (ep {phase_split})")
        ax.set_title(title)
        ax.set_xlabel("Epoca")
        ax.grid(alpha=0.3)
        ax.legend()

    _plot(axes[0, 0], "species_accuracy", "val_species_accuracy", "ESPECIE - Accuracy")
    _plot(axes[0, 1], "species_loss",     "val_species_loss",     "ESPECIE - Loss")
    _plot(axes[1, 0], "edible_accuracy",  "val_edible_accuracy",  "COMESTIBLE - Accuracy")
    _plot(axes[1, 1], "loss",             "val_loss",             "LOSS total")

    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {save_path}")

    # Ademas: grafico aparte del learning rate
    try:
        if HISTORY_JSON.exists():
            with open(HISTORY_JSON) as fjs:
                hist_full = json.load(fjs)
            if "lr" in hist_full and hist_full["lr"]:
                fig, ax = plt.subplots(figsize=(9, 4))
                ax.plot(range(1, len(hist_full["lr"]) + 1),
                        hist_full["lr"], lw=2, color="#7c3aed")
                ax.set_yscale("log")
                ax.set_title("Learning rate por epoca", fontsize=13, fontweight="bold")
                ax.set_xlabel("Epoca"); ax.grid(alpha=0.3)
                ax.axvline(phase_split, ls="--", color="orange", alpha=0.7,
                           label=f"fine-tune (ep {phase_split})")
                ax.legend()
                plt.tight_layout()
                plt.savefig(LR_PNG, dpi=140, bbox_inches="tight")
                plt.close()
                print(f"[PLOT] {LR_PNG}")
    except Exception as e:
        print(f"[PLOT] LR plot fallo: {e}")

# =================================================================
# 11. EVALUACION (test set)
# =================================================================
def evaluate_model(model, X_test, y_sp_test, y_ed_test):
    test_ds = make_dataset(X_test, y_sp_test, y_ed_test, training=False)
    print("\n" + "=" * 78)
    print("  EVALUACION EN TEST SET")
    print("=" * 78)
    results = model.evaluate(test_ds, verbose=1, return_dict=True)
    for k, v in results.items():
        print(f"  {k:>32} : {v:.4f}")

    preds = model.predict(test_ds, verbose=0)
    if isinstance(preds, list):
        y_sp_probs, y_ed_probs = preds
    else:
        y_sp_probs, y_ed_probs = preds["species"], preds["edible"]
    y_sp_pred = np.argmax(y_sp_probs, axis=1)
    y_ed_pred = np.argmax(y_ed_probs, axis=1)

    # Especie
    print("\n[REPORT - SPECIES]")
    print(classification_report(y_sp_test, y_sp_pred, target_names=CLASSES,
                                digits=4, zero_division=0))
    cm = confusion_matrix(y_sp_test, y_sp_pred)
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Matriz de Confusion - ESPECIE", fontsize=14, fontweight="bold")
    common = dict(annot=True, cmap="Blues",
                  xticklabels=CLASSES, yticklabels=CLASSES)
    sns.heatmap(cm,      fmt="d",   ax=ax1, **common); ax1.set_title("Conteos")
    sns.heatmap(cm_norm, fmt=".2%", ax=ax2, **common); ax2.set_title("Normalizada")
    for ax in (ax1, ax2):
        ax.set_ylabel("Real"); ax.set_xlabel("Predicho")
    plt.tight_layout()
    plt.savefig(CM_PNG, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {CM_PNG}")

    # Comestibilidad
    print("\n[REPORT - EDIBLE]")
    print(classification_report(y_ed_test, y_ed_pred, target_names=EDIBLE_CLASSES,
                                digits=4, zero_division=0))
    cm_e = confusion_matrix(y_ed_test, y_ed_pred, labels=[0, 1])
    cm_e_norm = cm_e.astype(float) / np.clip(cm_e.sum(axis=1, keepdims=True), 1, None)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Matriz de Confusion - COMESTIBILIDAD", fontsize=14, fontweight="bold")
    common_e = dict(annot=True, cmap="Greens",
                    xticklabels=EDIBLE_CLASSES, yticklabels=EDIBLE_CLASSES)
    sns.heatmap(cm_e,      fmt="d",   ax=ax1, **common_e); ax1.set_title("Conteos")
    sns.heatmap(cm_e_norm, fmt=".2%", ax=ax2, **common_e); ax2.set_title("Normalizada")
    for ax in (ax1, ax2):
        ax.set_ylabel("Real"); ax.set_xlabel("Predicho")
    plt.tight_layout()
    plt.savefig(CM_EDIBLE_PNG, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {CM_EDIBLE_PNG}")

    return results

# =================================================================
# 12. EXPORTACION TFLITE (FLOAT32 + FLOAT16)
# =================================================================
def export_tflite(model):
    """Exporta FP32 y FP16. Multi-output."""
    tf.keras.mixed_precision.set_global_policy("float32")

    fp32_model, _ = build_model()
    fp32_model.set_weights(model.get_weights())

    conv = tf.lite.TFLiteConverter.from_keras_model(fp32_model)
    conv.target_spec.supported_types = [tf.float32]
    TFLITE_FP32.write_bytes(conv.convert())
    sz1 = TFLITE_FP32.stat().st_size / (1024 ** 2)
    print(f"[TFLITE] FP32 -> {TFLITE_FP32}  ({sz1:.2f} MB)")

    conv2 = tf.lite.TFLiteConverter.from_keras_model(fp32_model)
    conv2.optimizations = [tf.lite.Optimize.DEFAULT]
    conv2.target_spec.supported_types = [tf.float16]
    TFLITE_FP16.write_bytes(conv2.convert())
    sz2 = TFLITE_FP16.stat().st_size / (1024 ** 2)
    print(f"[TFLITE] FP16 -> {TFLITE_FP16}  ({sz2:.2f} MB)")

    interp = tf.lite.Interpreter(model_path=str(TFLITE_FP16))
    interp.allocate_tensors()
    inps  = interp.get_input_details()
    outs  = interp.get_output_details()
    print(f"  Inputs:")
    for inp in inps:
        print(f"    {inp['name']:<30} shape={inp['shape']}  dtype={inp['dtype'].__name__}")
    print(f"  Outputs:")
    for out in outs:
        print(f"    {out['name']:<30} shape={out['shape']}  dtype={out['dtype'].__name__}")

# =================================================================
# 13. EXTRACTOR DE CARACTERISTICAS
# =================================================================
def save_feature_extractor(model):
    feat_layer = model.get_layer("feature_vector").output
    feat_model = tf.keras.Model(model.input, feat_layer,
                                name="fish_feature_extractor")
    feat_model.save(FEATURE_MODEL)
    print(f"[FEAT] Extractor 256-D guardado: {FEATURE_MODEL}")

# =================================================================
# 14. COPIA A LA APP KOTLIN
# =================================================================
def copy_to_kotlin_app():
    print("\n" + "=" * 78)
    print("  COPIA A APP KOTLIN")
    print("=" * 78)
    print(f"  Destino: {KOTLIN_APP_ASSETS}")

    if not KOTLIN_APP_ASSETS.exists():
        print(f"  [WARN] La ruta no existe. Intentando crearla...")
        try:
            KOTLIN_APP_ASSETS.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            print(f"  [SKIP] No se pudo crear: {e}")
            print(f"  [SKIP] Copia los archivos manualmente: "
                  f"{TFLITE_FP16}, {CLASSES_TXT}, {EDIBLE_TXT}")
            return

    items = [
        (TFLITE_FP16, "fish_classifier_float16.tflite"),
        (CLASSES_TXT, "class_names.txt"),
        (EDIBLE_TXT,  "edible_names.txt"),
    ]
    for src, name in items:
        if not Path(src).exists():
            print(f"  [SKIP] {src} no existe.")
            continue
        dst = KOTLIN_APP_ASSETS / name
        try:
            shutil.copy2(src, dst)
            print(f"  [OK] {src.name}  ->  {dst}")
        except Exception as e:
            print(f"  [ERR] No se pudo copiar {src.name}: {e}")

# =================================================================
# 15. PIPELINE PRINCIPAL
# =================================================================
def main():
    CLASSES_TXT.write_text("\n".join(CLASSES), encoding="utf-8")
    EDIBLE_TXT.write_text("\n".join(EDIBLE_CLASSES), encoding="utf-8")
    print(f"[OUT] {CLASSES_TXT}: {CLASSES}")
    print(f"[OUT] {EDIBLE_TXT}:  {EDIBLE_CLASSES}")

    X_tv, X_test, y_sp_tv, y_sp_test, y_ed_tv, y_ed_test = train_test_split(
        all_paths, all_species, all_edible,
        test_size=TEST_SPLIT, random_state=SEED, stratify=all_species,
    )
    val_rel = VAL_SPLIT / (1 - TEST_SPLIT)
    X_train, X_val, y_sp_train, y_sp_val, y_ed_train, y_ed_val = train_test_split(
        X_tv, y_sp_tv, y_ed_tv,
        test_size=val_rel, random_state=SEED, stratify=y_sp_tv,
    )
    print(f"\n[SPLIT] train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    model, history = train_one_split(
        X_train, y_sp_train, y_ed_train,
        X_val,   y_sp_val,   y_ed_val,
        fold_tag="single", model_path=BEST_MODEL_H5,
    )
    plot_final_curves(history, phase_split=EPOCHS_HEAD)

    best = tf.keras.models.load_model(BEST_MODEL_H5)
    results = evaluate_model(best, X_test, y_sp_test, y_ed_test)

    save_feature_extractor(best)
    export_tflite(best)
    copy_to_kotlin_app()

    print("\n" + "=" * 78)
    print("  RESUMEN FINAL")
    print("=" * 78)
    print(f"  Arquitectura       : EfficientNetV2B0 @ 320x320 (multi-output)")
    print(f"  Especies (5)       : {CLASSES}")
    print(f"  Comestibilidad (2) : {EDIBLE_CLASSES}")
    print(f"  Modelo Keras       : {BEST_MODEL_H5}")
    print(f"  TFLite FP32        : {TFLITE_FP32}")
    print(f"  TFLite FP16 (mov)  : {TFLITE_FP16}")
    print(f"  Extractor feats    : {FEATURE_MODEL}")
    print(f"  Curvas (final)     : {CURVES_PNG}")
    print(f"  Curvas (en vivo)   : {LIVE_PNG}")
    print(f"  Pesos (en vivo)    : {WEIGHTS_PNG}")
    print(f"  Drift heatmap      : {DRIFT_PNG}")
    print(f"  Matriz confusion   : {CM_PNG}")
    print(f"  Matriz comestible  : {CM_EDIBLE_PNG}")
    print(f"  Historial JSON     : {HISTORY_JSON}")
    print(f"  Arquitectura       : {ARCH_PNG_CUSTOM}, {ARCH_PNG_TOP}, {ARCH_PNG_FULL}")
    print(f"  Tabla de capas     : {LAYER_TABLE_PNG}")
    print(f"  Assets Kotlin      : {KOTLIN_APP_ASSETS}")
    for k, v in results.items():
        print(f"     {k:>30} : {v:.4f}")
    print("  Probar el modelo:  python prueba_modelo.py --imagen mi_pez.jpg")
    print("=" * 78)

if __name__ == "__main__":
    main()
