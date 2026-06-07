"""
==================================================================
 preparar_clase_otras.py — Construye la clase negativa "Otras"
==================================================================

PROBLEMA QUE RESUELVE:
  El clasificador softmax SIEMPRE elige una de las 4 clases conocidas,
  incluso para atún, salmón, personas o objetos aleatorios.
  La solución es entrenar con una 5ª clase "Otras" que agrupe:
    a) Otros peces que NO deben identificarse (salmón, atún, carpa...)
    b) Objetos que definitivamente no son pescado (validación adicional)

FUENTES PARA LA CLASE "Otras":
  1. FishImgDataset ya descargado — tiene 30 especies distintas
  2. dataset_salmon ya existente
  3. Imágenes negativas (fondos, platos vacíos, etc.) — OPCIONAL

INSTRUCCIONES:
  1. Ejecutar este script (construye dataset_otras/)
  2. Volver a ejecutar train_fish_classifier.py (detestará el cambio automáticamente)

USO:
  python preparar_clase_otras.py
  python preparar_clase_otras.py --max_por_fuente 300 --destino dataset_otras
"""

import os
import sys
import shutil
import random
import argparse
from pathlib import Path

# =================================================================
# CONFIGURACIÓN
# =================================================================
SEED = 42
random.seed(SEED)

# Fuente 1: FishImgDataset (excluir clases que pueden confundirse con
# las 4 objetivo — Tilapia ya está en train, se excluye)
FISHIMG_BASE = Path("FishImgDataset/train")
FISHIMG_EXCLUDE = {"Tilapia"}   # estas ya son clases objetivo o muy similares

# Fuente 2: dataset_salmon existente
SALMON_DIR = Path("dataset_salmon")

# Destino
DEFAULT_DEST = Path("dataset_otras")
MAX_POR_FUENTE_DEFAULT = 400    # imágenes por fuente de FishImgDataset

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# =================================================================
# LÓGICA
# =================================================================

def collect_images(folder: Path):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONES
    )

def copiar_muestra(fuente: Path, destino: Path, n: int, prefijo: str):
    imgs = collect_images(fuente)
    muestra = random.sample(imgs, min(n, len(imgs)))
    for i, src in enumerate(muestra):
        dst = destino / f"{prefijo}_{i:05d}{src.suffix.lower()}"
        shutil.copy2(src, dst)
    return len(muestra)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_por_fuente", type=int, default=MAX_POR_FUENTE_DEFAULT,
                        help="Máximo de imágenes a tomar de cada clase de FishImgDataset")
    parser.add_argument("--destino", default=str(DEFAULT_DEST),
                        help="Carpeta de destino para la clase Otras")
    args = parser.parse_args()

    destino = Path(args.destino)
    destino.mkdir(exist_ok=True)

    total = 0
    fuentes_usadas = []

    # ── Fuente 1: FishImgDataset ──────────────────────────────────
    if FISHIMG_BASE.exists():
        clases = [
            d for d in FISHIMG_BASE.iterdir()
            if d.is_dir() and d.name not in FISHIMG_EXCLUDE
        ]
        print(f"\n[FISHIMG] {len(clases)} clases disponibles en {FISHIMG_BASE}")
        for cls_dir in clases:
            n = copiar_muestra(cls_dir, destino, args.max_por_fuente,
                               prefijo=cls_dir.name.replace(" ", "_").lower())
            print(f"  {cls_dir.name:<30} → {n} imágenes")
            total += n
            fuentes_usadas.append(cls_dir.name)
    else:
        print(f"[SKIP] FishImgDataset no encontrado en {FISHIMG_BASE}")

    # ── Fuente 2: dataset_salmon ──────────────────────────────────
    if SALMON_DIR.exists():
        n = copiar_muestra(SALMON_DIR, destino, 9999, prefijo="salmon")
        print(f"\n[SALMON] dataset_salmon → {n} imágenes")
        total += n
    else:
        print(f"[SKIP] {SALMON_DIR} no encontrado")

    print(f"\n{'='*60}")
    print(f"  Clase 'Otras' construida: {total} imágenes en {destino}/")
    print(f"{'='*60}")

    if total == 0:
        print("\n❌ No se encontraron imágenes. Revisa las rutas en el script.")
        return

    # ── Instrucciones siguientes ──────────────────────────────────
    print("""
SIGUIENTE PASO:
  Agrega "Otras" a DATA_DIRS en train_fish_classifier.py:

    DATA_DIRS = {
        "Huachinango": "dataset_huachinango",
        "Robalo":      "dataset_robalo",
        "Sierra":      "dataset_sierra",
        "Tilapia":     "dataset_tilapia",
        "Otras":       "dataset_otras",       # <-- NUEVO
    }

  Esto crea un clasificador de 5 clases. Cuando el modelo prediga
  "Otras" con alta confianza, la app lo trata como UNKNOWN.
  Cuando el modelo prediga Huachinango/Robalo/Sierra/Tilapia con
  confianza >= 75%, muestra el resultado.

  También actualiza class_names.txt en la app con:
    Huachinango
    Otras
    Robalo
    Sierra
    Tilapia
  (el script lo genera automáticamente en orden alfabético)
""")

if __name__ == "__main__":
    main()
