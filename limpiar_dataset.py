"""
==================================================================
 limpiar_dataset.py — Diagnóstico y limpieza del dataset
==================================================================

PROBLEMAS QUE DETECTA:
  1. Imágenes corruptas (no se pueden abrir)
  2. Imágenes muy pequeñas (<2 KB = thumbnails, íconos)
  3. Duplicados exactos (mismo hash MD5)
  4. Duplicados perceptuales (misma foto, diferente tamaño/compresión)
  5. Imágenes en escala de grises (el modelo espera RGB)
  6. Imágenes con dimensiones ridículas (<32×32 px)
  7. Imágenes sospechosamente alargadas (ratio > 5:1 = logos, banners)

USO:
  # Solo analizar, sin borrar nada:
  python limpiar_dataset.py

  # Borrar los archivos problemáticos detectados:
  python limpiar_dataset.py --borrar

  # Analizar un dataset específico:
  python limpiar_dataset.py --carpeta dataset_huachinango

REQUISITOS:
  pip install pillow imagehash tqdm
"""

import os
import sys
import hashlib
import argparse
import shutil
from pathlib import Path
from collections import defaultdict

try:
    from PIL import Image
except ImportError:
    sys.exit("ERROR: instala Pillow primero:  pip install pillow")

try:
    import imagehash
    _PHASH_OK = True
except ImportError:
    _PHASH_OK = False
    print("[WARN] imagehash no disponible — no se detectarán duplicados perceptuales.")
    print("       Instala con:  pip install imagehash")

try:
    from tqdm import tqdm
    _TQDM_OK = True
except ImportError:
    _TQDM_OK = False
    def tqdm(x, **kw): return x

# =================================================================
# CONFIGURACIÓN
# =================================================================
DATASETS = {
    "Huachinango": "dataset_huachinango",
    "Robalo":      "dataset_robalo",
    "Sierra":      "dataset_sierra",
    "Tilapia":     "dataset_tilapia",
}
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MIN_FILE_BYTES  = 2_000     # < 2 KB = sospechoso
MIN_DIM_PX      = 32        # < 32 px en cualquier lado = inútil
MAX_ASPECT      = 5.0       # ratio > 5:1 = banner/logo
PHASH_THRESHOLD = 8         # distancia Hamming para duplicado perceptual

# =================================================================
# HERRAMIENTAS
# =================================================================

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_images(folder: Path):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONES
    )


def analizar_clase(nombre: str, carpeta: Path, verbose: bool = True) -> dict:
    imgs = collect_images(carpeta)
    total = len(imgs)

    problemas = defaultdict(list)   # categoria → lista de paths
    md5_seen  = {}                  # hash → primera path
    phash_seen = {}                 # phash → primera path

    bar = tqdm(imgs, desc=nombre, unit="img") if _TQDM_OK else imgs

    for path in bar:
        # ── 1. Tamaño de archivo ─────────────────────────────────
        size = path.stat().st_size
        if size < MIN_FILE_BYTES:
            problemas["tiny_file"].append(path)
            continue  # no tiene sentido abrirla

        # ── 2. Integridad y apertura ─────────────────────────────
        try:
            img = Image.open(path)
            img.verify()            # detecta truncados
            img = Image.open(path)  # re-abrir tras verify
            img.load()
        except Exception as e:
            problemas["corrupta"].append(path)
            continue

        w, h = img.size

        # ── 3. Dimensiones mínimas ────────────────────────────────
        if w < MIN_DIM_PX or h < MIN_DIM_PX:
            problemas["muy_pequena"].append(path)
            continue

        # ── 4. Aspect ratio ridículo ──────────────────────────────
        ratio = max(w, h) / max(min(w, h), 1)
        if ratio > MAX_ASPECT:
            problemas["aspecto_raro"].append(path)

        # ── 5. Escala de grises ───────────────────────────────────
        if img.mode not in ("RGB", "RGBA"):
            problemas["no_rgb"].append(path)

        # ── 6. Duplicado exacto (MD5) ─────────────────────────────
        h_md5 = md5(path)
        if h_md5 in md5_seen:
            problemas["duplicado_exacto"].append(path)
            continue
        md5_seen[h_md5] = path

        # ── 7. Duplicado perceptual (pHash) ───────────────────────
        if _PHASH_OK:
            try:
                ph = imagehash.phash(img)
                for prev_ph, prev_path in phash_seen.items():
                    if (ph - prev_ph) <= PHASH_THRESHOLD:
                        problemas["duplicado_perceptual"].append(path)
                        break
                else:
                    phash_seen[ph] = path
            except Exception:
                pass

    return {"total": total, "problemas": problemas}


def imprimir_reporte(nombre: str, resultado: dict):
    total = resultado["total"]
    probs = resultado["problemas"]
    n_malos = sum(len(v) for v in probs.values())

    print(f"\n{'='*60}")
    print(f"  {nombre.upper()}  ({total} imágenes)")
    print(f"{'='*60}")
    if not n_malos:
        print("  ✅ Sin problemas detectados")
        return

    categorias = {
        "corrupta":            "❌ Corruptas / truncadas",
        "tiny_file":           "⚠️  Archivo < 2 KB (thumbnail/ícono)",
        "muy_pequena":         "⚠️  Dimensión < 32 px",
        "aspecto_raro":        "⚠️  Ratio > 5:1 (banner/logo)",
        "no_rgb":              "⚠️  No es RGB (escala de grises, etc.)",
        "duplicado_exacto":    "🔁 Duplicado exacto (mismo MD5)",
        "duplicado_perceptual":"🔁 Duplicado perceptual (pHash ≤ 8)",
    }

    for cat, label in categorias.items():
        lst = probs.get(cat, [])
        if lst:
            print(f"\n  {label}: {len(lst)}")
            for p in lst[:5]:
                print(f"    {p.name}")
            if len(lst) > 5:
                print(f"    ... y {len(lst) - 5} más")

    print(f"\n  Total problemáticas: {n_malos} / {total}  "
          f"({n_malos/max(total,1):.1%})")


def borrar_problemas(resultado: dict, modo_seguro: bool = True):
    """Mueve a una carpeta _descartados/ en lugar de borrar directo."""
    probs = resultado["problemas"]

    # Solo borramos las más claras; las perceptuales requieren revisión manual
    categorias_a_borrar = [
        "corrupta", "tiny_file", "muy_pequena", "duplicado_exacto"
    ]

    borrados = []
    for cat in categorias_a_borrar:
        for path in probs.get(cat, []):
            dest_dir = path.parent / "_descartados"
            dest_dir.mkdir(exist_ok=True)
            dest = dest_dir / path.name
            if modo_seguro:
                shutil.move(str(path), str(dest))
            else:
                path.unlink()
            borrados.append(path)

    print(f"  Movidos a _descartados/: {len(borrados)} archivos")
    if probs.get("duplicado_perceptual"):
        print(f"  ⚠️  {len(probs['duplicado_perceptual'])} duplicados perceptuales "
              f"requieren revisión manual (no se borran automáticamente).")

# =================================================================
# MAIN
# =================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--borrar",  action="store_true",
                        help="Mueve archivos problemáticos a _descartados/")
    parser.add_argument("--carpeta", default=None,
                        help="Analizar solo esta carpeta")
    args = parser.parse_args()

    if args.carpeta:
        datasets = {"custom": args.carpeta}
    else:
        datasets = DATASETS

    resultados = {}
    for nombre, carpeta_str in datasets.items():
        carpeta = Path(carpeta_str)
        if not carpeta.exists():
            print(f"[SKIP] {carpeta} no encontrada")
            continue
        resultados[nombre] = analizar_clase(nombre, carpeta)

    print("\n\n" + "=" * 60)
    print("  REPORTE COMPLETO")
    print("=" * 60)

    total_imgs = sum(r["total"] for r in resultados.values())
    total_malos = sum(
        sum(len(v) for v in r["problemas"].values())
        for r in resultados.values()
    )

    for nombre, resultado in resultados.items():
        imprimir_reporte(nombre, resultado)

    print(f"\n{'='*60}")
    print(f"  TOTAL: {total_imgs} imágenes  |  Problemáticas: {total_malos}")
    print(f"{'='*60}")

    if args.borrar:
        print("\n[LIMPIEZA] Moviendo archivos problemáticos...")
        for nombre, resultado in resultados.items():
            print(f"\n  {nombre}:")
            borrar_problemas(resultado, modo_seguro=True)
        print("\n✅ Limpieza completa. Revisa la carpeta _descartados/ antes de entrenar.")
    else:
        print("\nPara limpiar automáticamente:  python limpiar_dataset.py --borrar")

if __name__ == "__main__":
    main()
