"""
==================================================================
 prueba_modelo.py - Inferencia con TFLite (Fish Classifier v3)
==================================================================

Prueba el modelo MULTI-OUTPUT generado por train_fish_classifier.py:
   - species : softmax 5 clases (Huachinango / Otras / Robalo / Sierra / Tilapia)
   - edible  : softmax 2 clases (NoComestible / Comestible)

MODOS DE USO:

  1) MODO 3 CASOS (este es el que pediste, comparativo):
     python prueba_modelo.py --3casos
       Abre 3 dialogos consecutivos para elegir:
         a) Imagen del CONJUNTO DE ENTRENAMIENTO
         b) Imagen FUERA del conjunto pero EN CONTEXTO (pez de las 4 especies)
         c) Imagen FUERA del contexto (algo que NO es pez)
       Genera un grafico PNG comparando las 3 predicciones.

     Tambien aceptable por CLI directo:
       python prueba_modelo.py --caso1 a.jpg --caso2 b.jpg --caso3 c.jpg

  2) MODO GRAFICO (interactivo, como antes):
     python prueba_modelo.py

  3) MODO LINEA DE COMANDOS:
     python prueba_modelo.py --imagen mi_pez.jpg
     python prueba_modelo.py --carpeta fotos_prueba/
     python prueba_modelo.py --imagen mi_pez.jpg --umbral 0.75

REQUISITOS:
    pip install tensorflow pillow numpy matplotlib
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

# ---- Backend TFLite ----
try:
    import tflite_runtime.interpreter as tflite
    _BACKEND = "tflite_runtime"
except ImportError:
    try:
        import tensorflow as tf
        tflite = tf.lite
        _BACKEND = "tensorflow.lite"
    except ImportError:
        sys.exit("ERROR: instala 'tensorflow' o 'tflite_runtime'.")

# ---- Tkinter para el selector grafico ----
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
    _TK_OK = True
except ImportError:
    _TK_OK = False

# =================================================================
# CONFIGURACION
# =================================================================
MODELO_DEFAULT  = "fish_classifier_float16.tflite"
CLASES_DEFAULT  = "class_names.txt"
EDIBLES_DEFAULT = "edible_names.txt"
EXTENSIONES     = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UMBRAL_DEFAULT  = 0.70    # < CONF -> DESCONOCIDO
OUT_COMP_PNG    = "prueba_3casos.png"

# =================================================================
# WRAPPER DEL MODELO MULTI-OUTPUT
# =================================================================
class FishTFLite:
    """
    Carga el TFLite multi-output. Detecta automaticamente cual salida
    corresponde a 'species' (5 clases) y cual a 'edible' (2 clases)
    en base a la dimension del ultimo eje.
    """
    def __init__(self, modelo_path, clases_path, edibles_path):
        for p in (modelo_path, clases_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"No existe: {p}")
        self.species_classes = self._load_labels(clases_path)
        if os.path.exists(edibles_path):
            self.edible_classes = self._load_labels(edibles_path)
        else:
            # fallback si el archivo no esta
            self.edible_classes = ["NoComestible", "Comestible"]

        self.interp = tflite.Interpreter(model_path=str(modelo_path))
        self.interp.allocate_tensors()
        self.input_details  = self.interp.get_input_details()[0]
        self.output_details = self.interp.get_output_details()

        in_shape = self.input_details["shape"]   # (1, H, W, 3)
        self.H, self.W = int(in_shape[1]), int(in_shape[2])
        self.dtype = self.input_details["dtype"]

        # Identificar cabezas por la dimension del ultimo eje
        self.species_idx = None
        self.edible_idx  = None
        for od in self.output_details:
            last_dim = int(od["shape"][-1])
            if last_dim == len(self.species_classes):
                self.species_idx = od["index"]
            elif last_dim == len(self.edible_classes):
                self.edible_idx = od["index"]
        if self.species_idx is None or self.edible_idx is None:
            print(f"[WARN] No se pudieron identificar las cabezas. "
                  f"Outputs: {[(o['name'], o['shape']) for o in self.output_details]}")
            # fallback: asumir orden
            self.species_idx = self.output_details[0]["index"]
            self.edible_idx  = self.output_details[1]["index"] if len(self.output_details) > 1 else None

        print(f"[MODEL] {modelo_path}")
        print(f"[MODEL] Backend         : {_BACKEND}")
        print(f"[MODEL] Input shape     : {tuple(in_shape)}  dtype={self.dtype.__name__}")
        print(f"[MODEL] Species classes : {self.species_classes}")
        print(f"[MODEL] Edible classes  : {self.edible_classes}")
        print(f"[MODEL] Outputs         : {len(self.output_details)} (species idx={self.species_idx}, edible idx={self.edible_idx})")

    @staticmethod
    def _load_labels(path):
        with open(path, "r", encoding="utf-8") as f:
            return [c.strip() for c in f.readlines() if c.strip()]

    def preprocess(self, pil_img):
        img = pil_img.convert("RGB").resize((self.W, self.H), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        if self.dtype == np.float16:
            arr = arr.astype(np.float16)
        elif self.dtype == np.uint8:
            arr = arr.astype(np.uint8)
        return arr

    def predict(self, pil_img):
        x = self.preprocess(pil_img)
        self.interp.set_tensor(self.input_details["index"], x)
        self.interp.invoke()
        species_probs = self.interp.get_tensor(self.species_idx)[0].astype(np.float32) \
                        if self.species_idx is not None else None
        edible_probs  = self.interp.get_tensor(self.edible_idx)[0].astype(np.float32) \
                        if self.edible_idx  is not None else None
        return {"species_probs": species_probs, "edible_probs": edible_probs}

# =================================================================
# PRESENTACION TEXTUAL
# =================================================================
def interpretar(out, modelo, umbral):
    sp_probs = out["species_probs"]
    ed_probs = out["edible_probs"]

    sp_idx  = int(np.argmax(sp_probs))
    sp_conf = float(sp_probs[sp_idx])
    sp_name = modelo.species_classes[sp_idx]

    ed_idx, ed_conf, ed_name = None, None, None
    if ed_probs is not None:
        ed_idx  = int(np.argmax(ed_probs))
        ed_conf = float(ed_probs[ed_idx])
        ed_name = modelo.edible_classes[ed_idx]

    # Reglas de rechazo
    rechazado = False
    motivo = ""
    if sp_name == "Otras":
        rechazado = True
        motivo = "Predijo OTRAS (no es una de las 4 especies objetivo)"
    elif sp_conf < umbral:
        rechazado = True
        motivo = f"Baja confianza ({sp_conf:.0%} < umbral {umbral:.0%})"

    return {
        "species_idx":  sp_idx,
        "species_name": sp_name,
        "species_conf": sp_conf,
        "edible_idx":   ed_idx,
        "edible_name":  ed_name,
        "edible_conf":  ed_conf,
        "rechazado":    rechazado,
        "motivo":       motivo,
    }

def formato_texto(res, modelo):
    sp_lines = []
    sp_probs = res.get("_sp_probs_all", None)
    decision = "RECHAZADO" if res["rechazado"] else res["species_name"]
    bloque = []
    bloque.append("   " + "=" * 58)
    bloque.append(f"   DECISION   : {decision}")
    if res["rechazado"]:
        bloque.append(f"   MOTIVO     : {res['motivo']}")
    bloque.append(f"   ESPECIE    : {res['species_name']:<14} ({res['species_conf']:.2%})")
    if res["edible_name"]:
        bloque.append(f"   COMESTIBLE : {res['edible_name']:<14} ({res['edible_conf']:.2%})")
    if sp_probs is not None:
        bloque.append("   " + "-" * 58)
        for i in np.argsort(sp_probs)[::-1]:
            bloque.append(f"     {modelo.species_classes[int(i)]:<14} {float(sp_probs[int(i)]):>7.2%}")
    bloque.append("   " + "=" * 58)
    return "\n".join(bloque)

# =================================================================
# MODO BASICO: 1 IMAGEN
# =================================================================
def probar_imagen(modelo, ruta_img, umbral, mostrar=True):
    pil = Image.open(ruta_img)
    out = modelo.predict(pil)
    res = interpretar(out, modelo, umbral)
    res["_sp_probs_all"] = out["species_probs"]
    print(f"\n[IMG] {ruta_img}")
    print(formato_texto(res, modelo))

    if mostrar:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(pil.convert("RGB"))
            color = "red" if res["rechazado"] else "green"
            title = f"{res['species_name']} ({res['species_conf']:.0%})"
            if res["edible_name"]:
                title += f"\n{res['edible_name']} ({res['edible_conf']:.0%})"
            ax.set_title(title, color=color, fontweight="bold")
            ax.axis("off")
            plt.tight_layout()
            plt.show()
        except ImportError:
            pass
    return res

# =================================================================
# MODO LOTE
# =================================================================
def probar_carpeta(modelo, ruta_carpeta, umbral):
    p = Path(ruta_carpeta)
    if not p.is_dir():
        sys.exit(f"ERROR: no es una carpeta valida: {ruta_carpeta}")
    imagenes = sorted(f for f in p.iterdir()
                      if f.is_file() and f.suffix.lower() in EXTENSIONES)
    if not imagenes:
        sys.exit(f"ERROR: no hay imagenes en {ruta_carpeta}")
    print(f"\n[BATCH] Procesando {len(imagenes)} imagenes en '{ruta_carpeta}'...")

    conteo = {c: 0 for c in modelo.species_classes}
    conteo["RECHAZADO"] = 0
    confs = []
    for i, fimg in enumerate(imagenes, 1):
        try:
            pil = Image.open(fimg)
            out = modelo.predict(pil)
            res = interpretar(out, modelo, umbral)
            key = "RECHAZADO" if res["rechazado"] else res["species_name"]
            conteo[key] = conteo.get(key, 0) + 1
            confs.append(res["species_conf"])
            extra = ""
            if res["edible_name"]:
                extra = f" | {res['edible_name'][:5]}"
            print(f"  [{i:>3}/{len(imagenes)}] {fimg.name:<32} -> "
                  f"{key:<14} ({res['species_conf']:.2%}){extra}")
        except Exception as e:
            print(f"  [{i:>3}/{len(imagenes)}] {fimg.name}  ERROR: {e}")

    print("\n" + "=" * 60)
    print("  RESUMEN DEL LOTE")
    print("=" * 60)
    n = max(len(imagenes), 1)
    for cls, cnt in sorted(conteo.items(), key=lambda x: -x[1]):
        bar = "#" * round(cnt / n * 25)
        print(f"   {cls:<14} {cnt:>4} ({cnt/n:>5.1%})  {bar}")
    if confs:
        print(f"\n   Confianza media : {np.mean(confs):.2%}")
        print(f"   Confianza min   : {np.min(confs):.2%}")
        print(f"   Confianza max   : {np.max(confs):.2%}")
    print("=" * 60)

# =================================================================
# MODO 3 CASOS COMPARATIVOS
# =================================================================
CASOS_INFO = [
    {
        "key":    "entrenamiento",
        "titulo": "1. CONJUNTO DE ENTRENAMIENTO",
        "esperado": "Acierto con confianza alta",
        "color":  "#16a34a",   # verde
    },
    {
        "key":    "contexto",
        "titulo": "2. EN CONTEXTO (pez no visto antes)",
        "esperado": "Acierto, posible confianza menor",
        "color":  "#2563eb",   # azul
    },
    {
        "key":    "fuera_contexto",
        "titulo": "3. FUERA DE CONTEXTO (no es pez)",
        "esperado": "Idealmente: 'Otras' o baja confianza (rechazo)",
        "color":  "#dc2626",   # rojo
    },
]

def _bar_chart(ax, labels, probs, highlight_idx, color_highlight, title):
    """Dibuja un bar chart horizontal con la barra ganadora resaltada."""
    y = np.arange(len(labels))
    colors = ["#cbd5e1"] * len(labels)
    if 0 <= highlight_idx < len(labels):
        colors[highlight_idx] = color_highlight
    ax.barh(y, probs * 100, color=colors, edgecolor="#475569")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probabilidad (%)", fontsize=8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for i, p in enumerate(probs):
        ax.text(p * 100 + 1.5, i, f"{p*100:.1f}%",
                va="center", fontsize=8,
                color="#111" if i == highlight_idx else "#475569",
                fontweight="bold" if i == highlight_idx else "normal")

def prueba_3_casos(modelo, rutas, umbral, save_path=OUT_COMP_PNG):
    """
    rutas: dict { 'entrenamiento': path, 'contexto': path, 'fuera_contexto': path }
    Genera y guarda un grafico comparativo de los 3 casos.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    print("\n" + "=" * 78)
    print("  PRUEBA COMPARATIVA - 3 CASOS")
    print("=" * 78)

    # Layout: 3 filas (un caso por fila), 3 columnas (imagen | species | edible)
    fig = plt.figure(figsize=(15, 12))
    fig.suptitle(
        "Fish Classifier v3 - Prueba comparativa (3 casos)\n"
        "Entrenamiento  |  En contexto  |  Fuera de contexto",
        fontsize=15, fontweight="bold",
    )
    gs = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.30,
                          left=0.05, right=0.97, top=0.91, bottom=0.04,
                          width_ratios=[1.1, 1.3, 0.8])

    resultados = {}
    for row, info in enumerate(CASOS_INFO):
        key = info["key"]
        ruta = rutas.get(key)
        ax_img  = fig.add_subplot(gs[row, 0])
        ax_sp   = fig.add_subplot(gs[row, 1])
        ax_ed   = fig.add_subplot(gs[row, 2])

        if not ruta or not os.path.exists(ruta):
            for ax in (ax_img, ax_sp, ax_ed):
                ax.axis("off")
                ax.text(0.5, 0.5, f"({info['titulo']})\nNo se proporciono imagen",
                        ha="center", va="center", color="#9ca3af", fontsize=10)
            continue

        # Inferencia
        pil = Image.open(ruta)
        out = modelo.predict(pil)
        res = interpretar(out, modelo, umbral)
        res["_sp_probs_all"] = out["species_probs"]
        resultados[key] = (ruta, res)

        # Log textual
        print(f"\n[CASO {row+1}] {info['titulo']}")
        print(f"   archivo: {ruta}")
        print(f"   esperado: {info['esperado']}")
        print(formato_texto(res, modelo))

        # ---- Panel imagen ----
        ax_img.imshow(pil.convert("RGB"))
        ax_img.axis("off")
        border_color = info["color"] if not res["rechazado"] else "#dc2626"
        for spine in ax_img.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(4)
            spine.set_edgecolor(border_color)
        # Banderines de titulo y veredicto
        ax_img.set_title(info["titulo"], fontsize=11, fontweight="bold",
                         color=info["color"], pad=8)
        # Etiqueta del archivo abajo
        ax_img.text(0.5, -0.06, f"{Path(ruta).name}",
                    transform=ax_img.transAxes, ha="center", va="top",
                    fontsize=8, color="#475569", style="italic")
        # Veredicto grande
        verdict = "RECHAZADO" if res["rechazado"] else res["species_name"].upper()
        v_color = "#dc2626" if res["rechazado"] else "#16a34a"
        ax_img.text(0.5, -0.16,
                    f"PREDICE: {verdict}  ({res['species_conf']:.1%})",
                    transform=ax_img.transAxes, ha="center", va="top",
                    fontsize=11, color=v_color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                              edgecolor=v_color, alpha=0.95))
        if res["edible_name"]:
            ed_color = "#16a34a" if res["edible_name"] == "Comestible" else "#dc2626"
            ax_img.text(0.5, -0.26,
                        f"Edible: {res['edible_name']} ({res['edible_conf']:.1%})",
                        transform=ax_img.transAxes, ha="center", va="top",
                        fontsize=9, color=ed_color, fontweight="bold")

        # ---- Panel species probs ----
        _bar_chart(
            ax_sp,
            labels=modelo.species_classes,
            probs=out["species_probs"],
            highlight_idx=res["species_idx"],
            color_highlight=info["color"] if not res["rechazado"] else "#dc2626",
            title="Distribucion ESPECIE",
        )

        # ---- Panel edible probs ----
        if out["edible_probs"] is not None:
            _bar_chart(
                ax_ed,
                labels=modelo.edible_classes,
                probs=out["edible_probs"],
                highlight_idx=res["edible_idx"],
                color_highlight="#16a34a" if res["edible_name"] == "Comestible" else "#dc2626",
                title="COMESTIBILIDAD",
            )
        else:
            ax_ed.axis("off")
            ax_ed.text(0.5, 0.5, "(sin cabeza edible)",
                       ha="center", va="center", color="#9ca3af", fontsize=9)

    # Leyenda con la decision esperada vs obtenida
    legend_items = []
    for info in CASOS_INFO:
        patch = mpatches.Patch(color=info["color"], label=f"{info['titulo']}: {info['esperado']}")
        legend_items.append(patch)
    fig.legend(handles=legend_items, loc="lower center",
               bbox_to_anchor=(0.5, -0.005), ncol=1, fontsize=9,
               frameon=False)

    out_path = Path(save_path)
    plt.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    print(f"\n[OK] Grafico comparativo guardado en: {out_path.resolve()}")

    # Tambien mostrar interactivo si hay display
    try:
        plt.show()
    except Exception:
        pass

    return resultados

# =================================================================
# SELECTOR GRAFICO PARA LOS 3 CASOS
# =================================================================
def seleccionar_3_casos_grafico(modelo, umbral):
    if not _TK_OK:
        sys.exit("ERROR: tkinter no disponible. Usa --caso1/--caso2/--caso3.")
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    rutas = {}
    prompts = [
        ("entrenamiento",
         "CASO 1 de 3",
         "Selecciona una imagen del CONJUNTO DE ENTRENAMIENTO\n"
         "(de las carpetas dataset_*/)\n"
         "Esperado: acierto con alta confianza."),
        ("contexto",
         "CASO 2 de 3",
         "Selecciona una imagen EN CONTEXTO pero FUERA del training\n"
         "(un Huachinango/Robalo/Sierra/Tilapia REAL no visto antes)\n"
         "Esperado: acierto, posible confianza media."),
        ("fuera_contexto",
         "CASO 3 de 3",
         "Selecciona una imagen FUERA DE CONTEXTO\n"
         "(cualquier cosa que NO sea pescado: persona, comida, paisaje, etc.)\n"
         "Esperado: 'Otras' o baja confianza (rechazo)."),
    ]
    for key, titulo, msg in prompts:
        messagebox.showinfo(titulo, msg)
        path = filedialog.askopenfilename(
            title=titulo,
            filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp *.webp"),
                       ("Todos", "*.*")],
        )
        if not path:
            messagebox.showwarning("Cancelado",
                                   f"No seleccionaste {titulo}. Saltando este caso.")
            rutas[key] = None
        else:
            rutas[key] = path

    root.destroy()
    prueba_3_casos(modelo, rutas, umbral)

# =================================================================
# SELECTOR GRAFICO BASICO (1 imagen / multiples / carpeta / 3 casos)
# =================================================================
def seleccionar_grafico(modelo, umbral):
    if not _TK_OK:
        sys.exit("ERROR: tkinter no disponible.")
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    win = tk.Toplevel()
    win.title("Fish Classifier v3 - Selecciona modo")
    win.attributes("-topmost", True)
    win.geometry("420x260")

    eleccion = {"valor": None}
    tk.Label(win, text="Que quieres probar?",
             font=("Segoe UI", 11, "bold")).pack(pady=10)
    opciones = [
        ("1 imagen",            "una"),
        ("Varias imagenes",     "varias"),
        ("Carpeta completa",    "carpeta"),
        ("COMPARATIVA 3 casos", "3casos"),
    ]
    for txt, val in opciones:
        def make_cb(v=val):
            def cb():
                eleccion["valor"] = v
                win.destroy()
            return cb
        tk.Button(win, text=txt, width=28, command=make_cb()).pack(pady=4)
    win.wait_window()

    modo = eleccion["valor"]
    if modo is None:
        print("[INFO] Cancelado.")
        return

    if modo == "3casos":
        root.destroy()
        seleccionar_3_casos_grafico(modelo, umbral)
        return

    if modo == "una":
        path = filedialog.askopenfilename(
            title="Selecciona una imagen",
            filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        root.destroy()
        if path:
            probar_imagen(modelo, path, umbral, mostrar=True)
        return

    if modo == "varias":
        paths = filedialog.askopenfilenames(
            title="Selecciona varias imagenes",
            filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        root.destroy()
        if paths:
            for p in paths:
                probar_imagen(modelo, p, umbral, mostrar=False)
        return

    if modo == "carpeta":
        carpeta = filedialog.askdirectory(title="Selecciona carpeta de imagenes")
        root.destroy()
        if carpeta:
            probar_carpeta(modelo, carpeta, umbral)
        return

# =================================================================
# MAIN
# =================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Inferencia con TFLite - Fish Classifier v3 (multi-output)"
    )
    parser.add_argument("--modelo",  default=MODELO_DEFAULT)
    parser.add_argument("--clases",  default=CLASES_DEFAULT)
    parser.add_argument("--edibles", default=EDIBLES_DEFAULT)
    parser.add_argument("--imagen",  default=None)
    parser.add_argument("--carpeta", default=None)
    parser.add_argument("--umbral",  type=float, default=UMBRAL_DEFAULT,
                        help=f"Umbral de confianza (default {UMBRAL_DEFAULT})")
    parser.add_argument("--mostrar", action="store_true")

    # Modo 3 casos
    parser.add_argument("--3casos", dest="tres_casos", action="store_true",
                        help="Modo comparativo: 3 imagenes (selector grafico)")
    parser.add_argument("--caso1",  default=None,
                        help="Caso 1 (CLI): imagen del conjunto de entrenamiento")
    parser.add_argument("--caso2",  default=None,
                        help="Caso 2 (CLI): imagen fuera del training, EN contexto")
    parser.add_argument("--caso3",  default=None,
                        help="Caso 3 (CLI): imagen FUERA de contexto (no es pez)")
    parser.add_argument("--salida", default=OUT_COMP_PNG,
                        help="Ruta del PNG comparativo")

    args = parser.parse_args()
    modelo = FishTFLite(args.modelo, args.clases, args.edibles)

    # 1) modo 3 casos por CLI
    if any([args.caso1, args.caso2, args.caso3]):
        rutas = {
            "entrenamiento":  args.caso1,
            "contexto":       args.caso2,
            "fuera_contexto": args.caso3,
        }
        prueba_3_casos(modelo, rutas, args.umbral, save_path=args.salida)
        return

    # 2) modo 3 casos via selector grafico
    if args.tres_casos:
        seleccionar_3_casos_grafico(modelo, args.umbral)
        return

    # 3) modos basicos
    if args.imagen:
        probar_imagen(modelo, args.imagen, args.umbral, mostrar=args.mostrar)
    elif args.carpeta:
        probar_carpeta(modelo, args.carpeta, args.umbral)
    else:
        print("\n[INFO] No se indico modo. Abriendo selector grafico...")
        print("[INFO] Sugerencia: para tu prueba comparativa usa:")
        print("        python prueba_modelo.py --3casos\n")
        seleccionar_grafico(modelo, args.umbral)

if __name__ == "__main__":
    main()
