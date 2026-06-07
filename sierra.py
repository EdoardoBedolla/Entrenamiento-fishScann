import requests
import os
import time

# =========================================================
#  RECOLECTOR ROBUSTO DE IMAGENES - SIERRA (iNaturalist)
#  Garantiza la descarga de minimo 2300 imagenes por clase
# =========================================================

# --- CONFIGURACION ---
TAXON_ID = "179471"          # Sierra (Scomberomorus)
OBJETIVO = 2300              # Minimo de imagenes a recolectar
CARPETA = "dataset_sierra"
PER_PAGE = 200               # Maximo permitido por la API iNaturalist
MAX_PAGE = 50                # 50 * 200 = 10,000 limite paginacion convencional
TAMANIO = "large"            # Calidad de imagen
PAUSA_REQ = 1.0
PAUSA_IMG = 0.15
TIMEOUT = 15
REINTENTOS = 3

# Estrategias en cascada (de mas estricta a mas amplia)
ESTRATEGIAS = [
    {"nombre": "Sierra fuera del agua (Dead) + Research Grade",
     "params": {"term_id": 17, "term_value_id": 19, "quality_grade": "research"}},
    {"nombre": "Sierra fuera del agua (Dead) - cualquier grado",
     "params": {"term_id": 17, "term_value_id": 19}},
    {"nombre": "Sierra Research Grade (todas las observaciones)",
     "params": {"quality_grade": "research"}},
    {"nombre": "Sierra - cualquier observacion con fotos",
     "params": {"photos": "true"}},
]

HEADERS = {"User-Agent": "FishDatasetCollector/1.0 (academic project ESCOM)"}

os.makedirs(CARPETA, exist_ok=True)

urls_descargadas = set()
descargadas = 0


def descargar_imagen(url, ruta):
    for intento in range(REINTENTOS):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            with open(ruta, "wb") as f:
                f.write(r.content)
            return True
        except Exception:
            time.sleep(1 + intento)
    return False


def consultar_pagina(params_extra, page=None, id_below=None, taxon=None):
    params = {
        "taxon_id": taxon or TAXON_ID,
        "per_page": PER_PAGE,
        "order": "desc",
        "order_by": "id",
        "photos": "true",
    }
    params.update(params_extra)
    if page is not None:
        params["page"] = page
    if id_below is not None:
        params["id_below"] = id_below
    for intento in range(REINTENTOS):
        try:
            r = requests.get(
                "https://api.inaturalist.org/v1/observations",
                params=params, headers=HEADERS, timeout=TIMEOUT
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"  ! Error API (intento {intento+1}): {e}")
            time.sleep(2 + intento * 2)
    return None


def recolectar(estrategia):
    global descargadas
    print(f"\n>>> Estrategia: {estrategia['nombre']}")
    taxon = estrategia.get("taxon_override")
    page = 1
    last_id = None
    sin_resultados = 0

    while descargadas < OBJETIVO:
        if page <= MAX_PAGE and last_id is None:
            data = consultar_pagina(estrategia["params"], page=page, taxon=taxon)
        else:
            data = consultar_pagina(estrategia["params"], id_below=last_id, taxon=taxon)

        if not data:
            print("  ! Pagina perdida. Continuo.")
            page += 1
            continue

        resultados = data.get("results", [])
        if not resultados:
            sin_resultados += 1
            print(f"  - Pagina sin resultados ({sin_resultados})")
            if sin_resultados >= 2:
                print("  -> Estrategia agotada.")
                break
            page += 1
            continue
        sin_resultados = 0

        for obs in resultados:
            last_id = obs.get("id", last_id)
            for p in obs.get("observation_photos", []) or []:
                photo = p.get("photo") or {}
                base_url = photo.get("url")
                if not base_url:
                    continue
                img_url = base_url.replace("square", TAMANIO)
                if img_url in urls_descargadas:
                    continue
                nombre = f"sierra_{descargadas:05d}.jpg"
                ruta = os.path.join(CARPETA, nombre)
                if descargar_imagen(img_url, ruta):
                    urls_descargadas.add(img_url)
                    descargadas += 1
                    if descargadas % 25 == 0 or descargadas <= 5:
                        print(f"  [{descargadas}/{OBJETIVO}] {nombre}")
                    time.sleep(PAUSA_IMG)
                if descargadas >= OBJETIVO:
                    return
        page += 1
        time.sleep(PAUSA_REQ)


print(f"=== Iniciando recoleccion SIERRA (objetivo: {OBJETIVO} imagenes) ===")
for estrategia in ESTRATEGIAS:
    if descargadas >= OBJETIVO:
        break
    recolectar(estrategia)

print("\n" + "=" * 60)
print(f"  TOTAL DESCARGADO: {descargadas} imagenes")
print(f"  CARPETA: {CARPETA}")
if descargadas >= OBJETIVO:
    print(f"  Objetivo ({OBJETIVO}) ALCANZADO con exito.")
else:
    print(f"  Aviso: no se alcanzo el objetivo de {OBJETIVO}.")
print("=" * 60)
