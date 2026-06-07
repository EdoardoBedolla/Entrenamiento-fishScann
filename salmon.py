import requests
import os
import time

# --- CONFIGURACIÓN ---
TAXON_ID = "85295"  # 
CALIDAD = "research" # quality_grade=research
CANTIDAD = 1700       # Aumentamos un poco porque habrá que filtrar manualmente
CARPETA = "dataset_salmon"

# Crear carpeta si no existe
if not os.path.exists(CARPETA):
    os.makedirs(CARPETA)

# --- CONSTRUCCIÓN DE LA URL ---
# Usamos la API v1 de iNaturalist con los filtros exactos de tu URL
url = f"https://api.inaturalist.org/v1/observations?taxon_id={TAXON_ID}&quality_grade={CALIDAD}&per_page={CANTIDAD}&order=desc"

print(f"Buscando {CANTIDAD} imágenes de Salmon (ID: {TAXON_ID}) con grado '{CALIDAD}'...")

# --- EJECUCIÓN ---
try:
    response = requests.get(url)
    response.raise_for_status() # Lanza un error si la conexión falla
    data = response.json()
except requests.exceptions.RequestException as e:
    print(f"Error al conectar con la API: {e}")
    exit()

descargadas = 0
for obs in data.get('results', []):
    if 'observation_photos' in obs:
        for p in obs['observation_photos']:
            # Cambiamos 'square' (75px) por 'large' (1024px) para mejor resolución
            img_url = p['photo']['url'].replace('square', 'large')
            
            try:
                # Descargar la imagen
                respuesta_img = requests.get(img_url, timeout=10)
                respuesta_img.raise_for_status()
                img_data = respuesta_img.content
                
                # Guardar el archivo
                nombre_archivo = f"salmon_res_{descargadas:03d}.jpg"
                ruta_completa = os.path.join(CARPETA, nombre_archivo)
                
                with open(ruta_completa, 'wb') as f:
                    f.write(img_data)
                
                descargadas += 1
                print(f"[{descargadas}/{CANTIDAD}] Guardada: {nombre_archivo}")
                
                # Pausa técnica para no saturar el servidor de iNaturalist
                time.sleep(0.3) 
                
                if descargadas >= CANTIDAD: break
                
            except Exception as e:
                print(f"Error bajando imagen de {img_url}: {e}")
                continue
                
        if descargadas >= CANTIDAD: break

print(f"\n¡Proceso finalizado! {descargadas} imágenes listas en '{CARPETA}'.")