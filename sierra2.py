import os
import time
import requests
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

# --- Configuración del usuario ---
QUERY = "Scomberomorus cavalla fotos"
CARPETA = "dataset_sierra"
OBJETIVO = 2300

if not os.path.exists(CARPETA):
    os.makedirs(CARPETA)

def fetch_image_urls(query, max_links_to_fetch, wd, sleep_between_interactions=1.5):
    search_url = f"https://www.google.com/search?safe=off&site=&tbm=isch&source=hp&q={query}&oq={query}&gs_l=img"
    wd.get(search_url)

    # --- PAUSA ESTRATÉGICA PARA EL CAPTCHA ---
    print("\n" + "!" * 60)
    print("ATENCIÓN: Resuelve el CAPTCHA en el navegador si aparece.")
    print("Haz scroll manualmente un poco para asegurar que carguen las fotos.")
    input(">>> PRESIONA ENTER AQUÍ EN LA TERMINAL CUANDO ESTÉS LISTO PARA DESCARGAR <<<")
    print("!" * 60 + "\n")

    image_urls = set()
    image_count = 0
    results_start = 0
    
    while image_count < max_links_to_fetch:
        wd.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(sleep_between_interactions)
        
        # Buscamos múltiples clases CSS que Google suele rotar para las miniaturas
        thumbnail_results = wd.find_elements(By.XPATH, "//img[contains(@class, 'rg_i') or contains(@class, 'Q4LuWd') or contains(@class, 'YQ4gaf')]")
        number_results = len(thumbnail_results)
        
        print(f"Encontradas: {number_results} imágenes en pantalla, extrayendo enlaces...")
        
        if number_results == 0:
            print("No se encontraron miniaturas. Es posible que la clase CSS de Google haya cambiado.")
            break
            
        for img in thumbnail_results[results_start:number_results]:
            try:
                img.click()
                time.sleep(sleep_between_interactions)
            except Exception:
                continue

            # Buscamos la imagen expandida usando atributos más genéricos
            actual_images = wd.find_elements(By.XPATH, "//img[contains(@class, 'YQ4gaf') or contains(@class, 'r48jcc') or contains(@class, 'pT0Scc')]")
            for actual_image in actual_images:
                if actual_image.get_attribute('src') and 'http' in actual_image.get_attribute('src'):
                    image_urls.add(actual_image.get_attribute('src'))

            image_count = len(image_urls)
            if len(image_urls) >= max_links_to_fetch:
                print(f"Se encontraron {len(image_urls)} enlaces, deteniendo búsqueda.")
                break
        else:
            time.sleep(1)
            load_more_button = wd.find_elements(By.CSS_SELECTOR, ".LZ4I")
            if load_more_button:
                try:
                    wd.execute_script("document.querySelector('.LZ4I').click();")
                except Exception:
                    print("Límite de Google alcanzado o no hay más imágenes.")
                    break
            else:
                print("No hay más imágenes para cargar por ahora.")
                break
                
        results_start = len(thumbnail_results)

    return image_urls

def download_image(download_path, url, file_name):
    try:
        image_content = requests.get(url, timeout=10).content
        with open(os.path.join(download_path, file_name), 'wb') as f:
            f.write(image_content)
        return True
    except Exception as e:
        pass # Ignoramos el print de error para no saturar tu terminal
        return False

# --- Ejecución principal ---
print(f"Iniciando navegador para buscar: '{QUERY}'...")
driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()))

links = fetch_image_urls(QUERY, OBJETIVO, driver)
driver.quit()

print(f"Comenzando la descarga de {len(links)} imágenes...")
descargadas = 0

for url in links:
    if descargadas >= OBJETIVO:
        break
    
    nombre_archivo = f"sierra_{descargadas + 1:05d}.jpg"
    exito = download_image(CARPETA, url, nombre_archivo)
    if exito:
        descargadas += 1

print("\n" + "=" * 60)
print(f"  TOTAL DESCARGADO: {descargadas} imagenes")
print(f"  CARPETA: {CARPETA}")
if descargadas >= OBJETIVO:
    print(f"  Objetivo ({OBJETIVO}) ALCANZADO con exito.")
else:
    print(f"  Aviso: no se alcanzo el objetivo de {OBJETIVO}.")
print("=" * 60)