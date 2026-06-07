import os
import shutil
import random

# --- CONFIGURACIÓN ---
# Carpetas de origen que ya descargamos
carpetas_origen = {
    "Tilapia": "dataset_tilapia",
    "Sierra": "dataset_sierra",
    "Huachinango": "dataset_huachinango",
    "Robalo": "dataset_robalo"
}

# Carpeta destino para el entrenamiento
root_dir = "Dataset_Pescados_Final"
splits = ["train", "val", "test"]

# Proporciones (deben sumar 1.0)
train_ratio = 0.7
val_ratio = 0.2
test_ratio = 0.1

def preparar_carpetas():
    # Crear estructura de carpetas
    for split in splits:
        for categoria in carpetas_origen.keys():
            path = os.path.join(root_dir, split, categoria)
            os.makedirs(path, exist_ok=True)

def segmentar_datos():
    for categoria, origen in carpetas_origen.items():
        if not os.path.exists(origen):
            print(f"⚠️ Alerta: No se encontró la carpeta {origen}. Saltando...")
            continue
        
        # Obtener lista de archivos y mezclarlos
        archivos = [f for f in os.listdir(origen) if os.path.isfile(os.path.join(origen, f))]
        random.shuffle(archivos)
        
        # Calcular índices de corte
        total = len(archivos)
        indice_train = int(total * train_ratio)
        indice_val = int(total * (train_ratio + val_ratio))
        
        # Dividir la lista
        train_files = archivos[:indice_train]
        val_files = archivos[indice_train:indice_val]
        test_files = archivos[indice_val:]
        
        # Función interna para mover archivos
        def mover(lista, split):
            for f in lista:
                src = os.path.join(origen, f)
                dst = os.path.join(root_dir, split, categoria, f)
                shutil.copy(src, dst) # Usamos copy para mantener el original por si acaso
                
        mover(train_files, "train")
        mover(val_files, "val")
        mover(test_files, "test")
        
        print(f"✅ {categoria} procesada: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test.")

if __name__ == "__main__":
    preparar_carpetas()
    segmentar_datos()
    print(f"\n🚀 Dataset consolidado en '{root_dir}'. ¡Ya puedes entrenar!")