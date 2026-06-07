import numpy as np
import tensorflow as tf
from PIL import Image
import tkinter as tk
from tkinter import filedialog

# =========================
# CONFIG
# =========================
MODEL_PATH = "model.tflite"
LABELS_PATH = "labels.txt"
IMG_SIZE = 224

# =========================
# Cargar labels
# =========================
with open(LABELS_PATH, "r") as f:
    labels = [line.strip() for line in f.readlines()]

print("Clases cargadas:", labels)

# =========================
# Cargar modelo TFLite
# =========================
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# =========================
# Función de predicción
# =========================
def predict(image_path):
    # Cargar imagen
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    # Convertir a numpy
    img_array = np.array(img).astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Set input
    interpreter.set_tensor(input_details[0]['index'], img_array)

    # Run
    interpreter.invoke()

    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])[0]

    # Top 3
    top_indices = np.argsort(output)[-3:][::-1]

    print("\n🔎 Resultados:")
    for i in top_indices:
        print(f"{labels[i]}: {output[i]*100:.2f}%")

# =========================
# Explorador de archivos
# =========================
def select_image():
    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="Selecciona una imagen",
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )

    if file_path:
        print("\nImagen seleccionada:", file_path)
        predict(file_path)
    else:
        print("No seleccionaste imagen")

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    select_image()