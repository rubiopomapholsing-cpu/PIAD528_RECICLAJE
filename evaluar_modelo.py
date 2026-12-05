
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "resultados", "inventario_imagenes.csv")
MODEL_PATH = os.path.join(BASE_DIR, "modelos", "modelo_secuencial.keras")
CLASSES_PATH = os.path.join(BASE_DIR, "modelos", "clases.json")

IMG_SIZE = (128, 128)
BATCH_SIZE = 8

print("Cargando información...")

# Cargar clases del modelo
with open(CLASSES_PATH, "r", encoding="utf-8") as archivo:
    clases = json.load(archivo)

# Cargar inventario
df = pd.read_csv(CSV_PATH)

# Seleccionar imágenes de prueba
df = df[df["grupo"].astype(str).str.strip().str.lower() == "prueba"].copy()

if df.empty:
    raise ValueError("No se encontraron imágenes de prueba.")

# Preparar rutas y etiquetas
rutas = [
    os.path.join(BASE_DIR, str(nombre).replace("\\", os.sep))
    for nombre in df["nombre_archivo"]
]

clase_a_indice = {clase: i for i, clase in enumerate(clases)}

etiquetas = np.array(
    [clase_a_indice[clase] for clase in df["clase"]],
    dtype=np.int32
)

# Cargar imágenes
def cargar_imagen(ruta, etiqueta):
    imagen = tf.io.read_file(ruta)
    imagen = tf.io.decode_jpeg(imagen, channels=3)
    imagen = tf.image.resize(imagen, IMG_SIZE)
    imagen = imagen / 255.0
    return imagen, etiqueta

dataset = tf.data.Dataset.from_tensor_slices((rutas, etiquetas))
dataset = dataset.map(cargar_imagen)
dataset = dataset.batch(BATCH_SIZE)

# Cargar modelo
print("Cargando modelo secuencial...")
modelo = tf.keras.models.load_model(MODEL_PATH)

# Evaluar
print("Evaluando imágenes de prueba...")
probabilidades = modelo.predict(dataset, verbose=1)
predicciones = np.argmax(probabilidades, axis=1)

# Matriz de confusión
matriz = tf.math.confusion_matrix(
    etiquetas,
    predicciones,
    num_classes=len(clases)
).numpy()

aciertos = int(np.trace(matriz))
total = int(np.sum(matriz))
precision = aciertos / total * 100

print("\n===== RESULTADOS DE EVALUACIÓN =====")
print(f"Imágenes evaluadas: {total}")
print(f"Predicciones correctas: {aciertos}")
print(f"Predicciones incorrectas: {total - aciertos}")
print(f"Exactitud: {precision:.2f}%")

print("\nMatriz de confusión:")
print(matriz)

# Guardar predicciones
df["clase_real"] = [clases[i] for i in etiquetas]
df["clase_predicha"] = [clases[i] for i in predicciones]
df["correcto"] = etiquetas == predicciones
df["confianza"] = np.max(probabilidades, axis=1)

csv_salida = os.path.join(
    BASE_DIR, "resultados", "predicciones_secuencial.csv"
)
df.to_csv(csv_salida, index=False, encoding="utf-8-sig")

# Crear gráfico de matriz de confusión
plt.figure(figsize=(7, 6))
plt.imshow(matriz, interpolation="nearest", cmap="Blues")
plt.title("Matriz de confusión - Modelo secuencial")
plt.colorbar()

posiciones = np.arange(len(clases))
plt.xticks(posiciones, clases, rotation=30)
plt.yticks(posiciones, clases)
plt.xlabel("Clase predicha")
plt.ylabel("Clase real")

for fila in range(len(clases)):
    for columna in range(len(clases)):
        plt.text(
            columna, fila, str(matriz[fila, columna]),
            ha="center", va="center"
        )

plt.tight_layout()

imagen_salida = os.path.join(
    BASE_DIR, "resultados", "matriz_confusion_secuencial.png"
)
plt.savefig(imagen_salida, dpi=150)
plt.close()

print("\nArchivos generados:")
print(csv_salida)
print(imagen_salida)
print("\nEvaluación finalizada correctamente.")
