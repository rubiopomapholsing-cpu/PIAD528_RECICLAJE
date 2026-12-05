
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf


# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULTADOS = BASE_DIR / "resultados"
MODELOS = BASE_DIR / "modelos"

CSV_PATH = RESULTADOS / "inventario_imagenes.csv"

MODELOS.mkdir(exist_ok=True)

TAMANO_IMAGEN = (128, 128)
LOTE = 8
EPOCAS = 15
SEMILLA = 42

tf.keras.utils.set_random_seed(SEMILLA)

inicio = time.perf_counter()

print("MODELO SECUENCIAL DE RECICLAJE")
print("TensorFlow:", tf.__version__)


# ==========================================
# 2. LEER INVENTARIO
# ==========================================

df = pd.read_csv(CSV_PATH)

clases = sorted(df["clase"].unique().tolist())
numero_clases = len(clases)

print("\nCategorías:", clases)

entrenamiento = df[
    df["grupo"] == "entrenamiento"
].copy()

prueba = df[
    df["grupo"] == "prueba"
].copy()

# Separar una parte del entrenamiento
# para utilizarla como validación.

validacion = (
    entrenamiento.groupby("clase", group_keys=False)
    .sample(frac=0.20, random_state=SEMILLA)
)

entrenamiento = entrenamiento.drop(
    validacion.index
)

print("\nImágenes para entrenamiento:", len(entrenamiento))
print("Imágenes para validación:", len(validacion))
print("Imágenes para prueba:", len(prueba))


# ==========================================
# 3. PREPARAR LAS IMÁGENES
# ==========================================

mapa_clases = {
    nombre: indice
    for indice, nombre in enumerate(clases)
}


def preparar_rutas(datos):
    rutas = [
        str(BASE_DIR / ruta)
        for ruta in datos["nombre_archivo"]
    ]

    etiquetas = [
        mapa_clases[clase]
        for clase in datos["clase"]
    ]

    return rutas, etiquetas


def crear_dataset(datos, mezclar=False):

    rutas, etiquetas = preparar_rutas(datos)

    dataset = tf.data.Dataset.from_tensor_slices(
        (rutas, etiquetas)
    )

    def cargar_imagen(ruta, etiqueta):

        contenido = tf.io.read_file(ruta)

        imagen = tf.io.decode_jpeg(
            contenido,
            channels=3
        )

        imagen = tf.image.resize(
            imagen,
            TAMANO_IMAGEN
        )

        imagen = tf.cast(
            imagen,
            tf.float32
        ) / 255.0

        return imagen, etiqueta

    dataset = dataset.map(
        cargar_imagen,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if mezclar:
        dataset = dataset.shuffle(
            len(rutas),
            seed=SEMILLA
        )

    dataset = dataset.batch(LOTE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


dataset_entrenamiento = crear_dataset(
    entrenamiento,
    mezclar=True
)

dataset_validacion = crear_dataset(
    validacion
)

dataset_prueba = crear_dataset(
    prueba
)


# ==========================================
# 4. CONSTRUIR MODELO SECUENCIAL
# ==========================================

modelo = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(128, 128, 3)
    ),

    tf.keras.layers.Conv2D(
        16, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        64, activation="relu"
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        numero_clases,
        activation="softmax"
    )
])


# ==========================================
# 5. COMPILAR MODELO
# ==========================================

modelo.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

modelo.summary()


# ==========================================
# 6. ENTRENAR MODELO
# ==========================================

print("\nINICIANDO ENTRENAMIENTO...")

historial = modelo.fit(
    dataset_entrenamiento,
    validation_data=dataset_validacion,
    epochs=EPOCAS
)


# ==========================================
# 7. EVALUAR CON IMÁGENES DE PRUEBA
# ==========================================

print("\nEVALUACIÓN DEL MODELO")

perdida, precision = modelo.evaluate(
    dataset_prueba
)

print(f"Pérdida de prueba: {perdida:.4f}")
print(f"Precisión de prueba: {precision * 100:.2f}%")


# ==========================================
# 8. GUARDAR MODELO Y CATEGORÍAS
# ==========================================

ruta_modelo = MODELOS / "modelo_secuencial.keras"

modelo.save(ruta_modelo)

ruta_clases = MODELOS / "clases.json"

with open(ruta_clases, "w", encoding="utf-8") as archivo:
    json.dump(clases, archivo, ensure_ascii=False, indent=4)


# ==========================================
# 9. RESUMEN FINAL
# ==========================================

tiempo = time.perf_counter() - inicio

print("\nRESUMEN FINAL")
print("Modelo guardado:", ruta_modelo)
print("Categorías guardadas:", ruta_clases)
print("Tiempo de ejecución:", round(tiempo, 2), "segundos")
print("\nENTRENAMIENTO FINALIZADO")
