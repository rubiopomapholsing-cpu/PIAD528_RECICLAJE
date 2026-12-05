
from pathlib import Path
import json
import time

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

print("MODELO FUNCIONAL DE RECICLAJE")
print("TensorFlow:", tf.__version__)


# ==========================================
# 2. LEER Y SEPARAR LOS DATOS
# ==========================================

df = pd.read_csv(CSV_PATH)

clases = sorted(df["clase"].unique().tolist())
numero_clases = len(clases)

mapa_clases = {
    nombre: indice
    for indice, nombre in enumerate(clases)
}

entrenamiento = df[
    df["grupo"] == "entrenamiento"
].copy()

prueba = df[
    df["grupo"] == "prueba"
].copy()

validacion = (
    entrenamiento.groupby("clase", group_keys=False)
    .sample(frac=0.20, random_state=SEMILLA)
)

entrenamiento = entrenamiento.drop(validacion.index)

print("\nCategorías:", clases)
print("Entrenamiento:", len(entrenamiento))
print("Validación:", len(validacion))
print("Prueba:", len(prueba))


# ==========================================
# 3. PREPARAR LOS CONJUNTOS DE IMÁGENES
# ==========================================

def crear_dataset(datos, mezclar=False):

    rutas = [
        str(BASE_DIR / ruta)
        for ruta in datos["nombre_archivo"]
    ]

    etiquetas = [
        mapa_clases[clase]
        for clase in datos["clase"]
    ]

    dataset = tf.data.Dataset.from_tensor_slices(
        (rutas, etiquetas)
    )

    def cargar_imagen(ruta, etiqueta):

        contenido = tf.io.read_file(ruta)

        imagen = tf.io.decode_image(
            contenido,
            channels=3,
            expand_animations=False
        )

        imagen.set_shape([None, None, 3])

        imagen = tf.image.resize(
            imagen,
            TAMANO_IMAGEN
        )

        imagen = tf.cast(imagen, tf.float32) / 255.0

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

    return dataset.batch(LOTE).prefetch(tf.data.AUTOTUNE)


dataset_entrenamiento = crear_dataset(
    entrenamiento, mezclar=True
)

dataset_validacion = crear_dataset(validacion)

dataset_prueba = crear_dataset(prueba)


# ==========================================
# 4. CONSTRUIR MODELO CON API FUNCIONAL
# ==========================================

entrada = tf.keras.Input(
    shape=(128, 128, 3),
    name="imagen"
)

capa = tf.keras.layers.Conv2D(
    32, (3, 3), activation="relu", padding="same"
)(entrada)

capa = tf.keras.layers.MaxPooling2D()(capa)

capa = tf.keras.layers.Conv2D(
    64, (3, 3), activation="relu", padding="same"
)(capa)

capa = tf.keras.layers.MaxPooling2D()(capa)

capa = tf.keras.layers.Conv2D(
    128, (3, 3), activation="relu", padding="same"
)(capa)

capa = tf.keras.layers.GlobalAveragePooling2D()(capa)

capa = tf.keras.layers.Dense(
    64, activation="relu"
)(capa)

capa = tf.keras.layers.Dropout(0.3)(capa)

salida = tf.keras.layers.Dense(
    numero_clases,
    activation="softmax",
    name="clasificacion"
)(capa)

modelo = tf.keras.Model(
    inputs=entrada,
    outputs=salida,
    name="clasificador_reciclaje_funcional"
)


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

print("\nINICIANDO ENTRENAMIENTO FUNCIONAL...")

historial = modelo.fit(
    dataset_entrenamiento,
    validation_data=dataset_validacion,
    epochs=EPOCAS
)


# ==========================================
# 7. EVALUAR CON DATOS DE PRUEBA
# ==========================================

print("\nEVALUACIÓN DEL MODELO")

perdida, precision = modelo.evaluate(dataset_prueba)

print(f"Pérdida de prueba: {perdida:.4f}")
print(f"Precisión de prueba: {precision * 100:.2f}%")


# ==========================================
# 8. GUARDAR MODELO Y CATEGORÍAS
# ==========================================

ruta_modelo = MODELOS / "modelo_funcional.keras"

modelo.save(ruta_modelo)

ruta_clases = MODELOS / "clases_funcional.json"

with open(ruta_clases, "w", encoding="utf-8") as archivo:
    json.dump(clases, archivo, ensure_ascii=False, indent=4)


# ==========================================
# 9. GUARDAR HISTORIAL
# ==========================================

historial_df = pd.DataFrame(historial.history)

ruta_historial = RESULTADOS / "historial_funcional.csv"

historial_df.to_csv(
    ruta_historial,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 10. RESUMEN FINAL
# ==========================================

tiempo = time.perf_counter() - inicio

print("\nRESUMEN FINAL")
print("Modelo guardado:", ruta_modelo)
print("Categorías guardadas:", ruta_clases)
print("Historial guardado:", ruta_historial)
print(f"Precisión de prueba: {precision * 100:.2f}%")
print(f"Tiempo de ejecución: {tiempo:.2f} segundos")

print("\nENTRENAMIENTO FUNCIONAL FINALIZADO")
