
from pathlib import Path
import random
import platform
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# ==========================================
# 1. CONFIGURACIÓN DEL PROYECTO
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datos"
RESULTS_DIR = BASE_DIR / "resultados"

RESULTS_DIR.mkdir(exist_ok=True)

CLASES = ["papel", "plastico", "metal"]
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}

SEMILLA = 42
CANTIDAD_PRUEBA = 5

inicio = time.perf_counter()

registros = []
rng = random.Random(SEMILLA)


# ==========================================
# 2. LECTURA Y CLASIFICACIÓN DE IMÁGENES
# ==========================================

print("INICIANDO PREPARACIÓN DE DATOS")
print("=" * 45)

for clase in CLASES:

    carpeta = DATA_DIR / clase

    if not carpeta.exists():
        raise FileNotFoundError(
            f"No se encontró la carpeta: {carpeta}"
        )

    archivos = sorted([
        archivo for archivo in carpeta.iterdir()
        if archivo.is_file()
        and archivo.suffix.lower() in EXTENSIONES
    ])

    imagenes_validas = []

    for archivo in archivos:
        try:
            with Image.open(archivo) as imagen:
                ancho, alto = imagen.size
                matriz = np.array(imagen.convert("RGB"))

                imagenes_validas.append({
                    "archivo": archivo,
                    "ancho": ancho,
                    "alto": alto,
                    "forma": matriz.shape
                })

        except Exception as error:
            print(f"Imagen no válida: {archivo.name} - {error}")

    if len(imagenes_validas) < CANTIDAD_PRUEBA:
        raise ValueError(
            f"La clase {clase} necesita al menos "
            f"{CANTIDAD_PRUEBA} imágenes válidas."
        )

    rng.shuffle(imagenes_validas)

    archivos_prueba = {
        item["archivo"]
        for item in imagenes_validas[:CANTIDAD_PRUEBA]
    }

    for item in imagenes_validas:

        archivo = item["archivo"]

        grupo = (
            "prueba"
            if archivo in archivos_prueba
            else "entrenamiento"
        )

        registros.append({
            "nombre_archivo": str(
                archivo.relative_to(BASE_DIR)
            ),
            "clase": clase,
            "ancho": item["ancho"],
            "alto": item["alto"],
            "grupo": grupo
        })

    print(
        f"{clase.capitalize()}: "
        f"{len(imagenes_validas)} imágenes válidas"
    )

    if clase == CLASES[0] and imagenes_validas:
        print(
            "Forma de una imagen en NumPy:",
            imagenes_validas[0]["forma"]
        )


# ==========================================
# 3. CREACIÓN DEL INVENTARIO CON PANDAS
# ==========================================

df = pd.DataFrame(registros)

ruta_csv = RESULTS_DIR / "inventario_imagenes.csv"

df.to_csv(
    ruta_csv,
    index=False,
    encoding="utf-8-sig"
)

print("\nINVENTARIO DE IMÁGENES")
print("=" * 45)
print(df.head(10).to_string(index=False))


# ==========================================
# 4. DISTRIBUCIÓN DE LOS DATOS
# ==========================================

distribucion = (
    df.groupby(["clase", "grupo"])
    .size()
    .unstack(fill_value=0)
)

print("\nDISTRIBUCIÓN POR CATEGORÍA")
print(distribucion)


# ==========================================
# 5. GRÁFICO CON MATPLOTLIB
# ==========================================

ax = distribucion.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)

ax.set_title("Distribución de imágenes por categoría")
ax.set_xlabel("Categoría de material reciclable")
ax.set_ylabel("Cantidad de imágenes")
ax.legend(title="Grupo")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

ruta_grafico = RESULTS_DIR / "distribucion_datos.png"

plt.savefig(ruta_grafico, dpi=150)

print(f"\nGráfico guardado en: {ruta_grafico}")

plt.show()


# ==========================================
# 6. INFORMACIÓN DEL PROCESADOR
# ==========================================

print("\nINFORMACIÓN DEL EQUIPO")
print("=" * 45)

print("Sistema operativo:", platform.system())
print("Procesador:", platform.processor() or platform.machine())
print("Procesamiento de imágenes: CPU")


# ==========================================
# 7. TIEMPO DE EJECUCIÓN
# ==========================================

fin = time.perf_counter()
tiempo = fin - inicio

print("\nRESUMEN FINAL")
print("=" * 45)
print("Total de imágenes:", len(df))
print("Archivo CSV:", ruta_csv)
print("Gráfico:", ruta_grafico)
print(f"Tiempo de ejecución: {tiempo:.4f} segundos")
print("\nPREPARACIÓN DE DATOS FINALIZADA")
