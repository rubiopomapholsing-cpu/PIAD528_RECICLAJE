
import cv2
import tensorflow as tf
import numpy as np
import sys
import time
from pathlib import Path

RUTA_MODELO = "modelos/modelo.tflite"
CLASES = ["metal", "papel", "plastico"]
TAMANO = (128, 128)

def clasificar_imagen(ruta_imagen):
    if not Path(ruta_imagen).is_file():
        print("ERROR: La imagen no existe:", ruta_imagen)
        return

    imagen = cv2.imread(ruta_imagen)

    if imagen is None:
        print("ERROR: No se pudo leer la imagen.")
        return

    # OpenCV BGR -> RGB
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    imagen = cv2.resize(imagen, TAMANO)

    # Normalización
    imagen = imagen.astype(np.float32) / 255.0
    imagen = np.expand_dims(imagen, axis=0)

    # Cargar intérprete TFLite
    interprete = tf.lite.Interpreter(model_path=RUTA_MODELO)
    interprete.allocate_tensors()

    entrada = interprete.get_input_details()
    salida = interprete.get_output_details()

    inicio = time.perf_counter()

    interprete.set_tensor(entrada[0]["index"], imagen)
    interprete.invoke()

    predicciones = interprete.get_tensor(salida[0]["index"])

    tiempo = (time.perf_counter() - inicio) * 1000

    indice = int(np.argmax(predicciones[0]))
    confianza = float(predicciones[0][indice]) * 100

    print("\n===== RESULTADO =====")
    print("Imagen:", ruta_imagen)
    print("Residuo:", CLASES[indice].upper())
    print(f"Confianza: {confianza:.2f}%")
    print(f"Tiempo de inferencia: {tiempo:.2f} ms")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python clasificar_tflite.py ruta_de_imagen")
    else:
        clasificar_imagen(sys.argv[1])
