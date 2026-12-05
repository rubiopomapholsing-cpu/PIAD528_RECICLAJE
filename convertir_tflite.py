
import tensorflow as tf
from pathlib import Path

# Rutas
ruta_modelo = Path("modelos/modelo_secuencial.keras")
ruta_salida = Path("modelos/modelo.tflite")

print("Cargando modelo...")
modelo = tf.keras.models.load_model(ruta_modelo)

print("Convirtiendo a TensorFlow Lite...")
convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)

modelo_tflite = convertidor.convert()

# Guardar modelo convertido
ruta_salida.parent.mkdir(parents=True, exist_ok=True)
ruta_salida.write_bytes(modelo_tflite)

print("\nCONVERSION COMPLETADA")
print("Archivo:", ruta_salida.resolve())
print("Tamaño:", round(len(modelo_tflite) / 1024, 2), "KB")
