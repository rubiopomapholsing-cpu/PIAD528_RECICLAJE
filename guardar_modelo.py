
import tensorflow as tf
import os

ruta_modelo = "modelos/modelo_secuencial.keras"
ruta_salida = "modelos/modelo.h5"

modelo = tf.keras.models.load_model(ruta_modelo)
modelo.save(ruta_salida)

print("Modelo guardado correctamente:")
print(os.path.abspath(ruta_salida))
