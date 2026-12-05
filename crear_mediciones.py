
import os
import pandas as pd

os.makedirs("resultados", exist_ok=True)

datos = {
    "cantidad_hojas": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    "peso_g": [49, 101, 148, 203, 249, 302, 348, 405, 451, 498]
}

df = pd.DataFrame(datos)

df.to_csv("resultados/mediciones_papel.csv", index=False)

print("CSV actualizado correctamente.")
print("Datos simulados para la práctica:")
print(df.to_string(index=False))
