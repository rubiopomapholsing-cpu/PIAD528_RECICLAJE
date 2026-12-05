
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

inicio = time.time()

# Crear carpeta de resultados
os.makedirs("resultados", exist_ok=True)

# Cargar datos
ruta_csv = "resultados/mediciones_papel.csv"
df = pd.read_csv(ruta_csv)

# Separar variables
X = df[["cantidad_hojas"]]
y = df["peso_g"]

# Separar entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Crear y entrenar modelo
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# Realizar predicciones
predicciones = modelo.predict(X_test)

# Calcular métricas
mse = mean_squared_error(y_test, predicciones)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predicciones)

print("\n===== REGRESIÓN LINEAL SIMPLE =====")
print(f"Cantidad de datos: {len(df)}")
print(f"Datos de entrenamiento: {len(X_train)}")
print(f"Datos de prueba: {len(X_test)}")
print(f"Pendiente: {modelo.coef_[0]:.4f}")
print(f"Intercepto: {modelo.intercept_:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")

# Crear tabla de predicciones
resultados = pd.DataFrame({
    "cantidad_hojas": X_test["cantidad_hojas"].values,
    "peso_real_g": y_test.values,
    "peso_predicho_g": np.round(predicciones, 2)
})

resultados["error_g"] = np.round(
    resultados["peso_real_g"] - resultados["peso_predicho_g"], 2
)

ruta_predicciones = "resultados/predicciones_regresion.csv"
resultados.to_csv(ruta_predicciones, index=False)

print("\n===== PREDICCIONES =====")
print(resultados.to_string(index=False))

# Crear gráfica
plt.figure(figsize=(9, 6))

plt.scatter(
    X_train["cantidad_hojas"], y_train,
    label="Entrenamiento", marker="o"
)

plt.scatter(
    X_test["cantidad_hojas"], y_test,
    label="Valores reales de prueba", marker="x"
)

# Dibujar recta de regresión
x_linea = np.linspace(
    X["cantidad_hojas"].min(),
    X["cantidad_hojas"].max(),
    100
).reshape(-1, 1)

y_linea = modelo.predict(x_linea)

plt.plot(x_linea, y_linea, label="Recta de regresión")

plt.title("Regresión lineal: cantidad de hojas y peso")
plt.xlabel("Cantidad de hojas")
plt.ylabel("Peso (gramos)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

ruta_grafico = "resultados/regresion_lineal.png"
plt.savefig(ruta_grafico, dpi=150)
plt.close()

# Guardar métricas
ruta_metricas = "resultados/metricas_regresion.txt"

with open(ruta_metricas, "w", encoding="utf-8") as archivo:
    archivo.write("RESULTADOS DE REGRESIÓN LINEAL\n")
    archivo.write("Datos de peso simulados\n")
    archivo.write(f"MSE: {mse:.4f}\n")
    archivo.write(f"RMSE: {rmse:.4f}\n")
    archivo.write(f"R2: {r2:.4f}\n")
    archivo.write(f"Pendiente: {modelo.coef_[0]:.4f}\n")
    archivo.write(f"Intercepto: {modelo.intercept_:.4f}\n")

fin = time.time()

print("\n===== ARCHIVOS GENERADOS =====")
print(ruta_predicciones)
print(ruta_grafico)
print(ruta_metricas)
print(f"\nTiempo de ejecución: {fin - inicio:.2f} segundos")
print("\nRegresión lineal finalizada correctamente.")
