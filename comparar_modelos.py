
from pathlib import Path
import matplotlib.pyplot as plt

# Carpeta de resultados
BASE_DIR = Path(__file__).resolve().parent
RESULTADOS = BASE_DIR / "resultados"
RESULTADOS.mkdir(exist_ok=True)

# Resultados reales obtenidos
modelos = ["Secuencial", "Funcional"]
precision = [73.33, 53.33]

# Crear gráfico
plt.figure(figsize=(8, 5))

barras = plt.bar(modelos, precision)

plt.title("Comparación de modelos de clasificación")
plt.xlabel("Arquitectura")
plt.ylabel("Precisión de prueba (%)")
plt.ylim(0, 100)

for barra, valor in zip(barras, precision):
    plt.text(
        barra.get_x() + barra.get_width() / 2,
        valor + 2,
        f"{valor:.2f}%",
        ha="center"
    )

plt.tight_layout()

ruta = RESULTADOS / "comparacion_modelos.png"
plt.savefig(ruta, dpi=150)
plt.show()

print("Gráfico guardado en:", ruta)
