"""
Regenera las tablas del README a partir de los resultados ya guardados.

Sirve para no tener que volver a correr el backtest completo cada vez que se
quiere reformatear una tabla. Lee los CSV que produce modelo_forecast.py y
escribe las tablas en Markdown, listas para pegar.

Uso:
    python src/tablas_readme.py
"""

import os
import sys

import pandas as pd

DIR_SALIDA = "outputs"
ORDEN = ["naive_semanal", "media_movil_7", "sarima", "random_forest", "ensemble"]


def a_markdown(df):
    """Convierte un DataFrame a tabla Markdown sin depender de tabulate."""
    columnas = list(df.columns)
    lineas = ["| " + " | ".join(str(c) for c in columnas) + " |",
              "|" + "|".join(["---"] * len(columnas)) + "|"]
    for _, fila in df.iterrows():
        lineas.append("| " + " | ".join(str(v) for v in fila.values) + " |")
    return "\n".join(lineas)


def main():
    ruta_resumen = os.path.join(DIR_SALIDA, "backtest_resumen.csv")
    ruta_eleccion = os.path.join(DIR_SALIDA, "modelo_por_categoria.csv")

    for ruta in (ruta_resumen, ruta_eleccion):
        if not os.path.exists(ruta):
            sys.exit(f"Falta {ruta}. Ejecuta antes 'python src/modelo_forecast.py'.")

    # --- Tabla 1: MAE de cada enfoque por categoría ---
    resumen = pd.read_csv(ruta_resumen)
    tabla = resumen.pivot(index="categoria", columns="modelo", values="mae")
    tabla = tabla[[c for c in ORDEN if c in tabla.columns]].round(2).reset_index()
    tabla.columns.name = None

    # --- Tabla 2: modelo elegido ---
    eleccion = pd.read_csv(ruta_eleccion)

    salida = (
        "### MAE por enfoque\n\n" + a_markdown(tabla) +
        "\n\n### Modelo elegido por categoría\n\n" + a_markdown(eleccion) + "\n"
    )

    destino = os.path.join(DIR_SALIDA, "tablas_readme.md")
    with open(destino, "w", encoding="utf-8") as f:
        f.write(salida)

    print(salida)
    print(f"Guardado en {destino}")


if __name__ == "__main__":
    main()
