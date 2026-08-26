"""
Genera la versión publicable del dataset.

Los nombres de producto son la parte identificable de los datos: revelan la
carta del restaurante. Este script los reemplaza por códigos y guarda el
diccionario de equivalencias en un archivo local que queda fuera del control de
versiones, de modo que el proyecto sigue siendo reproducible internamente pero
el repositorio público no expone información del cliente.

Las cantidades se mantienen reales para que las métricas publicadas
correspondan a las que produce el código. Si el cliente prefiere que tampoco
salgan las cantidades, se activa FACTOR_ESCALA: todas las métricas de error
quedan multiplicadas por ese factor, pero las mejoras porcentuales frente a las
líneas base no cambian.

Uso:
    python src/anonimizar.py
"""

import os
import sys

import pandas as pd

# Se prefiere el archivo con los nombres ya unificados. Si no existe todavía,
# se usa el consolidado y se avisa, porque en ese caso los códigos de producto
# quedarán duplicados (el mismo plato con dos códigos distintos).
ENTRADA_NORMALIZADA = os.path.join("data", "privado", "ventas_normalizadas.xlsx")
ENTRADA_CRUDA = os.path.join("data", "privado", "ventas_unificadas.xlsx")
SALIDA = os.path.join("data", "processed", "ventas_diarias.xlsx")
MAPEO = os.path.join("data", "privado", "mapeo_productos.csv")

FACTOR_ESCALA = 1.0  # 1.0 = cantidades reales. Cambiar solo si el cliente lo pide.

# Categorías que no se pronostican: se compran aparte y no siguen la demanda
# del plato principal. Si el archivo de entrada aún las contiene, se descartan.
CATEGORIAS_EXCLUIDAS = {
    "ADICIONES", "ADICIONES BENEDETTO", "ADICIONES COMIDA RAPIDA",
    "ADICIONES PIZZAS", "ACOMPAÑANTES", "VARIADOS",
    "BEBIDAS", "BEBIDAS BENEDETTO", "BEBIDAS GARDEL", "BEBIDAS SAN ANTONIO",
}


def verificar_entrada(df):
    """
    Avisa si el archivo de entrada no parece el dataset depurado.

    Existen dos archivos parecidos en el proyecto: el consolidado crudo
    (~64.000 filas, incluye adiciones y bebidas, con ceros) y el depurado
    (~21.000 filas, solo las 6 categorías que se pronostican). El correcto
    es el segundo.
    """
    print(f"Filas leídas: {len(df):,}")
    print(f"Categorías encontradas: {sorted(df['Categoria'].unique())}")

    sobrantes = set(df["Categoria"].unique()) & CATEGORIAS_EXCLUIDAS
    if sobrantes:
        print(f"\nAviso: el archivo aún contiene {sorted(sobrantes)}.")
        print("Se descartan automáticamente.")

    if len(df) > 40_000:
        print("\nAviso: el archivo tiene muchas más filas de las esperadas.")
        print("Es posible que sea el consolidado crudo y no el depurado.")


def elegir_entrada():
    """Usa el dataset normalizado si existe; si no, avisa y usa el consolidado."""
    if os.path.exists(ENTRADA_NORMALIZADA):
        print(f"Entrada: {ENTRADA_NORMALIZADA} (nombres unificados)")
        return ENTRADA_NORMALIZADA

    if os.path.exists(ENTRADA_CRUDA):
        print(f"Entrada: {ENTRADA_CRUDA}")
        print("Aviso: no se encontró el dataset normalizado.")
        print("Ejecuta antes 'python src/normalizar_productos.py' para que un")
        print("mismo plato no quede con varios códigos distintos.\n")
        return ENTRADA_CRUDA

    sys.exit(
        f"No se encontró ni {ENTRADA_NORMALIZADA} ni {ENTRADA_CRUDA}.\n"
        "Copia el dataset depurado (4 columnas, ~21.000 filas) en data/privado/."
    )


def main():
    entrada = elegir_entrada()
    df = pd.read_excel(entrada, engine="openpyxl")
    df.columns = df.columns.str.strip()

    # El nombre de la columna varía entre archivos del proyecto
    df = df.rename(columns={"Categoría": "Categoria", "Producto ": "Producto"})

    requeridas = {"Fecha", "Producto", "Categoria", "Cantidad"}
    if not requeridas.issubset(df.columns):
        sys.exit(
            f"Faltan columnas. Se esperaban {sorted(requeridas)}, "
            f"hay {df.columns.tolist()}"
        )

    df["Categoria"] = df["Categoria"].astype(str).str.strip().str.upper()
    df["Producto"] = df["Producto"].astype(str).str.strip()
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df["Cantidad"] = pd.to_numeric(df["Cantidad"], errors="coerce").fillna(0)

    verificar_entrada(df)

    df = df[~df["Categoria"].isin(CATEGORIAS_EXCLUIDAS)]

    # Un código estable por producto, en orden alfabético, para que el
    # resultado sea idéntico entre ejecuciones.
    productos = sorted(df["Producto"].unique())
    mapeo = {p: f"P{i:03d}" for i, p in enumerate(productos, start=1)}
    df["Producto"] = df["Producto"].map(mapeo)

    if FACTOR_ESCALA != 1.0:
        df["Cantidad"] = (df["Cantidad"] * FACTOR_ESCALA).round().astype(int)

    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)

    df[["Fecha", "Producto", "Categoria", "Cantidad"]].to_excel(SALIDA, index=False)
    pd.DataFrame(
        {"producto_original": list(mapeo.keys()), "codigo": list(mapeo.values())}
    ).to_csv(MAPEO, index=False, encoding="utf-8-sig")

    print(f"\n{len(df):,} filas y {len(mapeo)} productos anonimizados")
    print(f"Rango de fechas: {df['Fecha'].min():%Y-%m-%d} a {df['Fecha'].max():%Y-%m-%d}")
    print(f"\nDataset publicable:  {SALIDA}")
    print(f"Equivalencias (privado, no se versiona):  {MAPEO}")


if __name__ == "__main__":
    main()
