"""
Unifica los nombres de producto del punto de venta.

Durante el año analizado el sistema del restaurante se reconfiguró varias veces
y el mismo producto quedó registrado con nombres distintos según el mes:

    Pizza Hawaiana -            (nov 2024 – feb 2025)
    Hawaiana -                  (mar 2025 – oct 2025)

    Brioche Angus - HAMBURGUESA (nov 2024 – jun 2025)
    Hamb Brioche Angus - .      (may 2025 – jul 2025)
    Brioche Angus. - HAMBURGUESA(ago 2025 – oct 2025)

Sin corregir esto, un mismo producto aparece como tres productos distintos y
cualquier análisis a nivel de producto queda mal. Este script aplica reglas
deterministas en lugar de un reemplazo manual, de modo que el proceso se puede
repetir cuando lleguen datos nuevos.

Nota: el pronóstico trabaja a nivel de CATEGORÍA, así que las cifras del modelo
no cambian. Lo que cambia es el conteo real de productos y la posibilidad de
hacer análisis por producto.

Genera además un archivo de revisión para verificar a mano que ninguna regla
haya unido dos productos que en realidad son distintos.

Uso:
    python src/normalizar_productos.py
"""

import os
import re
import sys
import unicodedata

import pandas as pd

ENTRADA = os.path.join("data", "privado", "ventas_unificadas.xlsx")
SALIDA = os.path.join("data", "privado", "ventas_normalizadas.xlsx")
REVISION = os.path.join("data", "privado", "revision_productos.csv")

# Prefijos que el punto de venta agregaba o quitaba según la configuración
PREFIJOS = r"^(PIZZA|HAMB|HAMBURGUESA)\.?\s+"

# Equivalencias que las reglas generales no alcanzan a resolver: singulares
# contra plurales y nombres que cambiaron de forma, no solo de formato.
EQUIVALENCIAS = {
    "LASAÑA POLLO Y CHAMPIÑONES": "LASAÑA POLLO Y CHAMPIÑON",
    "POLLO MIEL MOSTAZA": "MIEL MOSTAZA",
}

# El modificador indica la presentación. El sistema usó cuatro etiquetas
# distintas para decir lo mismo: hamburguesa sola.
MODIFICADORES = {
    "": "INDIVIDUAL",
    "HAMB": "INDIVIDUAL",
    "HAMBURGUESA": "INDIVIDUAL",
    "COMBO": "COMBO",
    "BOLLO": "BOLLO",
    "PAPAS": "PAPAS",
}


def sin_tildes(texto):
    """Quita tildes conservando la ñ, que sí distingue palabras."""
    texto = texto.replace("ñ", "\x00").replace("Ñ", "\x00")
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return texto.replace("\x00", "Ñ")


def limpiar(texto):
    """Mayúsculas, sin tildes, sin espacios repetidos y sin puntos finales."""
    texto = sin_tildes(str(texto)).upper()
    texto = re.sub(r"\s+", " ", texto).strip()
    return re.sub(r"[.\s]+$", "", texto)


def separar(producto):
    """
    Separa el nombre del producto de su modificador de presentación.

    El punto de venta usa ' - ' como separador, pero muchos registros terminan
    en ' -' sin nada después.
    """
    producto = str(producto).strip()
    if " - " in producto:
        base, modificador = producto.split(" - ", 1)
    elif producto.endswith(" -"):
        base, modificador = producto[:-2], ""
    else:
        base, modificador = producto, ""
    return limpiar(base), limpiar(modificador)


def canonizar(producto, categoria):
    """Devuelve el nombre unificado de un producto."""
    base, modificador = separar(producto)

    base = re.sub(PREFIJOS, "", base)
    base = re.sub(r"[.\s]+$", "", base)
    base = EQUIVALENCIAS.get(base, base)

    # Solo las hamburguesas distinguen individual de combo
    if categoria == "HAMBURGUESAS":
        modificador = MODIFICADORES.get(modificador, modificador)
    elif modificador in ("", "."):
        modificador = ""

    return f"{base} - {modificador}" if modificador else base


def main():
    if not os.path.exists(ENTRADA):
        sys.exit(f"No se encontró {ENTRADA}")

    df = pd.read_excel(ENTRADA, engine="openpyxl")
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Categoría": "Categoria"})

    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df["Categoria"] = df["Categoria"].astype(str).str.strip().str.upper()
    df["Producto"] = df["Producto"].astype(str).str.strip()
    df["Cantidad"] = pd.to_numeric(df["Cantidad"], errors="coerce").fillna(0)

    antes = df["Producto"].nunique()
    df["Producto_normalizado"] = [
        canonizar(p, c) for p, c in zip(df["Producto"], df["Categoria"])
    ]
    despues = df["Producto_normalizado"].nunique()

    # --- Archivo de revisión: qué se unió con qué ---
    revision = (
        df.groupby(["Categoria", "Producto_normalizado", "Producto"])
        .agg(dias=("Fecha", "nunique"),
             unidades=("Cantidad", "sum"),
             desde=("Fecha", "min"),
             hasta=("Fecha", "max"))
        .reset_index()
        .sort_values(["Categoria", "Producto_normalizado", "desde"])
    )
    grupos = revision.groupby(["Categoria", "Producto_normalizado"])["Producto"].transform("size")
    revision["nombres_unidos"] = grupos
    revision.to_csv(REVISION, index=False, encoding="utf-8-sig")

    # --- Verificación: las cantidades totales no pueden cambiar ---
    total_antes = df["Cantidad"].sum()
    salida = (
        df.groupby(["Fecha", "Producto_normalizado", "Categoria"], as_index=False)["Cantidad"]
        .sum()
        .rename(columns={"Producto_normalizado": "Producto"})
    )
    total_despues = salida["Cantidad"].sum()
    assert total_antes == total_despues, "La normalización alteró las cantidades"

    salida[["Fecha", "Producto", "Categoria", "Cantidad"]].to_excel(SALIDA, index=False)

    print(f"Productos antes:   {antes}")
    print(f"Productos después: {despues}")
    print(f"Filas: {len(df):,} -> {len(salida):,}")
    print(f"Unidades totales sin cambios: {int(total_antes):,}\n")

    print("Productos por categoría:")
    for cat, n in salida.groupby("Categoria")["Producto"].nunique().items():
        print(f"   {cat:<20} {n}")

    fusionados = revision[revision["nombres_unidos"] > 1]
    print(f"\n{fusionados['Producto_normalizado'].nunique()} productos se armaron "
          f"uniendo {len(fusionados)} nombres distintos.")
    print(f"Revisa {REVISION} para verificar que ninguna unión esté equivocada.")
    print(f"Dataset normalizado: {SALIDA}")


if __name__ == "__main__":
    main()
