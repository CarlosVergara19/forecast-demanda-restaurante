# extraer_pizzas.py
import pandas as pd
import os

# --------------------------
# Configuración
# --------------------------
archivo_original = "Datos_Historicos/VentasProductoPorMes AGOSTO 2025.xlsx"
archivo_salida = "Datos_Historicos/pizzas_agosto_2025_extraido.xlsx"

# Lista de cabeceras/secciones que indican el fin de la sección "PIZZAS"
SECCIONES = {
    "BEBIDAS", "BEBIDAS BENEDETTO", "BEBIDAS GARDEL", "BEBIDAS SAN ANTONIO",
    "CHUZOPAN", "CHUZOPANS", "DESGRANADO", "DESGRANADOS",
    "HAMBURGUESAS", "LASAÑAS", "MENÚ NIÑOS", "MENU NIÑOS", "MENÚ NIÑOS",
    "PERROS CALIENTES", "PIZZAS DE AUTOR", "PIZZAS TRADICIONALES", "VARIADOS",
    "PIZZAS", "BEBIDAS", "ADICIONES"
}

# --------------------------
# Leer archivo (sin header porque la hoja viene "desordenada")
# --------------------------
print("📥 Leyendo:", archivo_original)
df = pd.read_excel(archivo_original, header=None, dtype=str)

# Normalizar la columna 0 a str y limpiar espacios
df[0] = df[0].fillna("").astype(str).str.strip()

# --------------------------
# Encontrar la fila donde aparece "PIZZAS" (insensible a mayúsculas)
# --------------------------
indices_pizzas = df[df[0].str.upper().str.contains(r"^PIZZAS\s*$", na=False)].index
if len(indices_pizzas) == 0:
    raise SystemExit("⚠️ No se encontró la palabra 'PIZZAS' exactamente en la primera columna. Revisa el archivo.")
fila_inicio = indices_pizzas[0] + 1  # empieza en la fila siguiente a "PIZZAS"
print(f"✅ 'PIZZAS' encontrada en la fila (0-index): {indices_pizzas[0]}, inicio de productos en: {fila_inicio}")

# --------------------------
# Recorrer filas desde fila_inicio hasta encontrar otra seccion (de SECCIONES)
# --------------------------
filas_prod = []
for i in range(fila_inicio, len(df)):
    celda = str(df.at[i, 0]).strip()
    if celda == "":
        # fila vacía -> podría ser fin, pero hay hojas con saltos; aquí continuamos
        continue

    # Si la celda en mayúsculas (sin signos extra) coincide con alguna sección conocida -> final
    celda_up = celda.upper()
    if celda_up in SECCIONES and i != indices_pizzas[0]:
        print(f"🔚 Se encontró nueva sección '{celda_up}' en fila {i}, finalizando extracción de pizzas.")
        break

    # Evitar capturar líneas que sean claramente sub-encabezados como "TOTAL" o "Noviembre"
    if celda_up in {"TOTAL", "MES", "NOVIEMBRE", "DICIEMBRE", "ENERO", "FEBRERO"}:
        continue

    # Si la celda parece un producto (no toda en mayúsculas o bien contiene '-' u otros signos)
    # Añadimos la fila como producto
    filas_prod.append(i)

if not filas_prod:
    raise SystemExit("⚠️ No se encontraron filas de productos bajo la sección 'PIZZAS' (revisa el archivo).")

print(f"ℹ️ Filas de productos detectadas: {len(filas_prod)} (desde {filas_prod[0]} hasta {filas_prod[-1]})")

# --------------------------
# Construir DataFrame de pizzas: asumimos que las columnas siguientes contienen los días 1..31
# --------------------------
# Tomamos la primera fila de productos para inferir cuántas columnas tiene la tabla de días
fila_ej = filas_prod[0]
num_cols = df.shape[1]

# Creamos nombres de columnas: Producto + '1'..'31' (pero si el archivo tiene menos columnas, se ajusta)
dias = [str(i) for i in range(1, 32)]
columnas_deseadas = ["Producto"] + dias
# Limitamos a las columnas reales que existen en el archivo (ej: a veces tienen 35 cols)
num_cols_reales = min(len(columnas_deseadas), num_cols)
columnas_reales = columnas_deseadas[:num_cols_reales]

# Extraer las filas y las primeras num_cols_reales columnas
df_pizzas = df.loc[filas_prod, list(range(num_cols_reales))].copy()
df_pizzas.columns = columnas_reales

# Limpiar nombres de producto (quitar dobles espacios)
df_pizzas["Producto"] = df_pizzas["Producto"].astype(str).str.strip()

# Convertir columnas de días a numérico (si existen)
for d in dias:
    if d in df_pizzas.columns:
        df_pizzas[d] = pd.to_numeric(df_pizzas[d].astype(str).str.replace(r"[^\d\.-]", "", regex=True), errors="coerce").fillna(0).astype(int)

# Guardar resultado
print("💾 Guardando archivo de pizzas extraído en:", archivo_salida)
df_pizzas.to_excel(archivo_salida, index=False)

print("✅ Extracción completada. Primeras filas:")
print(df_pizzas.head(15))
