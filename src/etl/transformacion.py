import pandas as pd
import glob
import os
import re
from datetime import datetime

# 📁 Carpeta donde están los archivos .xlsx
carpeta = "Datos_Historicos"

# 📌 Diccionario para convertir meses a número
meses_map = {
    "ENERO": 1, "FEBRERO": 2, "MARZO": 3, "ABRIL": 4, "MAYO": 5, "JUNIO": 6,
    "JULIO": 7, "AGOSTO": 8, "SEPTIEMBRE": 9, "OCTUBRE": 10, "NOVIEMBRE": 11, "DICIEMBRE": 12
}

# 🚫 Categorías que no queremos conservar
CATEGORIAS_EXCLUIR = [
    "ADICIONES",
    "ADICIONES BENEDETTO",
    "ADICIONES COMIDA RAPIDA"
    "ACOMPAÑANTES"
    "ADICIONES PIZZAS"
]

# 📝 Lista para acumular todos los registros
df_total = []

# 🔁 Iterar sobre todos los archivos Excel en la carpeta
for archivo in glob.glob(os.path.join(carpeta, "*.xlsx")):
    nombre_archivo = os.path.basename(archivo)

    # Ignorar archivos temporales de Excel (~$)
    if nombre_archivo.startswith("~$"):
        continue

    print(f"📄 Procesando: {nombre_archivo}")

    # Extraer mes y año del nombre del archivo
    match = re.search(r"(\w+)\s+(\d{4})", nombre_archivo)
    if not match:
        print(f"⚠️ No se pudo extraer mes/año de {nombre_archivo}")
        continue

    mes_texto, anio = match.groups()
    mes_texto = mes_texto.upper()
    mes_num = meses_map.get(mes_texto)
    anio = int(anio)

    # Leer el archivo Excel
    df_raw = pd.read_excel(archivo, header=None)
    df_raw = df_raw.dropna(how="all").reset_index(drop=True)

    categoria_actual = None
    registros = []

    for i, row in df_raw.iterrows():
        celda = str(row[0]).strip()

        # Detectar categoría
        if celda.isupper() and len(celda) > 2:
            categoria_actual = celda
            continue

        # Si es un producto válido
        if categoria_actual and celda and celda.lower() != "nan":
            producto = celda

            # Iterar sobre columnas de días (exceptuando Totales)
            for col_idx in range(1, len(row)-2):
                dia = col_idx
                cantidad = row[col_idx]

                # Verificar que la fecha es válida
                try:
                    fecha = pd.Timestamp(anio, mes_num, dia)
                except ValueError:
                    continue

                # Verificar que la cantidad es un número (int o float), y no texto como 'Total'
                if pd.notna(cantidad):
                    try:
                        cantidad_num = int(float(cantidad))
                    except (ValueError, TypeError):
                        continue  # Ignorar filas no numéricas

                    registros.append({
                        "Fecha": fecha,
                        "Producto": producto,
                        "Categoría": categoria_actual,
                        "Cantidad": cantidad_num
                    })


    # Agregar registros del mes al total
    if registros:
        df_mes = pd.DataFrame(registros)
        df_total.append(df_mes)

# 🧠 Unir todos los meses
if df_total:
    df_final = pd.concat(df_total, ignore_index=True)

    # 🚫 Filtrar categorías no deseadas
    df_final = df_final[~df_final["Categoría"].isin(CATEGORIAS_EXCLUIR)]

    # 📊 Agrupar para evitar duplicados: sumar cantidades por Fecha + Producto + Categoría
    df_final = df_final.groupby(["Fecha", "Producto", "Categoría"], as_index=False)["Cantidad"].sum()

    # 📝 Guardar en Excel final (con timestamp para evitar errores de bloqueo)
    nombre_salida = f"ventas_unificadas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    df_final.to_excel(nombre_salida, index=False)
    print(f"✅ Archivo '{nombre_salida}' generado correctamente con {len(df_final)} registros.")

    print("🪄 Ejemplo de registros consolidados:")
    print(df_final.head(15))

else:
    print("⚠️ No se generaron registros. Revisa los archivos de origen.")
