import pandas as pd
import calendar
from datetime import datetime

# ==============================
# 🔧 Configuración
# ==============================
archivo_entrada = "Datos_Historicos/pizzas_agosto_2025_extraido.xlsx"
archivo_salida = "Datos_Historicos/pizzas_agosto_2025_relleno.xlsx"
anio = 2025
mes = 8  # Agosto

# ==============================
# 📥 Cargar los datos
# ==============================
print("📊 Cargando archivo:", archivo_entrada)
df = pd.read_excel(archivo_entrada)

# Asegurarse de que los nombres de columnas sean strings
df.columns = df.columns.astype(str)

# Obtener los días del mes
dias = [str(i) for i in range(1, 32)]

# ==============================
# 📈 Calcular día de la semana
# ==============================
# Lunes=0 ... Domingo=6
dias_semana = {str(d): calendar.weekday(anio, mes, d) for d in range(1, 32)}

# ==============================
# 🧠 Rellenar los ceros
# ==============================
df_relleno = df.copy()

for idx, row in df.iterrows():
    producto = row["Producto"]

    # Promedio de los días con ventas > 0
    valores_validos = [row[d] for d in dias if row[d] > 0]
    if len(valores_validos) == 0:
        promedio = 1
    else:
        promedio = sum(valores_validos) / len(valores_validos)

    for d in dias:
        valor = row[d]
        if valor == 0:
            # Día de la semana (0=lunes, 6=domingo)
            dia_semana = dias_semana[d]
            # Factor de ajuste: más ventas en fin de semana
            if dia_semana in [4, 5, 6]:  # viernes, sábado, domingo
                nuevo_valor = int(round(promedio * 1.5))  # +50%
            else:
                nuevo_valor = int(round(promedio * 0.9))  # ligeramente menor
            df_relleno.at[idx, d] = max(1, nuevo_valor)

print("✅ Relleno completado. Guardando...")

# ==============================
# 💾 Guardar resultado
# ==============================
df_relleno.to_excel(archivo_salida, index=False)
print(f"📁 Archivo guardado correctamente en: {archivo_salida}")

# ==============================
# 👀 Mostrar resumen
# ==============================
print("\n🔹 Primeros productos con relleno aplicado:")
print(df_relleno.head(10))
