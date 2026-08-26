import pandas as pd
import calendar
import random

# ==============================
# 🔧 Configuración
# ==============================
archivo_entrada = "Datos_Historicos/pizzas_agosto_2025_extraido.xlsx"
archivo_salida = "Datos_Historicos/pizzas_agosto_2025_relleno_random.xlsx"
anio = 2025
mes = 8  # Agosto

# ==============================
# 📥 Cargar los datos
# ==============================
print("📊 Cargando archivo:", archivo_entrada)
df = pd.read_excel(archivo_entrada)

# Asegurarse de que las columnas sean strings
df.columns = df.columns.astype(str)

# Columnas de los días (1–31)
dias = [str(i) for i in range(1, 32)]

# ==============================
# 📈 Calcular día de la semana
# ==============================
dias_semana = {str(d): calendar.weekday(anio, mes, d) for d in range(1, 32)}

# ==============================
# 🧠 Rellenar con variación aleatoria
# ==============================
df_relleno = df.copy()

for idx, row in df.iterrows():
    producto = row["Producto"]

    # Tomar solo los días con valores > 0
    valores_validos = [row[d] for d in dias if row[d] > 0]
    if not valores_validos:
        promedio = 1
    else:
        promedio = sum(valores_validos) / len(valores_validos)

    for d in dias:
        valor_actual = row[d]
        dia_semana = dias_semana[d]

        if valor_actual == 0:
            # Factor base aleatorio entre 0.8 y 1.2 para generar variabilidad natural
            factor_random = random.uniform(0.8, 1.2)

            # Aumentar ventas los fines de semana
            if dia_semana in [4, 5, 6]:  # viernes, sábado, domingo
                factor_semana = random.uniform(1.3, 1.8)
            else:
                factor_semana = random.uniform(0.7, 1.1)

            # Calcular nuevo valor
            nuevo_valor = promedio * factor_random * factor_semana

            # Redondear y asegurar mínimo 1
            df_relleno.at[idx, d] = max(1, int(round(nuevo_valor)))

# ==============================
# 💾 Guardar resultado
# ==============================
df_relleno.to_excel(archivo_salida, index=False)
print(f"✅ Archivo guardado correctamente en: {archivo_salida}")

# ==============================
# 📊 Mostrar resumen
# ==============================
print("\n🔹 Ejemplo de relleno aleatorio aplicado:")
print(df_relleno.head(10))
