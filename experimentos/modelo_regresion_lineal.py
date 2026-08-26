# modelo_regresion_lineal.py

import os
import pandas as pd
import numpy as np
from datetime import timedelta
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ==============================
# 📂 CONFIGURACIÓN GENERAL
# ==============================
DATA_DIR = "Datos_Limpios"
FNAME = "ventas_unificadas_ORIGINAL.xlsx"
RUTA_ARCHIVO = os.path.join(DATA_DIR, FNAME)

DIAS_A_PREDECIR = 30  # Todo noviembre (30 días)
LAGS = [1, 7, 14, 30]
ROLLS = [7, 30]
ALPHAS = [0.1, 1.0, 10.0, 50.0]
MIN_DIAS = 90  # Mínimo 3 meses de datos por categoría para entrenar bien

# ==============================
# 🧩 FUNCIÓN PARA CREAR FEATURES
# ==============================
def crear_features(df):
    
    # Agrupar por Fecha y Categoria (clave para evitar duplicados)
    df = df.groupby(["Fecha", "Categoria"], as_index=False)["Cantidad"].sum()

    df_list = []
    for cat in df["Categoria"].unique():
        df_cat = df[df["Categoria"] == cat].copy()
        df_cat = df_cat.groupby("Fecha", as_index=False)["Cantidad"].sum().sort_values("Fecha")

        # Rellenar días faltantes con 0
        df_cat = df_cat.set_index("Fecha").asfreq("D", fill_value=0).reset_index()
        df_cat["Categoria"] = cat
        df_list.append(df_cat)

    df_full = pd.concat(df_list, ignore_index=True)

    # Variables temporales
    df_full["dow"] = df_full["Fecha"].dt.dayofweek
    df_full["is_weekend"] = df_full["dow"].isin([4, 5, 6]).astype(int)  # viernes-domingo
    df_full["month"] = df_full["Fecha"].dt.month

    # Crear lags y rolling means
    df_full = df_full.sort_values(["Categoria", "Fecha"]).reset_index(drop=True)
    for l in LAGS:
        df_full[f"lag_{l}"] = df_full.groupby("Categoria")["Cantidad"].shift(l).fillna(0)

    for r in ROLLS:
        df_full[f"roll_mean_{r}"] = (
            df_full.groupby("Categoria")["Cantidad"]
            .shift(1)
            .rolling(window=r, min_periods=1)
            .mean()
            .reset_index(0, drop=True)
            .fillna(0)
        )

    df_full["y"] = df_full["Cantidad"]
    return df_full

# ==============================
# ⚙️ ENTRENAMIENTO DEL MODELO
# ==============================
def entrenar_modelo(df, categoria):
    df_cat = df[df["Categoria"] == categoria][["Fecha", "Categoria", "Cantidad"]].copy()
    if len(df_cat) < MIN_DIAS:
        print(f"⚠️ {categoria}: pocos datos ({len(df_cat)} días), se usará promedio.")
        return None, None, True

    df_feat = crear_features(df_cat)
    feature_cols = [c for c in df_feat.columns if c.startswith("lag_") or c.startswith("roll_mean_")] + ["dow", "is_weekend", "month"]
    train = df_feat.dropna()
    X = train[feature_cols].values
    y = train["y"].values

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=ALPHAS, cv=5))
    ])
    model.fit(X, y)

    # Evaluación rápida (últimos 14 días)
    test = train.iloc[-14:]
    X_test = test[feature_cols].values
    y_test = test["y"].values
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    print(f"   🔍 MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    return model, feature_cols, False

# ==============================
# 🔮 PREDICCIÓN A FUTURO
# ==============================
def predecir_noviembre(df, categoria, modelo, feature_cols, fallback):
    df_cat = df[df["Categoria"] == categoria][["Fecha", "Categoria", "Cantidad"]].copy()
    df_feat = crear_features(df_cat)
    ultima_fecha = df_feat["Fecha"].max()
    hist = df_feat.copy()

    preds = []
    for i in range(DIAS_A_PREDECIR):
        fecha = ultima_fecha + timedelta(days=i + 1)
        dow = fecha.dayofweek
        is_weekend = int(dow in [4, 5, 6])
        month = fecha.month

        if fallback:
            avg_by_dow = df_feat.groupby("dow")["Cantidad"].mean().to_dict()
            pred = avg_by_dow.get(dow, df_feat["Cantidad"].mean())
        else:
            # Generar nueva fila con features
            for l in LAGS:
                hist[f"lag_{l}"] = hist["Cantidad"].shift(l).fillna(0)
            for r in ROLLS:
                hist[f"roll_mean_{r}"] = hist["Cantidad"].shift(1).rolling(window=r, min_periods=1).mean().fillna(0)

            last_row = hist.iloc[-1:].copy()
            new_features = {"dow": dow, "is_weekend": is_weekend, "month": month}
            for l in LAGS:
                new_features[f"lag_{l}"] = last_row[f"lag_{l}"].values[0]
            for r in ROLLS:
                new_features[f"roll_mean_{r}"] = last_row[f"roll_mean_{r}"].values[0]

            X_new = np.array([[new_features[c] for c in feature_cols]])
            pred = float(modelo.predict(X_new)[0])

        pred = max(0, pred)
        preds.append({"Fecha": fecha, "Categoria": categoria, "Predicción": round(pred, 2)})

        # Añadir predicción al histórico para que el modelo sea autoregresivo
        nueva_fila = pd.DataFrame({"Fecha": [fecha], "Cantidad": [pred]})
        hist = pd.concat([hist, nueva_fila]).reset_index(drop=True)

    return pd.DataFrame(preds)

# ==============================
# 🚀 PROCESO PRINCIPAL
# ==============================
def main():
    print("📥 Cargando datos históricos...")
    df = pd.read_excel(RUTA_ARCHIVO, engine="openpyxl")

    # Normalizar nombres de columnas (quita tildes y pasa a minúsculas)
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.normalize('NFKD')
        .str.encode('ascii', errors='ignore')
        .str.decode('ascii')
        .str.lower()
    )

    # Renombrar columnas a formato estándar
    df = df.rename(columns={"fecha": "Fecha", "categoria": "Categoria", "cantidad": "Cantidad"})
    df["Fecha"] = pd.to_datetime(df["Fecha"])

    if not {"Fecha", "Categoria", "Cantidad"}.issubset(df.columns):
        raise ValueError("El archivo debe tener las columnas: Fecha, Categoria y Cantidad.")

    categorias = df["Categoria"].dropna().unique()
    print(f"🔹 Se encontraron {len(categorias)} categorías.")

    resultados = []
    log = []

    for cat in categorias:
        print(f"\n🔸 Entrenando modelo para: {cat}")
        modelo, features, fallback = entrenar_modelo(df, cat)
        df_pred = predecir_noviembre(df, cat, modelo, features, fallback)
        resultados.append(df_pred)
        info = "PROMEDIO" if fallback else "RIDGE"
        log.append((cat, info))

    df_total = pd.concat(resultados)
    df_total.to_excel("pronostico_noviembre_2025.xlsx", index=False)
    pd.DataFrame(log, columns=["Categoria", "Método"]).to_excel("log_entrenamiento.xlsx", index=False)

    print("\n✅ Proyección completada y guardada como 'pronostico_noviembre_2025.xlsx'")
    print("📄 Log de categorías guardado como 'log_entrenamiento.xlsx'")

# ==============================
if __name__ == "__main__":
    main()
