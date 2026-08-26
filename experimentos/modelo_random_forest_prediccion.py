# modelo_randomforest_mejorado.py
import os
import pandas as pd
import numpy as np
from datetime import timedelta
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy.stats import randint, uniform

# -----------------------------
# Config
# -----------------------------
DATA_DIR = "Datos_Limpios"
FNAME = "ventas_unificadas_ORIGINAL.xlsx"
RUTA = os.path.join(DATA_DIR, FNAME)
DIAS_A_PREDECIR = 30
RANDOM_STATE = 42
MIN_DIAS_POR_CATEGORIA = 120  # ajustar según datos

# -----------------------------
# Helpers
# -----------------------------
def leer_y_limpiar(ruta):
    print(f"📥 Leyendo: {ruta}")
    df = pd.read_excel(ruta, engine="openpyxl")
    df = df.rename(columns=lambda c: str(c).strip())
    # Asegurarse nombres esperados
    assert set(["Fecha","Producto","Categoria","Cantidad"]).issubset(set(df.columns)), \
        f"Columnas faltantes en {ruta}. Columnas encontradas: {df.columns.tolist()}"
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df["Cantidad"] = pd.to_numeric(df["Cantidad"], errors="coerce").fillna(0)
    df["Categoria"] = df["Categoria"].astype(str).str.strip().str.upper()
    return df

def make_time_features(df):
    df = df.copy()
    df["dow"] = df["Fecha"].dt.dayofweek
    df["is_weekend"] = df["dow"].isin([4,5,6]).astype(int)
    df["weekofyear"] = df["Fecha"].dt.isocalendar().week.astype(int)
    df["month"] = df["Fecha"].dt.month
    df["is_month_start"] = df["Fecha"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["Fecha"].dt.is_month_end.astype(int)
    return df

def build_category_df(df, categoria):
    # Aggregar por fecha para la categoría (sum)
    df_cat = df[df["Categoria"] == categoria].groupby("Fecha", as_index=False)["Cantidad"].sum().sort_values("Fecha")
    # Garantizar secuencia diaria
    df_cat = df_cat.set_index("Fecha").asfreq("D", fill_value=0).reset_index()
    df_cat = make_time_features(df_cat)
    # lags y rolls
    for l in [1,7,14,30]:
        df_cat[f"lag_{l}"] = df_cat["Cantidad"].shift(l).fillna(0)
    for r in [7,14,30]:
        df_cat[f"roll_mean_{r}"] = df_cat["Cantidad"].shift(1).rolling(window=r, min_periods=1).mean().fillna(0)
    # last year same day (si hay >=365 dias)
    if len(df_cat) > 365:
        df_cat["lag_365"] = df_cat["Cantidad"].shift(365).fillna(0)
    # target transform
    df_cat["y"] = np.log1p(df_cat["Cantidad"])
    # drop rows with NaNs if any (after shifts)
    df_cat = df_cat.dropna().reset_index(drop=True)
    return df_cat

def time_series_cv_search(X, y, random_state=RANDOM_STATE, n_iter=50):
    """Randomized search with TimeSeriesSplit"""
    tscv = TimeSeriesSplit(n_splits=5)
    param_dist = {
        "rf__n_estimators": randint(200, 800),
        "rf__max_depth": randint(5, 20),
        "rf__min_samples_split": randint(2, 8),
        "rf__min_samples_leaf": randint(1, 5),
        "rf__max_features": uniform(0.3, 0.7)
    }
    pipe = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(random_state=random_state, n_jobs=-1))])
    rsearch = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        verbose=1,
        n_jobs=-1,
        random_state=random_state
    )
    rsearch.fit(X, y)
    return rsearch

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# -----------------------------
# Entrenamiento y pronóstico por categoría
# -----------------------------
def train_and_forecast_category(df_cat, dias_pred=DIAS_A_PREDECIR, use_search=True):
    df_feat = build_category_df(df_cat, df_cat["Categoria"].iloc[0]) if "Categoria" in df_cat.columns else build_category_df(df_cat, df_cat.columns)
    # FEATURES list
    feature_cols = [c for c in df_feat.columns if c not in ["Fecha","Cantidad","y"]]
    X = df_feat[feature_cols].values
    y = df_feat["y"].values  # log1p target

    # train/test split: usar últimos 14 días como test
    test_size = min(14, int(0.15*len(df_feat)))
    n_train = len(df_feat) - test_size
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    # hyperparam search or default
    if use_search and len(X_train) > 50:
        try:
            rsearch = time_series_cv_search(X_train, y_train, n_iter=40)
            model = rsearch.best_estimator_
        except Exception as e:
            print("⚠️ Error en búsqueda, se usa RF por defecto:", e)
            model = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(n_estimators=400, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1))])
            model.fit(X_train, y_train)
    else:
        model = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(n_estimators=400, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1))])
        model.fit(X_train, y_train)

    # evaluar en test (en escala log)
    y_pred_log = model.predict(X_test)
    mae_log, rmse_log, r2_log = evaluate(y_test, y_pred_log)

    # convertir predicciones a original (exp)
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred_log)
    mae_orig, rmse_orig, r2_orig = evaluate(y_test_orig, y_pred_orig)

    # Ahora generar forecast autoregresivo para dias_pred
    hist = df_feat.copy()
    preds = []
    for i in range(dias_pred):
        last = hist.iloc[-1]
        next_date = last["Fecha"] + timedelta(days=1)
        new = {
            "Fecha": next_date,
            "dow": next_date.dayofweek,
            "is_weekend": int(next_date.dayofweek in [4,5,6]),
            "weekofyear": next_date.isocalendar()[1],
            "month": next_date.month,
            "is_month_start": int(next_date.day == 1),
            "is_month_end": 0
        }
        # fill lags
        for l in [1,7,14,30]:
            if len(hist) > l:
                new[f"lag_{l}"] = hist["Cantidad"].iloc[-l]
            else:
                new[f"lag_{l}"] = hist["Cantidad"].mean()
        for r in [7,14,30]:
            new[f"roll_mean_{r}"] = hist["Cantidad"].iloc[-r:].mean() if len(hist) >= 1 else 0
        if "lag_365" in hist.columns:
            new["lag_365"] = hist["Cantidad"].iloc[-365] if len(hist) > 365 else hist["Cantidad"].mean()

        X_new = np.array([[ new[c] for c in feature_cols ]])
        y_new_log = model.predict(X_new)[0]
        y_new = max(0.0, np.expm1(y_new_log))
        # append to history (Cantidad in original scale)
        new_row = { **new, "Cantidad": y_new, "y": y_new_log }
        hist = pd.concat([hist, pd.DataFrame([new_row])], ignore_index=True)
        preds.append({"Fecha": next_date, "Pred": y_new})

    # Pack metrics (original scale)
    metrics = {
        "mae_log": float(mae_log), "rmse_log": float(rmse_log), "r2_log": float(r2_log),
        "mae": float(mae_orig), "rmse": float(rmse_orig), "r2": float(r2_orig)
    }
    df_preds = pd.DataFrame(preds)
    return model, feature_cols, df_preds, metrics

# -----------------------------
# Pipeline principal
# -----------------------------
def main():
    df = leer_y_limpiar(RUTA)
    categorias = sorted(df["Categoria"].dropna().unique())
    print("Categorias detectadas:", len(categorias), "->", categorias)

    resultados = []
    all_metrics = []
    for cat in categorias:
        print("\n🔹 Procesando:", cat)
        df_cat = df[df["Categoria"] == cat].copy()
        if len(df_cat) < MIN_DIAS_POR_CATEGORIA:
            print(f"⚠️ {cat}: datos insuficientes ({len(df_cat)} días). Se salta.")
            continue
        model, feat_cols, df_pred, metrics = train_and_forecast_category(df_cat, dias_pred=DIAS_A_PREDECIR, use_search=True)
        df_pred["Categoria"] = cat
        resultados.append(df_pred)
        metrics["Categoria"] = cat
        all_metrics.append(metrics)
        print(f"{cat} -> MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}, R2={metrics['r2']:.3f}")

    if resultados:
        df_total = pd.concat(resultados, ignore_index=True)
        df_total.to_excel("pronostico_randomforest_mejorado_noviembre.xlsx", index=False)
        pd.DataFrame(all_metrics).to_excel("metricas_randomforest_mejorado.xlsx", index=False)
        print("\n✅ Pronóstico guardado en 'pronostico_randomforest_mejorado_noviembre.xlsx'")
        print("✅ Métricas guardadas en 'metricas_randomforest_mejorado.xlsx'")
    else:
        print("⚠️ No se generaron pronósticos (ninguna categoría con datos suficientes).")

if __name__ == "__main__":
    main()
