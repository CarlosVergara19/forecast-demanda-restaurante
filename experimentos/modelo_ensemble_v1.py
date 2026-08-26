# modelo_ensemble_v1.py


import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import timedelta
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import randint, uniform

from statsmodels.tsa.statespace.sarimax import SARIMAX

# ----------------------
# Configuración
# ----------------------
DATA_DIR = "Datos_Limpios"
FNAME = "ventas_unificadas_ORIGINAL.xlsx"
RUTA_ARCHIVO = os.path.join(DATA_DIR, FNAME)
DIAS_A_PREDECIR = 30
RANDOM_STATE = 42
MIN_DIAS_POR_CATEGORIA = 120  
TEST_LAST_DAYS = 14            # tamaño de test para validar
RSEARCH_ITERS = 30             # iteraciones para RandomizedSearchCV

OUT_FORECAST = "pronostico_ensemble_noviembre.xlsx"
OUT_METRICS = "metricas_ensemble_por_categoria.xlsx"
PLOTS_DIR = "plots"

os.makedirs(PLOTS_DIR, exist_ok=True)

# ----------------------
# Funciones 
# ----------------------
def leer_datos(path):
    print(f"📥 Leyendo archivo: {path}")
    df = pd.read_excel(path, engine="openpyxl")
    df = df.rename(columns=lambda c: str(c).strip())
    expected = {"Fecha", "Producto", "Categoria", "Cantidad"}
    if not expected.issubset(set(df.columns)):
        raise ValueError(f"Columnas faltantes. Se esperaba al menos {expected}. Columnas encontradas: {df.columns.tolist()}")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df["Categoria"] = df["Categoria"].astype(str).str.strip().str.upper()
    df["Cantidad"] = pd.to_numeric(df["Cantidad"], errors="coerce").fillna(0)
    return df

def agregar_time_features(df):
    df = df.copy()
    df["dow"] = df["Fecha"].dt.dayofweek
    df["is_weekend"] = df["dow"].isin([4,5,6]).astype(int)  # viernes(4), sab(5), dom(6)
    df["weekofyear"] = df["Fecha"].dt.isocalendar().week.astype(int)
    df["month"] = df["Fecha"].dt.month
    df["is_month_start"] = df["Fecha"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["Fecha"].dt.is_month_end.astype(int)
    return df

def build_category_timeseries(df, categoria):
    # sumar por fecha (por si hay duplicados producto/fecha)
    df_cat = df[df["Categoria"] == categoria].groupby("Fecha", as_index=False)["Cantidad"].sum().sort_values("Fecha")
    # asegurar secuencia diaria
    df_cat = df_cat.set_index("Fecha").asfreq("D", fill_value=0).reset_index()
    df_cat = agregar_time_features(df_cat)
    # lags
    for l in [1,7,14,30]:
        df_cat[f"lag_{l}"] = df_cat["Cantidad"].shift(l).fillna(0)
    # rolling means 
    for r in [7,14,30]:
        df_cat[f"roll_mean_{r}"] = df_cat["Cantidad"].shift(1).rolling(window=r, min_periods=1).mean().fillna(0)
    # lag 365 si aplica
    if len(df_cat) > 365:
        df_cat["lag_365"] = df_cat["Cantidad"].shift(365).fillna(0)
    # target transform (log1p)
    df_cat["y_log"] = np.log1p(df_cat["Cantidad"])
    # drop NA (por shifts) - aunque llenamos, por seguridad
    df_cat = df_cat.dropna().reset_index(drop=True)
    return df_cat

def rf_time_series_search(X, y, n_iter=RSEARCH_ITERS, random_state=RANDOM_STATE):
    """ Randomized search con TimeSeriesSplit sobre pipeline (Scaler + RF) """
    tscv = TimeSeriesSplit(n_splits=5)
    pipe = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(random_state=random_state, n_jobs=-1))])
    param_dist = {
        "rf__n_estimators": randint(200, 800),
        "rf__max_depth": randint(6, 25),
        "rf__min_samples_split": randint(2, 8),
        "rf__min_samples_leaf": randint(1, 5),
        "rf__max_features": uniform(0.3, 0.9)
    }
    rsearch = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=n_iter, cv=tscv,
                                 scoring="neg_mean_absolute_error", n_jobs=-1, verbose=0, random_state=random_state)
    rsearch.fit(X, y)
    return rsearch.best_estimator_, rsearch.best_params_

def evaluate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred) if len(y_true)>1 else float("nan")
    return float(mae), float(rmse), float(r2)

def fit_sarimax_and_forecast(series, steps=30, seasonal_period=7):
    """Ajusta SARIMAX simple y devuelve predicciones; si falla devuelve None"""
    try:
        # modelo SARIMAX con estacionalidad semanal
        model = SARIMAX(series, order=(1,1,1), seasonal_order=(1,1,1,seasonal_period),
                        enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        pred = res.forecast(steps=steps)
        return pred, res
    except Exception as e:
        # fallback: no SARIMAX posible
        return None, None

def plot_results(df_hist, df_pred, categoria, outdir=PLOTS_DIR):
    plt.figure(figsize=(10,5))
    plt.plot(df_hist["Fecha"], df_hist["Cantidad"], label="Histórico")
    plt.plot(df_pred["Fecha"], df_pred["Pred_Ensemble"], label="Ensemble (RFC+SARIMAX)", marker='o')
    plt.axvline(df_hist["Fecha"].max(), color='gray', linestyle='--', alpha=0.6)
    plt.title(f"Predicción - {categoria}")
    plt.xlabel("Fecha")
    plt.ylabel("Cantidad")
    plt.legend()
    plt.tight_layout()
    fname = os.path.join(outdir, f"plot_{categoria.replace(' ','_')}.png")
    plt.savefig(fname, dpi=150)
    plt.close()

# ----------------------
# Entrenamiento por categoría
# ----------------------
def train_and_forecast_category(df, categoria, dias_forecast=DIAS_A_PREDECIR):
    df_cat = build_category_timeseries(df, categoria)
    n = len(df_cat)
    if n < 30:
        # Datos muy pocos -> fallback por promedio histórico diario por dow
        print(f"⚠️ {categoria}: datos insuficientes ({n} días). Usando fallback promedio por día de semana.")
        avg_by_dow = df_cat.groupby("dow")["Cantidad"].mean().to_dict()
        start = df_cat["Fecha"].max()
        preds = []
        for i in range(dias_forecast):
            fecha = start + timedelta(days=i+1)
            pred = avg_by_dow.get(fecha.dayofweek, df_cat["Cantidad"].mean())
            preds.append({"Fecha": fecha, "Categoria": categoria, "Pred_RF": pred, "Pred_SAR": pred, "Pred_Ensemble": pred})
        return pd.DataFrame(preds), {"mae_rf":None,"rmse_rf":None,"r2_rf":None,"mae_sar":None,"rmse_sar":None,"r2_sar":None,"mae_ens":None,"rmse_ens":None,"r2_ens":None}

    # Feature matrix for RF (excluir Fecha, Cantidad, y_log)
    feature_cols = [c for c in df_cat.columns if c not in ["Fecha","Cantidad","y_log"]]
    X_all = df_cat[feature_cols].values
    y_all_log = df_cat["y_log"].values
    # split train/test (últimos TEST_LAST_DAYS días para validación)
    test_size = min(TEST_LAST_DAYS, max(7, int(0.15*n)))
    n_train = n - test_size
    X_train, X_test = X_all[:n_train], X_all[n_train:]
    y_train_log, y_test_log = y_all_log[:n_train], y_all_log[n_train:]
    try:
        if len(X_train) > 50:
            model_rf, best_params = rf_time_series_search(X_train, y_train_log, n_iter=RSEARCH_ITERS)
        else:
            model_rf = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1))])
            model_rf.fit(X_train, y_train_log)
            best_params = {"default": True}
    except Exception as e:
        print("⚠️ Error al entrenar RF:", e)
        model_rf = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1))])
        model_rf.fit(X_train, y_train_log)
        best_params = {"fallback": True}

    # Predicción RF (en escala log)
    y_pred_log_rf = model_rf.predict(X_test)
    # convertir a escala original
    y_test_orig = np.expm1(y_test_log)
    y_pred_orig_rf = np.expm1(y_pred_log_rf)
    mae_rf, rmse_rf, r2_rf = evaluate_metrics(y_test_orig, y_pred_orig_rf)

    # Ajuste SARIMAX sobre la serie original (Cantidad)
    series = df_cat.set_index("Fecha")["Cantidad"]
    sar_pred, sar_model = fit_sarimax_and_forecast(series[:n_train], steps=test_size)
    if sar_pred is not None:
        y_pred_orig_sar = np.array(sar_pred)
        # evaluar SAR on test window
        mae_sar, rmse_sar, r2_sar = evaluate_metrics(y_test_orig, y_pred_orig_sar)
    else:
        # fallback SAR identical to RF predictions (in original scale)
        mae_sar, rmse_sar, r2_sar = (None, None, None)
        y_pred_orig_sar = y_pred_orig_rf.copy()

    # Ensemble weights: inverso del RMSE (si disponible), else 0.5/0.5
    # Usar rmse_rf y rmse_sar (si alguno None, asignar peso 0.5/0.5)
    if rmse_rf is None:
        w_rf = 0.5
    else:
        if rmse_sar is None:
            w_rf = 0.9
        else:
            # inverso proporcional
            inv_rf = 1.0/(rmse_rf + 1e-9)
            inv_sar = 1.0/(rmse_sar + 1e-9)
            w_rf = inv_rf / (inv_rf + inv_sar)
    w_sar = 1.0 - w_rf

    # validar ensemble en ventana de test
    y_pred_orig_ens = w_rf * y_pred_orig_rf + w_sar * y_pred_orig_sar
    mae_ens, rmse_ens, r2_ens = evaluate_metrics(y_test_orig, y_pred_orig_ens)

    # ============================
    # Forecast final para DIAS_A_PREDECIR (autoreg RF + SAR forecast)
    # ============================
    # 1) SARIMA forecast desde toda la serie
    sar_full_pred, _ = fit_sarimax_and_forecast(series, steps=dias_forecast)
    if sar_full_pred is not None:
        sar_full_pred = np.array(sar_full_pred)
    else:
        sar_full_pred = None

    # 2) RF autoregresivo: simular paso a paso usando las últimas filas de df_cat
    hist = df_cat.copy().reset_index(drop=True)
    preds_rf = []
    for i in range(dias_forecast):
        last = hist.iloc[-1]
        next_date = last["Fecha"] + timedelta(days=1)
        # construir dict de features para next_date
        new = {
            "Fecha": next_date,
            "dow": next_date.dayofweek,
            "is_weekend": int(next_date.dayofweek in [4,5,6]),
            "weekofyear": next_date.isocalendar()[1],
            "month": next_date.month,
            "is_month_start": int(next_date.day == 1),
            "is_month_end": 0
        }
        # lags (usamos hist "Cantidad" original)
        for l in [1,7,14,30]:
            if len(hist) >= l:
                new[f"lag_{l}"] = hist["Cantidad"].iloc[-l]
            else:
                new[f"lag_{l}"] = hist["Cantidad"].mean()
        for r in [7,14,30]:
            new[f"roll_mean_{r}"] = hist["Cantidad"].iloc[-r:].mean() if len(hist) >= 1 else 0
        if "lag_365" in hist.columns:
            new["lag_365"] = hist["Cantidad"].iloc[-365] if len(hist) > 365 else hist["Cantidad"].mean()

        # ordenar columnas de features como feature_cols
        feat_cols = [c for c in df_cat.columns if c not in ["Fecha","Cantidad","y_log"]]
        X_new = np.array([[ new.get(c, 0) for c in feat_cols ]])
        # predict log
        y_new_log = model_rf.predict(X_new)[0]
        y_new = float(np.expm1(y_new_log))
        if np.isnan(y_new) or y_new < 0:
            y_new = 0.0
        # append to hist as new row
        new_row = {c: new.get(c, 0) for c in feat_cols}
        new_row["Fecha"] = next_date
        new_row["Cantidad"] = y_new
        new_row["y_log"] = np.log1p(y_new)
        hist = pd.concat([hist, pd.DataFrame([new_row])], ignore_index=True)
        preds_rf.append(y_new)

    # 3) ensemble final: combinar preds_rf y sar_full_pred
    preds_sar_final = sar_full_pred if sar_full_pred is not None else np.array(preds_rf)
    preds_rf_final = np.array(preds_rf)
    # ensure same length
    if len(preds_sar_final) != dias_forecast:
        preds_sar_final = preds_rf_final.copy()

    preds_ensemble = w_rf * preds_rf_final + w_sar * preds_sar_final

    # empaquetar DataFrame de salida (fechas)
    last_date = df_cat["Fecha"].max()
    fechas = [last_date + timedelta(days=i+1) for i in range(dias_forecast)]
    df_out = pd.DataFrame({
        "Fecha": fechas,
        "Categoria": categoria,
        "Pred_RF": preds_rf_final,
        "Pred_SAR": preds_sar_final,
        "Pred_Ensemble": preds_ensemble
    })

    metrics = {
        "categoria": categoria,
        "mae_rf": mae_rf, "rmse_rf": rmse_rf, "r2_rf": r2_rf,
        "mae_sar": mae_sar, "rmse_sar": rmse_sar, "r2_sar": r2_sar,
        "mae_ens": mae_ens, "rmse_ens": rmse_ens, "r2_ens": r2_ens,
        "w_rf": w_rf, "w_sar": w_sar,
        "n_days": n
    }

    # plot
    try:
        hist_plot = df_cat[["Fecha","Cantidad"]].copy()
        plot_results(hist_plot, df_out, categoria)
    except Exception:
        pass

    return df_out, metrics

# ----------------------
# Proceso principal
# ----------------------
def main():
    df = leer_datos(RUTA_ARCHIVO)
    categorias = sorted(df["Categoria"].dropna().unique())
    print("🔹 Categorias encontradas:", len(categorias), "->", categorias)

    lista_preds = []
    lista_metrics = []

    for cat in categorias:
        print("\n⚙️ Entrenando/Pronosticando para:", cat)
        try:
            df_pred, metrics = train_and_forecast_category(df, cat, dias_forecast=DIAS_A_PREDECIR)
            lista_preds.append(df_pred)
            lista_metrics.append(metrics)
            print(f"{cat} -> RMSE_ens = {metrics['rmse_ens']:.2f} | MAE_ens = {metrics['mae_ens']:.2f} | w_rf={metrics['w_rf']:.2f}")
        except Exception as e:
            print(f"❌ Error procesando {cat}: {e}")

    if lista_preds:
        df_all = pd.concat(lista_preds, ignore_index=True)
        df_all.to_excel(OUT_FORECAST, index=False)
        pd.DataFrame(lista_metrics).to_excel(OUT_METRICS, index=False)
        print(f"\n✅ Pronósticos guardados en: {OUT_FORECAST}")
        print(f"✅ Métricas guardadas en: {OUT_METRICS}")
        print(f"📁 Gráficos guardados en: {PLOTS_DIR}/")
    else:
        print("⚠️ No se generaron pronósticos (ninguna categoría procesada).")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n⚠️ El proceso terminó con una advertencia no crítica: {e}")
