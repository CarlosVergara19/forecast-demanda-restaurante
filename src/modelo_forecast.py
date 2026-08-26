"""
Pronóstico de demanda diaria por categoría.

Compara cuatro enfoques con un backtest de origen móvil (horizonte 30 días)
y usa el ganador de cada categoría para generar el pronóstico final:

  1. naive_semanal  -> se repite la última semana observada
  2. media_movil_7  -> valor constante = media de los últimos 7 días
  3. sarima         -> SARIMA(1,1,1)(1,1,1)[7]
  4. random_forest  -> RF sobre features de calendario, lags y medias móviles
  5. ensemble       -> mezcla de SARIMA y RF con pesos del fold anterior

Decisiones metodológicas relevantes:
  - Ninguna feature usa el valor del día que se predice (sin fuga de datos).
  - Las features se construyen con la MISMA función en entrenamiento y en
    predicción recursiva, para que no haya diferencias entre ambos momentos.
  - Los días de cierre (venta total del negocio = 0) se tratan como dato
    ausente, no como demanda nula.
  - Los pesos del ensemble se calculan con el error del fold ANTERIOR, nunca
    con el fold que se está evaluando.

Uso:
    python src/modelo_forecast.py
"""

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import randint, uniform
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ======================================================
# CONFIGURACIÓN
# ======================================================
RUTA_DATOS = os.path.join("data", "processed", "ventas_diarias.xlsx")
DIR_SALIDA = "outputs"
DIR_GRAFICOS = os.path.join("docs", "img")

HORIZONTE = 30          # días que se pronostican de una sola vez
N_FOLDS = 6             # ventanas de backtest (6 x 30 = 180 días evaluados)
RANDOM_STATE = 42
BUSQUEDA_ITERS = 20     # iteraciones del RandomizedSearchCV
EPS = 1e-9

# Modelos ordenados de más simple a más complejo. Un modelo complejo solo se
# elige si mejora al más simple por encima de MARGEN_MINIMO; si la diferencia
# es menor, no compensa el mantenimiento ni el riesgo de sobreajuste.
ORDEN_COMPLEJIDAD = ["naive_semanal", "media_movil_7", "sarima", "random_forest", "ensemble"]
MARGEN_MINIMO = 0.02    # 2 % de mejora en MAE

LAGS = [1, 2, 7, 14, 21, 28]
VENTANAS = [7, 14, 28]

os.makedirs(DIR_SALIDA, exist_ok=True)
os.makedirs(DIR_GRAFICOS, exist_ok=True)


# ======================================================
# CARGA Y PREPARACIÓN
# ======================================================
def cargar_datos(ruta):
    """Lee el dataset consolidado y valida su estructura."""
    df = pd.read_excel(ruta, engine="openpyxl")
    df.columns = df.columns.str.strip()

    requeridas = {"Fecha", "Categoria", "Cantidad"}
    if not requeridas.issubset(df.columns):
        raise ValueError(
            f"Faltan columnas. Se esperaban {requeridas}, hay {df.columns.tolist()}"
        )

    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df["Categoria"] = df["Categoria"].astype(str).str.strip().str.upper()
    df["Cantidad"] = pd.to_numeric(df["Cantidad"], errors="coerce").fillna(0)
    return df


def detectar_dias_cierre(df):
    """
    Días en los que el negocio no operó.

    Se detectan como los días en que la venta total (todas las categorías
    juntas) es cero. No se asume ninguna fecha en particular: si el negocio
    cierra otro día, la regla lo captura igual.
    """
    total_diario = df.groupby("Fecha")["Cantidad"].sum()
    return set(total_diario[total_diario == 0].index)


def serie_categoria(df, categoria, dias_cierre):
    """
    Serie diaria continua de una categoría.

    Los días de cierre quedan como NaN: no son demanda cero, son ausencia de
    operación. Se mantiene aparte una versión interpolada que solo se usa para
    calcular lags y medias móviles, nunca como objetivo de entrenamiento.
    """
    s = (
        df[df["Categoria"] == categoria]
        .groupby("Fecha")["Cantidad"]
        .sum()
        .asfreq("D", fill_value=0)
    )
    s[s.index.isin(dias_cierre)] = np.nan

    serie = pd.DataFrame({"Cantidad": s})
    serie["Cantidad_imp"] = serie["Cantidad"].interpolate().bfill().ffill()
    return serie


# ======================================================
# FEATURES  (misma función en entrenamiento y predicción)
# ======================================================
def construir_features(serie):
    """
    Construye la matriz de features a partir de la serie.

    Todas las columnas usan exclusivamente información anterior al día que se
    quiere predecir. En particular NO existe ninguna variable derivada de
    Cantidad[t]: esa era la fuga de datos de la versión anterior del proyecto.
    """
    df = serie.copy()
    y = df["Cantidad_imp"]
    idx = df.index

    # --- Calendario ---
    df["dow"] = idx.dayofweek
    df["es_finde"] = idx.dayofweek.isin([4, 5, 6]).astype(int)
    df["dia_mes"] = idx.day
    df["mes"] = idx.month
    df["semana_anio"] = idx.isocalendar().week.astype(int).values
    df["inicio_mes"] = idx.is_month_start.astype(int)
    df["fin_mes"] = idx.is_month_end.astype(int)

    # --- Rezagos: valores de días anteriores ---
    for l in LAGS:
        df[f"lag_{l}"] = y.shift(l)

    # --- Medias y desviaciones móviles (shift(1) => no incluyen el día actual) ---
    for v in VENTANAS:
        df[f"media_{v}"] = y.shift(1).rolling(v, min_periods=2).mean()
        df[f"std_{v}"] = y.shift(1).rolling(v, min_periods=2).std()

    # --- Media del mismo día de la semana en las últimas 4 semanas ---
    df["media_dow_4"] = (
        y.shift(1).rolling(28, min_periods=7).apply(lambda w: w[::-7].mean(), raw=True)
    )

    # --- Momentum: compara el pasado reciente contra el pasado medio.
    #     Usa lag_1 y lag_2, nunca el valor de hoy. ---
    df["ratio_lag1_media7"] = df["lag_1"] / (df["media_7"] + EPS)
    df["cambio_lag1_lag2"] = (df["lag_1"] - df["lag_2"]) / (df["lag_2"] + EPS)

    return df


COLS_NO_FEATURE = ["Cantidad", "Cantidad_imp"]


def matriz_xy(df_feat):
    """Separa features y objetivo, descartando filas sin objetivo o sin historia."""
    features = [c for c in df_feat.columns if c not in COLS_NO_FEATURE]
    valido = df_feat[features].notna().all(axis=1) & df_feat["Cantidad"].notna()
    X = df_feat.loc[valido, features]
    y = df_feat.loc[valido, "Cantidad"]
    return X, y, features


# ======================================================
# MODELOS
# ======================================================
def buscar_hiperparametros(X, y):
    """Búsqueda aleatoria con validación temporal. Se corre una sola vez por categoría."""
    grid = {
        "n_estimators": randint(200, 500),
        "max_depth": randint(4, 16),
        "min_samples_split": randint(2, 10),
        "min_samples_leaf": randint(1, 6),
        "max_features": uniform(0.3, 0.6),
    }
    busqueda = RandomizedSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=grid,
        n_iter=BUSQUEDA_ITERS,
        cv=TimeSeriesSplit(n_splits=3),
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    busqueda.fit(X, np.log1p(y))
    return busqueda.best_params_


def pronosticar_rf(serie_train, params, pasos):
    """
    Pronóstico recursivo a `pasos` días.

    Cada predicción se agrega a la serie y las features del día siguiente se
    recalculan con la MISMA función que se usó al entrenar. Así se elimina la
    diferencia entre cómo se arman las features al entrenar y al predecir.
    """
    X, y, features = matriz_xy(construir_features(serie_train))
    modelo = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)
    modelo.fit(X, np.log1p(y))

    serie = serie_train.copy()
    predicciones = []

    for _ in range(pasos):
        siguiente = serie.index[-1] + pd.Timedelta(days=1)
        serie.loc[siguiente] = [np.nan, np.nan]

        fila = construir_features(serie).iloc[[-1]][features]
        if fila.isna().any(axis=1).iloc[0]:
            fila = fila.fillna(X.iloc[-1])

        pred = max(0.0, float(np.expm1(modelo.predict(fila)[0])))
        predicciones.append(pred)

        # El valor predicho pasa a ser historia para el día siguiente
        serie.loc[siguiente, "Cantidad_imp"] = pred

    return np.array(predicciones), modelo, features


def pronosticar_sarima(serie_train, pasos):
    """SARIMA con estacionalidad semanal. Devuelve None si no converge."""
    try:
        modelo = SARIMAX(
            serie_train["Cantidad_imp"],
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        return np.clip(np.asarray(modelo.forecast(steps=pasos)), 0, None)
    except Exception:
        return None


def pronosticar_naive_semanal(serie_train, pasos):
    """Se repite la última semana completa observada. Es la heurística del negocio."""
    ultima_semana = serie_train["Cantidad_imp"].iloc[-7:].values
    return np.array([ultima_semana[i % 7] for i in range(pasos)])


def pronosticar_media_movil(serie_train, pasos):
    """Valor constante igual a la media de los últimos 7 días."""
    return np.repeat(serie_train["Cantidad_imp"].iloc[-7:].mean(), pasos)


# ======================================================
# MÉTRICAS
# ======================================================
def calcular_metricas(real, pred):
    """MAE y RMSE diarios, más el error del total del periodo (lo que importa para comprar)."""
    mask = ~np.isnan(real)
    real, pred = real[mask], pred[mask]
    if len(real) == 0:
        return dict(mae=np.nan, rmse=np.nan, error_total_pct=np.nan)

    total_real = real.sum()
    return dict(
        mae=mean_absolute_error(real, pred),
        rmse=float(np.sqrt(mean_squared_error(real, pred))),
        error_total_pct=100 * (pred.sum() - total_real) / (total_real + EPS),
    )


# ======================================================
# BACKTEST DE ORIGEN MÓVIL
# ======================================================
def backtest(serie, categoria):
    """
    Evalúa cada modelo en N_FOLDS ventanas consecutivas de HORIZONTE días.

    Es el escenario real de uso: pararse en un día, pronosticar 30 días
    hacia adelante sin ver nada de ese periodo, y comparar contra lo que pasó.
    """
    n = len(serie)
    resultados = []
    params = None
    pesos_previos = (0.5, 0.5)  # para el primer fold no hay información previa

    for fold in range(N_FOLDS):
        fin_train = n - (N_FOLDS - fold) * HORIZONTE
        if fin_train < 120:
            continue

        serie_train = serie.iloc[:fin_train]
        serie_test = serie.iloc[fin_train : fin_train + HORIZONTE]
        real = serie_test["Cantidad"].values

        if params is None:
            X, y, _ = matriz_xy(construir_features(serie_train))
            params = buscar_hiperparametros(X, y)
            print(f"   hiperparámetros RF: {params}")

        pred_rf, _, _ = pronosticar_rf(serie_train, params, HORIZONTE)
        pred_sar = pronosticar_sarima(serie_train, HORIZONTE)
        if pred_sar is None:
            pred_sar = pred_rf.copy()

        w_rf, w_sar = pesos_previos
        pronosticos = {
            "naive_semanal": pronosticar_naive_semanal(serie_train, HORIZONTE),
            "media_movil_7": pronosticar_media_movil(serie_train, HORIZONTE),
            "sarima": pred_sar,
            "random_forest": pred_rf,
            "ensemble": w_rf * pred_rf + w_sar * pred_sar,
        }

        for nombre, pred in pronosticos.items():
            resultados.append(
                dict(categoria=categoria, fold=fold + 1, modelo=nombre,
                     **calcular_metricas(real, pred))
            )

        # Los pesos del PRÓXIMO fold salen del error de ESTE fold.
        rmse_rf = calcular_metricas(real, pred_rf)["rmse"]
        rmse_sar = calcular_metricas(real, pred_sar)["rmse"]
        inv_rf, inv_sar = 1 / (rmse_rf + EPS), 1 / (rmse_sar + EPS)
        pesos_previos = (inv_rf / (inv_rf + inv_sar), inv_sar / (inv_rf + inv_sar))

    return pd.DataFrame(resultados), params, pesos_previos


# ======================================================
# ELECCIÓN DEL MODELO
# ======================================================
def elegir_modelo(mae_por_modelo):
    """
    Elige el modelo más simple que esté a menos de MARGEN_MINIMO del mejor.

    Sin esta regla, cualquier diferencia decimal a favor del modelo complejo lo
    convierte en ganador. En un negocio real, un modelo que mejora un 1 % no
    justifica el costo de mantenerlo frente a repetir la semana anterior.
    """
    mejor_mae = mae_por_modelo.min()
    umbral = mejor_mae * (1 + MARGEN_MINIMO)

    for modelo in ORDEN_COMPLEJIDAD:
        if modelo in mae_por_modelo and mae_por_modelo[modelo] <= umbral:
            return modelo
    return mae_por_modelo.idxmin()


# ======================================================
# GRÁFICO
# ======================================================
def graficar(serie, df_pred, categoria, modelo_ganador):
    plt.figure(figsize=(11, 4.5))
    plt.plot(serie.index, serie["Cantidad"], color="#4C72B0", lw=1, label="Histórico")
    plt.plot(df_pred["Fecha"], df_pred["Pronostico"], color="#C44E52", lw=2,
             marker="o", ms=3, label=f"Pronóstico ({modelo_ganador})")
    plt.axvline(serie.index.max(), color="gray", ls="--", alpha=0.6)
    plt.title(f"{categoria} — demanda diaria y pronóstico a {HORIZONTE} días")
    plt.ylabel("Unidades")
    plt.legend()
    plt.tight_layout()

    nombre = (categoria.lower().replace(" ", "_")
              .replace("ñ", "n").replace("á", "a").replace("é", "e")
              .replace("í", "i").replace("ó", "o").replace("ú", "u"))
    plt.savefig(os.path.join(DIR_GRAFICOS, f"pronostico_{nombre}.png"), dpi=140)
    plt.close()


# ======================================================
# SALIDA EN MARKDOWN
# ======================================================
def a_markdown(df):
    """Tabla en Markdown sin depender de tabulate, que no viene con pandas."""
    columnas = list(df.columns)
    lineas = ["| " + " | ".join(str(c) for c in columnas) + " |",
              "|" + "|".join(["---"] * len(columnas)) + "|"]
    for _, fila in df.iterrows():
        lineas.append("| " + " | ".join(str(v) for v in fila.values) + " |")
    return "\n".join(lineas)


# ======================================================
# MAIN
# ======================================================
def main():
    print(f"Leyendo {RUTA_DATOS}")
    df = cargar_datos(RUTA_DATOS)

    dias_cierre = detectar_dias_cierre(df)
    print(f"Días sin operación detectados: {len(dias_cierre)}")

    categorias = sorted(df["Categoria"].unique())
    todos_resultados, pronosticos_finales, resumen_eleccion = [], [], []

    for categoria in categorias:
        print(f"\n=== {categoria} ===")
        serie = serie_categoria(df, categoria, dias_cierre)

        if len(serie) < 120 + N_FOLDS * HORIZONTE:
            print("   historia insuficiente para el backtest, se omite")
            continue

        res, params, pesos = backtest(serie, categoria)
        todos_resultados.append(res)

        # Elección del modelo con criterio de parsimonia
        ranking = res.groupby("modelo")["mae"].mean()
        ganador = elegir_modelo(ranking)
        mae_ganador = ranking[ganador]
        mae_naive = ranking.get("naive_semanal", np.nan)
        mejora = 100 * (mae_naive - mae_ganador) / mae_naive

        print(f"   ganador: {ganador}  MAE={mae_ganador:.2f}  "
              f"(naive={mae_naive:.2f}, mejora {mejora:+.1f}%)")

        # Pronóstico final: se reentrena con TODA la historia disponible
        pred_rf, _, _ = pronosticar_rf(serie, params, HORIZONTE)
        pred_sar = pronosticar_sarima(serie, HORIZONTE)
        if pred_sar is None:
            pred_sar = pred_rf.copy()

        opciones = {
            "naive_semanal": pronosticar_naive_semanal(serie, HORIZONTE),
            "media_movil_7": pronosticar_media_movil(serie, HORIZONTE),
            "sarima": pred_sar,
            "random_forest": pred_rf,
            "ensemble": pesos[0] * pred_rf + pesos[1] * pred_sar,
        }

        fechas = pd.date_range(serie.index.max() + pd.Timedelta(days=1), periods=HORIZONTE)
        df_pred = pd.DataFrame({
            "Fecha": fechas,
            "Categoria": categoria,
            "Modelo": ganador,
            "Pronostico": np.round(opciones[ganador], 1),
        })
        pronosticos_finales.append(df_pred)
        graficar(serie, df_pred, categoria, ganador)

        resumen_eleccion.append(dict(
            categoria=categoria, modelo_elegido=ganador,
            mae=round(mae_ganador, 2), mae_naive=round(mae_naive, 2),
            mejora_vs_naive_pct=round(mejora, 1),
            total_pronosticado=int(round(opciones[ganador].sum())),
        ))

    if not todos_resultados:
        print("\nNo se generó ningún pronóstico.")
        return

    # ---------- Guardado ----------
    detalle = pd.concat(todos_resultados, ignore_index=True)
    detalle.to_csv(os.path.join(DIR_SALIDA, "backtest_detalle.csv"), index=False)

    resumen = (detalle.groupby(["categoria", "modelo"])[["mae", "rmse"]]
               .mean().round(2).reset_index())
    resumen.to_csv(os.path.join(DIR_SALIDA, "backtest_resumen.csv"), index=False)

    eleccion = pd.DataFrame(resumen_eleccion)
    eleccion.to_csv(os.path.join(DIR_SALIDA, "modelo_por_categoria.csv"), index=False)

    pd.concat(pronosticos_finales, ignore_index=True).to_excel(
        os.path.join(DIR_SALIDA, "pronostico.xlsx"), index=False
    )

    # ---------- Tabla lista para pegar en el README ----------
    tabla = resumen.pivot(index="categoria", columns="modelo", values="mae")
    orden = ["naive_semanal", "media_movil_7", "sarima", "random_forest", "ensemble"]
    tabla = tabla[[c for c in orden if c in tabla.columns]]

    print("\n" + "=" * 70)
    print("MAE promedio por categoría — backtest de "
          f"{N_FOLDS} ventanas de {HORIZONTE} días")
    print("=" * 70)
    print(tabla.round(2).to_string())
    print("\nTablas en Markdown para el README:\n")
    print(a_markdown(tabla.round(2).reset_index()))
    print()
    print(a_markdown(eleccion))
    print(f"\nArchivos generados en {DIR_SALIDA}/ y gráficos en {DIR_GRAFICOS}/")


if __name__ == "__main__":
    main()
