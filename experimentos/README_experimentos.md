# Versiones anteriores

Estos scripts son el historial del proyecto. **No se ejecutan** y no forman parte del pipeline: se conservan porque documentan cómo evolucionó el enfoque y qué se descartó por el camino.

| Script | Qué fue | Por qué se descartó |
|---|---|---|
| `modelo_regresion_lineal.py` | Primera aproximación con RidgeCV | La serie tiene una estacionalidad semanal muy marcada y un modelo lineal sobre variables de calendario no la captura bien |
| `modelo_random_forest_prediccion.py` | Primer modelo de árboles | Base del enfoque final, pero sin validación temporal adecuada |
| `modelo_ensemble_v1.py` | Primera combinación RF + SARIMA | Pesos fijos, sin justificación empírica |
| `modelo_ensemble_v2.py` | Ensemble con winsorización y control de duplicados | Mejor limpieza, pero mantiene los problemas de validación |
| `modelo_ensemble_v4.py` | **Versión entregada al cliente** | Ver abajo |

## Por qué `modelo_ensemble_v4.py` no es el código válido

Fue la versión que se entregó, y funciona, pero al revisar el proyecto después aparecieron dos problemas serios:

**1. Fuga de datos.** Entre las features está `pct_change_1`, calculada como `(y_t − y_{t−1}) / y_{t−1}`. Ese valor usa el dato del día que se quiere predecir, así que el modelo puede reconstruir el objetivo combinándolo con `lag_1`. Las métricas que reporta ese script están infladas aproximadamente al doble.

**2. La validación no corresponde al uso real.** El Random Forest se evalúa un día hacia adelante usando rezagos verdaderos, pero en producción pronostica 30 días de forma recursiva alimentándose de sus propias predicciones. Además, en el bucle de pronóstico futuro `pct_change_1` se calcula con una fórmula distinta a la del entrenamiento, lo que introduce una diferencia entre cómo se arman las features al entrenar y al predecir.

Ambos problemas están corregidos en **`src/modelo_forecast.py`**, que además compara el modelo contra líneas base y elige el enfoque por categoría en lugar de imponer el ensemble.
