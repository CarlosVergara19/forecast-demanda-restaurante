# Predicción de demanda diaria por categoría en un restaurante

**Pronóstico a 30 días de las unidades vendidas por categoría de producto, validado con backtest de origen móvil y entregado como dashboard en Power BI.**

Caso real: un restaurante con 62 productos agrupados en 6 categorías. A partir de 12 meses de ventas diarias (nov 2024 – oct 2025) se construyó un pipeline que consolida los reportes mensuales del punto de venta, los depura, compara cinco enfoques de pronóstico y usa el mejor de cada categoría para proyectar el mes siguiente.

---

## El problema

El restaurante planificaba compras, producción y turnos mirando el mes anterior. Eso cuesta de dos formas: producto perdido cuando se sobreestima, y ventas que no ocurren cuando algo se agota. La pregunta del negocio no era *"¿cuánto vamos a vender?"* sino **"¿cuántas unidades de cada categoría vamos a vender cada día del próximo mes?"**, porque las compras de carne, masa y pan se hacen por separado y con distinto tiempo de anticipación.

---

## Datos

| | |
|---|---|
| Periodo | 1 nov 2024 – 31 oct 2025 (365 días) |
| Registros crudos | ~64.000 filas en 12 reportes mensuales de Excel |
| Registros tras depuración | 21.318 |
| Productos (tras unificar nombres) | 62 |
| Categorías | 6 |
| Granularidad | Fecha × Producto × Categoría × Cantidad |

> **Sobre la privacidad de los datos.** Los archivos originales pertenecen a la empresa y no se publican. El dataset de este repositorio conserva las cantidades reales, pero los nombres de producto están reemplazados por códigos (`src/anonimizar.py`): así las métricas publicadas son exactamente las que produce el código, y a la vez el repositorio no expone la carta ni la operación del cliente.

### Lo difícil de los datos

Los reportes mensuales no eran tablas: eran hojas de Excel diseñadas para imprimirse. Las categorías aparecen como títulos sueltos en la primera columna, los productos debajo, los días del mes como columnas 1–31, y entremedio hay subtotales, encabezados repetidos y filas en blanco.

![Formato del archivo de origen](docs/img/excel_origen.jpeg)

Buena parte del trabajo fue escribir un parser que recorre cada hoja fila por fila, detecta dónde empieza y termina cada sección, descarta lo que no es un producto, y convierte todo a formato largo: una fila por producto y día.

**El sistema renombró los productos tres veces durante el año.** El mismo plato aparece como `Pizza Hawaiana -` hasta febrero y como `Hawaiana -` desde marzo; las hamburguesas cambiaron de `Brioche Angus - HAMBURGUESA` a `Hamb Brioche Angus - .` y luego a `Brioche Angus. - HAMBURGUESA`. Sin corregirlo, el catálogo aparenta tener 123 productos cuando en realidad son 62, y cualquier análisis a nivel de producto queda partido en pedazos.

`src/normalizar_productos.py` resuelve esto con reglas deterministas —prefijos que aparecen y desaparecen, puntos finales, tildes, plurales, y cuatro etiquetas distintas para decir "hamburguesa sola"— en lugar de un reemplazo manual, de modo que el proceso se repite solo cuando lleguen datos nuevos. El script verifica que las unidades totales no cambien y genera un archivo de revisión para auditar a mano cada unión.

---

## Metodología

![Flujo del proyecto](docs/img/flujo.png)

**1. ETL.** Consolidación de los 12 archivos, unificación de los nombres de producto, exclusión de adiciones y bebidas (no se pronostican: se compran aparte y no siguen la demanda del plato) y agregación a serie diaria por categoría.

**2. Tratamiento de los días de cierre.** El 24 y el 31 de diciembre el restaurante no abrió. Registrar esos días como venta cero le enseña al modelo que existe demanda nula, que es falso. Se detectan automáticamente como los días en que la venta total del negocio es cero y se tratan como dato ausente.

**3. Features sin fuga.** Rezagos (1, 2, 7, 14, 21, 28 días), medias y desviaciones móviles (7, 14, 28), media del mismo día de la semana en las últimas 4 semanas, variables de calendario y dos indicadores de momentum. Todas se calculan con `shift(1)` o mayor: **ninguna usa el valor del día que se está prediciendo.**

**4. Cinco enfoques comparados**, del más simple al más complejo:

| Enfoque | Qué hace |
|---|---|
| `naive_semanal` | Repite la última semana observada. Es la heurística que ya usaba el restaurante. |
| `media_movil_7` | Valor constante igual al promedio de los últimos 7 días. |
| `sarima` | SARIMA(1,1,1)(1,1,1)[7], estacionalidad semanal. |
| `random_forest` | RF sobre las features anteriores, hiperparámetros por `RandomizedSearchCV` con `TimeSeriesSplit`. |
| `ensemble` | Mezcla de SARIMA y RF, ponderada por el error del fold anterior. |

**5. Validación: backtest de origen móvil.** Seis ventanas consecutivas de 30 días. En cada una el modelo se para en un día, pronostica los 30 siguientes de forma recursiva sin ver nada de ese periodo, y se compara contra lo que realmente pasó. Es el único esquema que mide lo que el modelo hace en producción.

**6. Elección con criterio de parsimonia.** Se elige el modelo más simple que quede a menos de un 2 % del mejor MAE. Un modelo que gana por un 1 % no compensa el costo de mantenerlo.

---

## Resultados

MAE promedio (unidades por día) sobre 6 ventanas de 30 días. En negrita el enfoque elegido en cada categoría:

| Categoría | naive_semanal | media_movil_7 | sarima | random_forest | ensemble |
|---|---|---|---|---|---|
| Pizzas | 36,52 | 47,73 | 31,10 | **28,12** | 28,21 |
| Desgranados | 15,07 | 19,92 | 14,37 | 13,93 | **13,48** |
| Hamburguesas | 14,58 | 16,92 | 14,69 | **13,21** | 13,50 |
| Lasañas | 14,56 | **11,02** | 28,64 | 11,96 | 14,84 |
| Chuzopán | 7,28 | 7,45 | 6,50 | **6,07** | 5,96 |
| Perros calientes | 5,53 | 5,71 | 5,08 | **4,17** | 4,41 |

| Categoría | Modelo elegido | MAE | MAE heurística actual | Mejora | Error relativo |
|---|---|---|---|---|---|
| Pizzas | random_forest | 28,12 | 36,52 | **23,0 %** | 20 % |
| Desgranados | ensemble | 13,48 | 15,07 | **10,5 %** | 34 % |
| Hamburguesas | random_forest | 13,21 | 14,58 | **9,4 %** | 43 % |
| Lasañas | media_movil_7 | 11,02 | 14,56 | **24,3 %** | 55 % |
| Chuzopán | random_forest | 6,07 | 7,28 | **16,6 %** | 37 % |
| Perros calientes | random_forest | 4,17 | 5,53 | **24,7 %** | 46 % |

### Lecturas del resultado

**El modelo gana en las seis categorías**, entre un 9 % y un 25 % frente a la heurística que ya usaba el restaurante. La ganancia es real pero moderada: no es un salto de magnitud.

**El Random Forest es el mejor enfoque en cuatro de seis categorías.** El ensemble solo aporta en Desgranados, y por un margen pequeño. Esto corrige la conclusión de la primera versión del proyecto, donde el ensemble se aplicaba a todas las categorías sin haberlo comprobado.

**SARIMA es el enfoque más débil.** Pierde contra el propio `naive_semanal` en Hamburguesas y se dispara a 28,64 en Lasañas, el doble del error de no hacer nada. Esa categoría tuvo un cambio de carta a finales de octubre —un plato salió y otro entró— y SARIMA, que asume una estructura estable, no absorbe ese quiebre.

**En Lasañas gana una media móvil de siete días.** Es la categoría de menor volumen y más ruido, y ahí la recomendación al negocio fue explícitamente **no** usar el modelo: un promedio simple funciona mejor y no requiere mantenimiento.

**La media móvil es mucho peor en las categorías grandes** (47,73 contra 36,52 en Pizzas). Al aplanar el valor pronosticado destruye el ciclo semanal, que es justamente la señal dominante del negocio.

**El error relativo importa tanto como el absoluto.** En Pizzas el error es del 20 % sobre un promedio de 142 unidades diarias, lo bastante ajustado para planificar compras. En Lasañas es del 55 % sobre 20 unidades: ahí el pronóstico diario no es accionable y solo sirve el agregado mensual.

### Dashboard

![Vista general del dashboard](docs/img/dashboard_general.jpeg)

![Comparativo noviembre 2024 vs 2025](docs/img/dashboard_comparativo.jpeg)

---

## Qué corregí de la primera versión

La versión entregada al cliente tenía dos problemas que encontré al revisar el proyecto después. Los dejo documentados porque encontrarlos fue la parte más útil del trabajo.

**Una fuga de datos.** Entre las features estaba el cambio porcentual del día actual, `(y_t − y_{t−1}) / y_{t−1}`. Ese valor se calcula *con* el dato que se quiere predecir, así que el modelo podía reconstruir el objetivo combinándolo con el rezago de un día. Al eliminarla, el MAE de una categoría pasó de 0,75 a 3,11 y el de otra de 3,14 a 7,26. Un R² de 0,92 en la serie diaria de un restaurante era demasiado bueno para ser cierto, y no lo era.

**La validación medía un escenario más fácil que el uso real.** El Random Forest se evaluaba un día hacia adelante con rezagos verdaderos, pero en producción pronostica 30 días alimentándose de sus propias predicciones. Las métricas describían un problema que el modelo nunca resuelve. El backtest de origen móvil corrige eso.

**Ensemble impuesto en vez de comparado.** La versión anterior combinaba siempre los dos modelos. Midiendo bien, el ensemble no gana en todas las categorías. Ahora los cinco enfoques compiten y gana el que corresponda en cada caso.

**Datos rellenados de forma sintética.** Un mes tenía la categoría Pizzas incompleta en el sistema del cliente y se completó estimando los días vacíos a partir del promedio del producto y un factor de fin de semana. Es defendible para no perder un mes entero de historia, pero sesga ese periodo al alza y el modelo lo aprende. Los scripts están en `src/etl/` y marcados como tales.

---

## Próximos pasos

- [ ] Contrastar el pronóstico de noviembre 2025 contra las ventas reales de ese mes
- [ ] Variables exógenas: festivos colombianos, promociones, clima — es la "X" de SARIMAX, que aquí no se aprovechó
- [ ] Intervalos de predicción, no solo el valor puntual: para decidir una compra importa más el escenario alto que el promedio
- [ ] Probar LightGBM y un modelo global multi-categoría en lugar de seis modelos independientes
- [ ] Automatizar la carga mensual y el refresco del dashboard

---

## Estructura

```
data/processed/          dataset anonimizado, listo para ejecutar
src/etl/                 parser de los Excel del punto de venta
src/normalizar_productos.py  unifica los nombres renombrados por el POS
src/anonimizar.py        genera la versión publicable del dataset
src/tablas_readme.py     regenera las tablas de este README
src/modelo_forecast.py   backtest, selección de modelo y pronóstico
experimentos/            versiones anteriores, documentadas
outputs/                 métricas y pronóstico generados
docs/img/                gráficos y capturas del dashboard
dashboard/               archivo .pbix
```

## Cómo ejecutarlo

```bash
git clone https://github.com/<usuario>/forecast-demanda-restaurante.git
cd forecast-demanda-restaurante

python -m venv .venv
.venv\Scripts\activate          # Linux / Mac: source .venv/bin/activate
pip install -r requirements.txt

python src/modelo_forecast.py
```

Genera `outputs/backtest_resumen.csv`, `outputs/modelo_por_categoria.csv`, `outputs/pronostico.xlsx` y un gráfico por categoría en `docs/img/`. Tarda unos minutos: entrena seis modelos por categoría, uno por ventana de backtest.

**Stack:** Python 3.11 · pandas · scikit-learn · statsmodels · matplotlib · Power BI

---

## Contexto

Proyecto desarrollado durante mi práctica profesional de Ingeniería de Sistemas. Los datos pertenecen a la empresa y se publican anonimizados con su autorización.

**Carlos Andrés Vergara Jiménez** — Ingeniero de Sistemas, enfocado en analítica de datos.

[LinkedIn](https://www.linkedin.com/in/carlos-andr%C3%A9s-vergara-jim%C3%A9nez-06386b243/)
