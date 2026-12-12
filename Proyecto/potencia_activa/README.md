# Pronóstico de potencia activa a 24 horas

**Proyecto:** predicción de la potencia activa del bloque universitario en una ventana grande: las próximas **24 horas**, con resolución **horaria**.

**Datos:** serie de 1 min del medidor 200 (red normal), agregada a 1 h. La serie está en `../data/processed/medidor200_1min.csv`.

> **Corrección 01-12-2026:** el `P` de la serie original está sesgado por un PF mal medido. El analizador nuevo, con la misma `S`, `I` y `V`, mide un PF ≈ 0,99 y una energía activa ≈ 2× mayor. La serie corregida y el modelo 24 h corregido están en [`CORRECCION_PF.md`](CORRECCION_PF.md). **Los resultados de las secciones 3–5 usan el target viejo y no son la escala real.**
>
> **Selección de modelo corregida:** se probaron 11 candidatos (climatología, Ridge, GBM, Random Forest, MLP). El **mejor modelo ML es el híbrido GBM** (media 0,237, holdout 0,213). La climatología es el baseline (mediana 0,218, holdout 0,198). La MLP directa es competitiva (0,233/0,233) pero pierde el holdout. Detalle en [`SELECCION_MODELO.md`](SELECCION_MODELO.md).

**Formulación matemática completa:** [`FORMULACION_MATEMATICA.md`](FORMULACION_MATEMATICA.md).

**Resumen ejecutivo (una página):** [`RESUMEN.md`](RESUMEN.md).

**Flujo completo del proyecto:** [`DIAGRAMA_PROYECTO.md`](DIAGRAMA_PROYECTO.md).

**Dashboard interactivo:** [`dashboard.py`](dashboard.py) — curvas de pronóstico, validación histórica y métricas del modelo. Ver [sección 12](#12-dashboard-interactivo-streamlit).

---

## 1. Qué se hizo

1. **Serie horaria.** Se agrega la potencia de 1 min a 1 h en hora local. Una hora con menos de 30 min de datos queda como faltante; no se imputa.
2. **Perfil y autocorrelación.** Se revisa el perfil horario por tipo de día y la ACF hasta 72 h.
3. **Dataset multipaso.** Para cada origen $t_0$ y horizonte $h=1,\dots,24$ se arma una fila con features del origen, features del objetivo y estacionalidad conocida.
4. **Modelos.** Persistencia, seasonal naive, climatología por hora/tipo de día, Ridge, Ridge con hora one-hot, GBM y un híbrido.
5. **Validación.** Rolling-origin por bloques de días: 5 folds; el modelo nunca ve el futuro del bloque de test.
6. **Modelo final.** Híbrido con residuo GBM regularizado; se guarda con la climatología para pronosticar días nuevos.
7. **Funcionalidad.** `forecast_day(historia, bundle)` devuelve las próximas 24 h, energía diaria, pico y hora del pico.
8. **Generalización.** Brecha train/test, etiquetas barajadas, curva de aprendizaje y ablación de features.

---

## 2. Datos

| Dato | Valor |
|---|---:|
| Horas totales | 1.113 |
| Horas válidas | 609 |
| Días con datos | 47 |
| Filas del dataset | 10.227 |
| Orígenes | 573 |
| Días con filas de target | 30 |
| Minutos faltantes de la serie de 1 min | 45,3 % |

La cobertura es la limitación principal: solo 609 horas válidas y 30 días con targets completos.

### Protocolo experimental

**Ventana:** 24 h hacia adelante, resolución 1 h. Para cada origen $t_0$ se predicen $P_{t_0+1},\dots,P_{t_0+24}$.

**Orígenes:** cada hora válida de la serie. Las ventanas se **solapan**: un mismo target puede aparecer en hasta 24 orígenes. Cada origen aporta hasta 24 filas (una por horizonte); por los huecos, el promedio es menor. El ejemplo del 17-11 usa el origen a medianoche solo para visualizar; el modelo se entrena y evalúa con todos los orígenes.

**Particiones:** 6 bloques cronológicos de días de origen. En el fold $k$ se entrena con los bloques $1,\dots,k$ y se evalúa con el bloque $k+1$. Sin shuffle.

| Fold | Días train | Días test | Orígenes train | Orígenes test | Filas train | Filas test | % train | % test | Test |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 5 | 5 | 75 | 82 | 1.029 | 1.338 | 43,5 | 56,5 | 10-18 a 10-23 |
| 2 | 10 | 5 | 157 | 120 | 2.367 | 2.880 | 45,1 | 54,9 | 10-24 a 10-28 |
| 3 | 15 | 5 | 277 | 99 | 5.247 | 1.758 | 74,9 | 25,1 | 10-29 a 11-04 |
| 4 | 20 | 5 | 376 | 94 | 7.005 | 1.212 | 85,3 | 14,7 | 11-05 a 11-13 |
| 5 | 25 | 5 | 470 | 103 | 8.217 | 2.010 | 80,3 | 19,7 | 11-14 a 11-18 |

**Holdout final:** los últimos 5 días de origen: 8.217 filas de train (80,3 %) y 2.010 de test (19,7 %).

**No hay un 80/20 fijo.** Cada fold tiene su propio tamaño; el primero tiene más test que train porque el bloque inicial tiene poca cobertura. Esa es la consecuencia de rolling-origin con datos parciales. Los porcentajes son sobre las filas del fold (train + test), no sobre el dataset completo.

---

## 3. Resultados

> **Aviso:** estos resultados usan el `P` viejo, sesgado por el PF. La versión corregida está en [`CORRECCION_PF.md`](CORRECCION_PF.md).

Mediana de 5 folds:

| Modelo | MAE (kW) | RMSE (kW) | Skill vs naive |
|---|---:|---:|---:|
| **Híbrido (climatología + GBM residual)** | **0,274** | **0,454** | **0,634** |
| Climatología | 0,298 | 0,477 | 0,574 |
| GBM | 0,307 | 0,474 | 0,600 |
| Ridge + hora one-hot | 0,774 | 1,016 | 0,182 |
| Ridge | 0,800 | 1,045 | 0,074 |
| Seasonal naive | 0,834 | 1,541 | 0,000 |
| Persistencia | 1,370 | 1,918 | −0,370 |

**Lectura honesta:**

- El **híbrido** es el mejor: MAE 0,274, RMSE 0,454, skill 0,634. Mejora ~8 % a la climatología y ~11 % al GBM.
- La **climatología** sigue siendo el mejor modelo individual; el **GBM solo** no la supera de forma clara.
- El ML aporta valor como **corrección del residuo** del perfil típico, no aprendiendo el perfil desde cero.
- Los **modelos lineales** quedan atrás: la hora como variable numérica o con one-hot no captura el perfil con la regularización usada.
- El **último fold es difícil**: test MAE 0,643, train 0,150, brecha 0,493. El mediano 0,274 no es uniforme; se reporta el rango.

### Error por horizonte

| Horizonte | Climatología | Híbrido | GBM | Seasonal naive |
|---:|---:|---:|---:|---:|
| 1 h | 0,353 | **0,330** | 0,465 | 0,795 |
| 6 h | 0,372 | **0,346** | 0,462 | 0,797 |
| 12 h | 0,384 | **0,361** | 0,503 | 0,802 |
| 18 h | 0,390 | **0,372** | 0,550 | 0,801 |
| 24 h | 0,397 | **0,379** | 0,555 | 0,810 |

El error crece con el horizonte en todos los modelos; el híbrido gana en todos los horizontes.

### Error de energía diaria

Para los días con al menos 20 h y origen a medianoche (13 días):

| Modelo | Error absoluto mediano | MAPE mediano |
|---|---:|---:|
| **Híbrido** | **3,6 kWh/día** | **2,2 %** |
| Climatología | 4,5 kWh/día | 3,0 % |

La energía diaria real media de esos días es **150,1 kWh**. El **11-16** es la excepción: 131,3 kWh reales vs 172,7 pronosticados (41,4 kWh, 31,6 %). Ese lunes fue **festivo nacional** (Independencia de Cartagena, trasladada al lunes por la Ley Emiliani): el bloque consumió como un domingo y el pronóstico lo marca como **desviación**, no como fallo del modelo. El **11-17** cierra en 155,9 kWh reales vs 150,4 pronosticados (−5,5 kWh, 3,5 %).

---

## 4. Modelo final y funcionalidad

**Modelo final:** híbrido con residuo GBM regularizado:

$$
\hat Y^{\text{hyb}}_{t_0+h} =
\hat Y^{\text{clim}}_{h,d} +
\hat r_\theta(x_{t_0},h),
\qquad
r=y-\hat Y^{\text{clim}}.
$$

La climatología aporta el perfil; el GBM corrige el residuo con features: rezagos 1/24/168 h, medias móviles 3/6/24 h, día anterior, semana anterior, calendario y Fourier.

El diagrama de flujo y la matemática de cada bloque están en [`DIAGRAMA_MODELO.md`](DIAGRAMA_MODELO.md).

**Entrenamiento:** todos los días menos los últimos 5. **Test:** últimos 5 días.

| Métrica | Valor |
|---|---:|
| MAE train | 0,150 kW |
| MAE test | 0,643 kW |
| Brecha train/test | 0,493 kW |
| RMSE test | 1,339 kW |

El último fold es difícil (11-14 a 11-18: fin de semana, 11-16 festivo, 11-18 parcial). El RMSE alto está dominado por el 11-16; el 11-17 se pronostica bien. Sin el 11-16, el MAE del híbrido baja a 0,212 kW y su R² sube a 0,961.

### Función `forecast_day`

`forecast.py` implementa:

```python
from forecast import forecast_day, summary_forecast

bundle = joblib.load("models/pronostico_24h.joblib")
hist = h["P"].loc[:"2026-11-16 23:00"]       # historia hasta el origen
fc = forecast_day(hist, bundle)               # 24 filas: target, P_hat, P_clim, resid_hat
summary_forecast(fc)
# {'energia_kwh': 172.74, 'pico_kw': 10.15, 'hora_pico': '2026-11-17 11:00'}
```

Demo del **17-11** (modelo entrenado hasta el 13-11, sin ver el 14-18):

- Pronóstico 24 h: **172,7 kWh**, pico **10,15 kW** a las **11:00**.
- Real 17-11 (21 h): **161,4 kWh**, pico **10,89 kW**.
- Pronóstico en las mismas 21 h: **156,0 kWh**, MAE **0,317 kW**.

La función devuelve la curva, la energía diaria, el pico y la hora del pico. Es la funcionalidad que se le entrega al cliente, no el notebook.

---

## 5. ¿Memoriza?

Cuatro controles sobre el modelo final:

| Prueba | Resultado |
|---|---|
| Brecha train/test | **0,493 kW** |
| Etiquetas barajadas (5 rep.) | MAE **1,274** vs baseline **1,271** |
| Curva de aprendizaje | test **0,784 → 0,631 → 0,643**; train **0,020 → 0,150** |
| Ablación | completo 0,643; sin `prev_day` 0,638; sin `prev_day/prev_week` 0,652; sin lags 0,644; sin calendario 0,635 |

**Lectura:**

- **No aprende ruido:** con etiquetas barajadas el MAE cae a la media (1,274 vs 1,271). Si memorizara, el test no caería al azar.
- **Mejora con datos:** el test baja de 0,784 a 0,631 al pasar de 5 a 15 días; después se estabiliza. El train sube de 0,020 a 0,150 (menos sobreajuste al crecer el dataset).
- **La brecha es real:** 0,493 kW. El modelo ajusta mejor el train que el test. Pero el 87,5 % de esa brecha se explica por el 16-11 (festivo): sin ese día, la brecha baja a 0,062 kW y el MAE test a 0,212 kW. No es un memorizador puro, pero tampoco generaliza perfecto. Se reporta.
- **La ablación es mixta:** quitar `prev_day` o el calendario mejora levemente el último fold; quitar `prev_day/prev_week` empeora. En un fold difícil, el efecto de las features es chico. La evidencia fuerte de que aprende es el shuffle y la curva, no la ablación.

La conclusión honesta: **el modelo no memoriza el ruido, pero tiene una brecha train/test que hay que decir**. El último fold es difícil; el mediano de 0,274 es el rendimiento típico, no el peor caso.

---

## 6. Ejemplo

En `reports/figures/01_ejemplo_24h.png` se muestra el pronóstico para el **17-11**, origen 00:00:

- el **híbrido** sigue la forma del día y corrige la climatología;
- la **climatología** sigue la forma del día;
- el **GBM** solo subestima la carga alta;
- el **seasonal naive** y el **Ridge** quedan planos.

El **primer lunes completo (10-19)** no se predice bien: el entrenamiento previo no tenía un día laboral representativo. Eso no es un defecto del modelo; es cobertura.

---

## 7. Interpretación

- La estacionalidad diaria es el predictor dominante. El ML no la supera desde cero; la supera como corrección del residuo.
- El **híbrido** es el resultado principal: perfil + corrección. El GBM solo no le gana a la climatología.
- La cobertura manda: 609 horas válidas, 45 % de minutos faltantes y solo 30 días con targets completos.
- El proyecto es un **MVP metodológico**: pipeline reproducible, baselines honestos, validación temporal, funcionalidad concreta y límites.

**Para mejorar:**

1. Más días continuos (3–6 meses) para que la climatología y el GBM tengan regímenes representativos.
2. Feriados y calendario académico (la palanca principal).
3. Pronóstico probabilístico con cuantiles (0,1/0,5/0,9) y pinball loss.
4. Comparación con SARIMA/ETS o STL.

---

## 8. Feriado 8-12-2026

El modelo sabe que el día es feriado y usa el **perfil de fin de semana**, sin residuo:

```text
24 h: 10,87 a 11,10 kW; energía 263,3 kWh
Pico: 11,10 kW a las 10:00
```

El 2026-12-08 (martes) y el 2027-12-08 (miércoles) dan prácticamente lo mismo porque la regla usa la misma celda de climatología para ambos.

```powershell
python analysis\forecast_holiday_dec8.py
```

Archivo: `reports/tables/01_feriado_8dic_24h.csv`.

La prueba prospectiva del 8-12 queda definida. Cuando existan datos hasta el 7-12:

```powershell
python analysis\prospective_test.py --date 2026-12-08 --train-end 2026-12-07
```

El script congela la historia en `--train-end`, pronostica las 24 h del día objetivo y, si el dato real ya existe, reporta energía, pico y MAE horario.

**Limitación:** con 25 días completos, la regla de feriado es un prior de climatología, no un aprendizaje. Se validó con el 16-11: 263,34 vs 262,91 kWh, error 0,43 kWh (0,16 %).

## 9. Archivos

| Archivo | Qué es |
|---|---|
| `01_forecast_potencia.ipynb` | Notebook ejecutado: serie corregida, híbrido, regla de feriado y backtest |
| `FORMULACION_MATEMATICA.md` | Formulación matemática completa, derivaciones y análisis |
| `DIAGRAMA_MODELO.md` | Diagrama de flujo del híbrido y matemática por bloque |
| `DIAGRAMA_PROYECTO.md` | Flujo completo del proyecto y ejemplo real |
| `reports/figures/05_flujo_proyecto.png` | Diagrama del flujo completo |
| `analysis/draw_project_flow.py` | Genera el diagrama del flujo completo |
| `COMPARACION_REDES.md` | Comparación híbrido GBM vs MLP |
| `reports/figures/02_flujo_hibrido.png` | Diagrama de flujo del híbrido |
| `reports/figures/03_comparacion_redes.png` | Comparación híbrido vs MLP |
| `analysis/draw_flow.py` | Genera el diagrama de flujo |
| `analysis/neural_comparison.py` | Entrena y evalúa híbrido vs MLP |
| `analysis/plot_neural_comparison.py` | Genera el gráfico comparativo |
| `reports/tables/01_comparacion_redes.csv` | Resultados por fold de la comparación |
| `build_notebook.py` | Genera y ejecuta el notebook |
| `forecast.py` | Función `forecast_day` y `summary_forecast` |
| `analysis/fold5_analysis.py` | R² por fold y descomposición del fold 5 |
| `data/processed/potencia_horaria.csv` | Serie horaria |
| `reports/tables/01_particiones.csv` | Particiones exactas |
| `reports/tables/01_metricas_folds.csv` | Métricas por fold |
| `reports/tables/01_resumen_modelos.csv` | Resumen de modelos |
| `reports/tables/01_mae_horizonte.csv` | MAE por horizonte |
| `reports/tables/01_generalizacion.csv` | Brecha y shuffle |
| `reports/tables/01_ablacion.csv` | Ablación de features |
| `reports/tables/01_learning_curve.csv` | Curva de aprendizaje |
| `reports/tables/01_importancia.csv` | Importancia del residuo |
| `reports/tables/01_r2_folds.csv` | R² por fold |
| `reports/tables/01_fold5_por_dia.csv` | MAE por día objetivo en el fold 5 |
| `reports/tables/01_fold5_sin_feriado.csv` | Fold 5 con y sin el 16-11 |
| `calendar_co.py` | Calendario de festivos Colombia 2026 y 2027 |
| `analysis/prospective_test.py` | Prueba prospectiva de 24 h del 8-12-2026 |
| `reports/figures/01_*.png` | Serie, perfil, ACF, error, ejemplo, curva e importancia |
| `models/pronostico_24h.joblib` | Bundle viejo: features, climatología, fallback y GBM del residuo |
| `CORRECCION_PF.md` | Corrección del target por el PF; resultados corregidos |
| `data/processed/medidor200_1min_corregido.csv` | Serie de 1 min corregida |
| `data/processed/potencia_horaria_corregida.csv` | Serie horaria corregida |
| `reports/tables/01_metricas_folds_corregido.csv` | MAE/RMSE por fold corregido |
| `reports/tables/01_resumen_corregido.csv` | Resumen 24 h corregido |
| `reports/tables/01_backtest_diario_24h.csv` | Backtest rolling diario del 24 h |
| `reports/tables/01_banda_horaria.csv` | σ y banda del 80 % por hora |
| `reports/tables/01_dataset_24h.csv` | Dataset supervisado completo: 14.878 filas con las 27 features |
| `reports/tables/01_dataset_24h_diccionario.csv` | Diccionario de columnas del dataset |
| `models/pronostico_24h_corregido.joblib` | Bundle 24 h: climatología corregida |
| `analysis/build_corrected_series.py` | Corrige el P viejo y une el tramo nuevo |
| `analysis/retrain_corrected_24h.py` | Reentrena el 24 h corregido |
| `analysis/build_corrected_24h_bundle.py` | Genera el bundle 24 h corregido |
| `analysis/backtest_daily_rolling.py` | Backtest rolling día por día del 24 h |
| `SELECCION_MODELO.md` | Selección de 11 modelos sobre la serie corregida |
| `analysis/model_selection_corrected.py` | Corre los 11 candidatos en los 5 folds |
| `analysis/plot_model_selection.py` | Genera el gráfico de selección |
| `reports/tables/01_seleccion_modelos_corregido.csv` | Resultados por fold de la selección |
| `reports/figures/04_seleccion_modelos.png` | Gráfico de selección de modelos |
| `analysis/forecast_holiday_dec8.py` | Perfil 24 h del feriado 8-12 (2026 y 2027) |
| `reports/tables/01_feriado_8dic_24h.csv` | Perfil horario de 24 h del feriado 8-12 |
| `EXOGENAS_Y_BENCHMARK.md` | Clima, feriados, benchmark RF/XGBoost e interpretabilidad |
| `analysis/exogenous_weather.py` | Open-Meteo, correlaciones y test con clima |
| `analysis/model_benchmark.py` | Benchmark híbrido / RF / XGBoost + SHAP |
| `analysis/rf_comparison.py` | Comparación inicial del RF |
| `analysis/rf_stability.py` | Estabilidad del RF entre semillas |
| `data/processed/clima_horario.csv` | Caché horario de Open-Meteo |
| `reports/tables/01_benchmark_modelos.csv` | MAE/RMSE por fold y modelo |
| `reports/tables/01_clima_correlaciones_horarias.csv` | Correlación del clima con el consumo |
| `analysis/consumption_index.py` | Índice de consumo esperado (hora + tipo + clima) |
| `reports/tables/01_indice_consumo.csv` | Índice, potencia observada y componentes |
| `reports/figures/07_indice_consumo.png` | Dispersión índice vs. real y una semana |
| `occupancy.py` | Horario de ocupación como recurso del modelo |
| `analysis/occupancy_check.py` | ¿La ocupación mejora el 24 h? |
| `analysis/occupancy_analysis.py` | Clima vs ocupación y horario de oficina |
| `data/recursos/horarios_s1_lelect.csv` | Ocupación horaria programada de las salas |
| `reports/tables/01_exogenas_comparacion.csv` | Tabla comparada de variables exógenas |
| `reports/tables/01_ocupacion_modelo.csv` | MAE por fold con y sin ocupación |
| `reports/figures/08_ocupacion.png` | Ocupación vs potencia y curva laboral |
| `alerts.py` | Avisos del día y envío por Telegram |
| `RAG.md` | RAG de recomendaciones con documentos oficiales |
| `RESUMEN.md` | Resumen ejecutivo de una página |
| `run_all.ps1` | Pipeline en un comando (núcleo y completo) |
| `data/README.md` | Cadena de datos y cómo actualizarla |
| `rag/sources.json` | Documentos oficiales indexados |
| `rag/ingest.py` | Descarga y fragmentación de los PDFs |
| `rag/retrieve.py` | Índice TF-IDF y búsqueda |
| `rag/suggest.py` | Medidas extraídas con cita |
| `rag/index/chunks.json` | Fragmentos indexados |
| `analysis/importance_bundle.py` | Importancia por permutación del bundle |
| `reports/tables/01_importancia_bundle.csv` | Importancia del GBM desplegado |
| `reports/figures/09_importancia_bundle.png` | Gráfico de importancia del bundle |
| `analysis/draw_animation.py` | Genera el GIF del proceso de predicción |
| `reports/figures/11_proceso_24h.gif` | GIF explicativo: origen, ventanas, climatología, corrección y resultado |
| `analysis/draw_matrix.py` | Materializa la matriz 24×27 de un día y el flujo posterior |
| `reports/figures/12_matriz_y_flujo.png` | Esquema: la matriz X, el flujo de predicción y el día resultante |
| `reports/tables/12_matriz_24x27.csv` | La matriz completa de un origen (24 filas × 27 features) |
| `reports/tables/12_flujo_prediccion.csv` | Climatología, corrección, pronóstico y banda por hora |
| `analysis/export_matrix_excel.py` | Exporta la matriz a Excel con color, flujo y gráfico |
| `reports/tables/12_matriz_24x27.xlsx` | Libro Excel: matriz coloreada, flujo del día y diccionario de features |
| `analysis/draw_gbm.py` | Diagrama del GBM: 150 árboles, árbol 1 y acumulación de la corrección |
| `reports/figures/13_gbm_arboles.png` | Esquema del boosting: matriz 24×27, árbol 1 con su camino y curva de acumulación |
| `analysis/boosting_curve.py` | Curva de árboles vs MAE en los 5 folds y validación interna del bundle |
| `reports/figures/14_arboles_curva.png` | Por qué 150 árboles: óptimo mediano y la curva interna que no dispara |
| `reports/tables/14_curva_arboles.csv` | MAE mediano, cuartiles y folds por número de árboles |
| `analysis/draw_boosting_gif.py` | GIF del boosting sobre un día no visto (27-11, modelo del fold 5) |
| `reports/figures/15_boosting_iteraciones.gif` | La curva pasando de la climatología a la predicción, árbol a árbol |
| `analysis/draw_boosting_long.py` | GIF hasta 600 árboles con el MAE del día en paralelo |
| `reports/figures/16_boosting_600.gif` | El mismo recorrido con tope de 600: dónde se aplana el MAE |
| `analysis/build_presentation.py` | Genera la presentación PPTX de 20 láminas |
| `reports/slides/presentacion_potencia_24h.pptx` | Presentación completa del proyecto, con notas del orador |
| `analysis/simulate_gap.py` | Rellena el hueco con remuestreo de días reales |
| `data/processed/potencia_horaria_simulada.csv` | Serie de trabajo, continua |
| `data/processed/potencia_horaria_simulada_flag.csv` | Respaldo con la marca de las horas rellenadas |
| `reports/tables/01_simulacion_dias.csv` | Origen y desfase de cada día simulado |
| `reports/tables/01_feriado_efecto.csv` | Energía media por tipo de día |
| `reports/figures/06_interpretabilidad.png` | Importancia por permutación |
| `dashboard.py` | Dashboard Streamlit: curvas, validación y modelo |
| `requirements.txt` | Dependencias para correr el dashboard |
| `.streamlit/config.toml` | Tema y configuración del dashboard |

## 10. Cómo correr

```powershell
cd repo\Proyecto\potencia_activa
.\run_all.ps1            # núcleo: serie, relleno, bundle, backtest y tests
.\run_all.ps1 -Full      # además: análisis, benchmark, RAG y notebook
```

Si PowerShell bloquea el script:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

Los pasos por separado:
python build_notebook.py
python forecast.py
python analysis\generalization_checks.py
python analysis\fold5_analysis.py
python analysis\daily_energy_error.py
python analysis\build_corrected_series.py
python analysis\retrain_corrected_24h.py
python analysis\build_corrected_24h_bundle.py
python analysis\model_selection_corrected.py
python analysis\plot_model_selection.py
python analysis\forecast_holiday_dec8.py
python analysis\backtest_daily_rolling.py
python analysis\draw_project_flow.py
# cuando existan datos hasta el 7-12:
# python analysis\prospective_test.py --date 2026-12-08 --train-end 2026-12-07
```

Para la interfaz:

```powershell
pip install -r requirements.txt
streamlit run dashboard.py
```

O abrir `01_forecast_potencia.ipynb` en Jupyter. El notebook ya está ejecutado con salidas.

## 11. Comparación con perceptrones (MLP)

> **Aviso:** esta comparación usó el `P` viejo (sesgado). En la serie corregida se probaron 11 modelos: el **mejor ML es el híbrido GBM** (media 0,237, holdout 0,213); la climatología es el baseline (0,218/0,198); la MLP directa es competitiva (0,233/0,233) pero pierde el holdout. Detalle en [`SELECCION_MODELO.md`](SELECCION_MODELO.md).

Se entrenó una MLP 64-32 con embeddings de hora/día, dropout 0.1, Adam y 150 épocas, en los mismos 5 folds. Resultados de MAE test:

| Modelo | Mediana | Media | RMSE mediana |
|---|---:|---:|---:|
| Híbrido GBM | 0,274 | 0,358 | 0,454 |
| MLP residual | 0,276 | **0,354** | **0,412** |
| MLP directa | **0,258** | 0,434 | 0,404 |

La MLP directa gana en mediana pero es inestable: en el fold 1 sube a **0,804 kW** contra 0,392 del híbrido. La MLP residual es competitiva, pero no supera claramente al híbrido. **El híbrido sigue siendo el modelo principal** por estabilidad e interpretabilidad. El detalle está en [`COMPARACION_REDES.md`](COMPARACION_REDES.md).

```powershell
python analysis\neural_comparison.py
python analysis\plot_neural_comparison.py
```

## 12. Dashboard interactivo (Streamlit)

`dashboard.py` es la interfaz para el usuario final. Levanta un servidor local, lee la serie corregida y el bundle `models/pronostico_24h_corregido.joblib`, y muestra cuatro vistas:

| Pestaña | Qué muestra |
|---|---|
| **Pronóstico 24 h** | Curva horaria del día elegido: histórico reciente, pronóstico, climatología y banda del 80 %. Métricas de energía, pico y hora del pico, y el real observado cuando existe. |
| **Validación** | Backtest rolling de 24 días: real vs pronóstico, error diario y dispersión. |
| **Análisis** | Variables exógenas: correlación del clima cruda vs. sin ciclo diario, energía por tipo de día, benchmark de modelos e importancia por permutación. |
| **Modelo** | Ecuaciones, regla de feriado, métricas de referencia y límites. |

```powershell
pip install -r requirements.txt
streamlit run dashboard.py
```

La fecha del panel lateral manda en la pestaña de 24 h. Si la fecha es un feriado, se aplica la regla del modelo (`residuo = 0`, perfil de fin de semana) y el panel lo indica. Si la fecha es posterior al último dato, la app avisa que el pronóstico es un escenario y no una validación.

Decisiones de la interfaz:

- **Unidades explícitas.** Las curvas están en kW; la energía diaria en kWh.
- **Banda honesta.** El ancho sale del error rolling fuera de muestra y **varía por hora**: se achica de noche y se abre en el pico. No usa el ajuste in-sample.
- **Sin fuga temporal.** El backtest de la pestaña de validación pronostica cada día solo con historia anterior.
- **Trazabilidad.** Cada vista permite descargar su tabla en CSV y el pie muestra el último dato usado.
- **Evidencia a la vista.** La pestaña de análisis muestra por qué el clima no entra al modelo y por qué el feriado sí, sin salir de la app.

## 13. Variables exógenas, benchmark e interpretabilidad

Documento completo: [`EXOGENAS_Y_BENCHMARK.md`](EXOGENAS_Y_BENCHMARK.md).

**Ocupación (la variable que manda).** El horario programado de las tres salas y las cuatro oficinas correlaciona **r = 0,920** (oficinas activas) y **0,912** (ocupación total). A diferencia del clima, **sobrevive al control por hora**: 0,78 contra 0,01. Las oficinas están activas de 6:00 a 20:00, y en esas horas la potencia media es **12,29 vs 10,98 kW** (**+1,31 kW, +12,0 %**). Entra como feature del GBM del residuo; el bundle pasa a `hibrido_gbm_ocupacion`.

**Clima (Open-Meteo, campus La Nubia).** Correlaciona con el consumo: radiación difusa **r = 0,57**, temperatura **0,45**, con p < 0,001. Es un **descriptor**, no un predictor: no mejora el MAE (0,224 → 0,233) y la relación se diluye al comparar dentro de la misma hora. Contra la energía diaria no hay significancia (p > 0,29). El bloque es de ocupación, no térmico.

**Una sola variable.** El **índice de consumo esperado** —hora × tipo de día + clima— correlaciona **0,927** con la potencia y explica el **86 %** de la varianza, con validación cruzada por día. El clima forma parte del índice pero no agrega varianza (−0,2 pp).

**Feriados.** El 16-11 consumió 262,91 kWh, prácticamente igual a un fin de semana (263,22) y **−19,6 kWh (−6,9 %)** contra un laboral (282,51). Es la variable exógena que manda, 30 veces más que el clima.

**Benchmark (mismos 5 folds, regla de feriado de producción):**

| Modelo | MAE mediana | MAE media | Holdout |
|---|---:|---:|---:|
| `rf_residuo` | 0,214 | **0,203** | 0,214 |
| `xgb_residuo_reg` | 0,221 | 0,208 | 0,221 |
| `hibrido_gbm` | 0,224 | 0,209 | 0,224 |
| `clim48` | 0,234 | 0,211 | 0,240 |
| `rf_directo` | **0,203** | 0,236 | **0,192** |

Los modelos **directos** ganan la mediana y el holdout pero se derrumban en el fold del feriado (0,365–0,393 vs 0,121–0,142 de los residuales). Los residuales heredan la regla de feriado desde la climatología. Las tres mejores alternativas están dentro de **0,006 kW**: se mantiene el híbrido por simplicidad y trazabilidad.

**Interpretabilidad.** La importancia por permutación y SHAP muestran que los modelos directos se apoyan en `hour_cos1`, `target_dow` y `prev_week` (un calendario), mientras el híbrido se apoya en `prev_day` (el nivel reciente) porque la forma ya la pone la climatología. Ninguna variable climática entra al top. Sirve para tres cosas: justifica la arquitectura, explica el fallo del feriado y responde con evidencia "¿qué aprendió el modelo?".

```powershell
python analysis\exogenous_weather.py
python analysis\model_benchmark.py
```

## 14. Bot de Telegram

`alerts.py` arma el mensaje del día y lo envía por Telegram. No necesita servidor: es un comando que se puede programar.

**Qué envía**

- Pronóstico del día: energía esperada, pico y hora del pico.
- Referencia del tipo de día: P90 y máximo histórico de energía y pico.
- **Recomendaciones enlazadas al RAG:** medidas extraídas de documentos oficiales de la UPME, numeradas y con enlace al PDF en la página citada.
- Aviso si el pronóstico supera el máximo histórico del tipo (+2 % en energía, +5 % en pico).
- Desvío observado si el día ya tiene dato real (±5 %).
- Feriado: nombre y sugerencia de revisar equipos encendidos.
- Aviso si la serie está vieja o no llega a la medianoche anterior.

**Configuración**

1. Crear el bot con `@BotFather` y guardar el token.
2. Escribirle algo al bot desde tu cuenta (o agregarlo a un grupo).
3. Averiguar el `chat_id`:

```powershell
$env:TELEGRAM_BOT_TOKEN = "123456:ABC..."
python alerts.py --whoami
```

4. Dejar las variables de entorno:

```powershell
setx TELEGRAM_BOT_TOKEN "123456:ABC..."
setx TELEGRAM_CHAT_ID "123456789"
```

**Uso**

```powershell
python alerts.py --dry-run              # imprime, no envía
python alerts.py                        # envía el día siguiente al último dato
python alerts.py --date 2026-12-08      # una fecha puntual
```

Sin `--date`, el destino es **el primer día sin datos**. Si la serie llega hasta el 7-12, pronostica el 8-12 y lo avisa. A las 07:00 con datos de ayer es el día en curso; a las 23:30, es el día siguiente.

**Programarlo** (Windows Task Scheduler, todos los días a las 07:00):

```powershell
$proj = "C:\ruta\potencia_activa"
$py = (Get-Command python).Source
$action = New-ScheduledTaskAction -Execute $py -Argument "`"$proj\alerts.py`"" -WorkingDirectory $proj
$trigger = New-ScheduledTaskTrigger -Daily -At 07:00
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
Register-ScheduledTask -TaskName "PotenciaBot" -Action $action -Trigger $trigger -Settings $settings -Force
```

`-StartWhenAvailable` hace que, si la máquina estaba apagada a las 07:00, la tarea corra al encender. Comprobar y quitar:

```powershell
Get-ScheduledTaskInfo -TaskName "PotenciaBot"   # LastTaskResult = 0 si envió
Unregister-ScheduledTask -TaskName "PotenciaBot" -Confirm:$false
```

**Seguridad.** El token va en variables de entorno, nunca en el repo. El script no lo imprime.

## 15. Serie de trabajo completada

El hueco entre el 30-11 y el 7-12 está relleno por **remuestreo de días reales**, no por el modelo. `analysis/simulate_gap.py` copia un día real del mismo tipo y le suma un desfase diario muestreado de los errores del backtest.

La serie de trabajo (`potencia_horaria_simulada.csv`) se guarda como **una sola serie continua, sin marca**, para que la app y el bot trabajen sin cortes. El **respaldo con la marca** (`potencia_horaria_simulada_flag.csv`) y el mapa (`01_simulacion_dias.csv`) quedan para auditoría: ahí está qué horas se rellenaron y de qué día salió cada una.

| | |
|---|---|
| Serie de trabajo | `data/processed/potencia_horaria_simulada.csv` |
| Respaldo con la marca | `data/processed/potencia_horaria_simulada_flag.csv` |
| Mapa | `reports/tables/01_simulacion_dias.csv` |
| Horas rellenadas | 182 (30-11 10:00 al 7-12 23:00) |
| Semilla | 42, reproducible |

**El 8-12 queda sin rellenar a propósito.** Es el día de la prueba prospectiva: la historia llega hasta el 7-12 y el feriado se pronostica sin ver su dato.

**Por qué remuestreo y no el modelo.** Generar con `forecast_day` sería circular: la serie se validaría a sí misma. Copiar días reales conserva la forma y la variabilidad medidas; el desfase del backtest conserva el error típico del día.

**Reglas de uso**

- El archivo real `potencia_horaria_corregida.csv` no se toca.
- El dashboard y el bot leen la serie de trabajo.
- La prueba del 8-12 usa la historia completada hasta el 7-12. El 8-12 no está rellenado.
- Si aparecen datos reales de esos días, reconstruir la serie y volver a correr el script.

```powershell
python analysis\simulate_gap.py
```

## 17. Recomendaciones con documentos oficiales (RAG)

Cuando el pronóstico anticipa consumo alto, el bot y el dashboard agregan **medidas documentadas** con institución y página. La recuperación se hace sobre documentos oficiales de la UPME y la generación es extractiva: todo lo que sale está en la fuente.

| Documento | Institución |
|---|---|
| Guía de Planes de Gestión Eficiente de la Energía en Entidades Públicas (PGEE) | UPME |
| Plan de Acción Indicativo PROURE | UPME |
| Plan Estratégico de Eficiencia Energética (PEN 2025-2055) | UPME |

```powershell
python -m rag.ingest      # descarga los PDFs y construye el índice
```

Detalle, límites y archivos en [`RAG.md`](RAG.md).

## 16. Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

15 tests de contrato: forma del pronóstico (24 filas), banda por hora, regla de feriado (residuo 0), 8-12 (263,3 kWh, pico 11,10), 16-11 (error 0,43 kWh), bundle con ocupación, serie corregida, alertas, RAG y respaldo de la serie. Corren en ~5 s y no dependen de la red.
