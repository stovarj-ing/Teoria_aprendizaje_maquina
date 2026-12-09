# Variables exógenas, benchmark e interpretabilidad

Este documento responde tres preguntas concretas sobre el modelo de 24 h:

1. ¿Qué variables exógenas tienen relación real con el consumo del bloque?
2. ¿Cómo se comparan Random Forest, el híbrido y XGBoost (y sus variantes)?
3. ¿Para qué sirve la interpretabilidad y qué nos dice de este modelo?

Todo se calcula sobre la **serie corregida** (814 h válidas, 25 días completos), con los **mismos 5 folds rolling-origin** de [`SELECCION_MODELO.md`](SELECCION_MODELO.md) y con la **regla de feriado de producción**: si el día es festivo, la climatología usa la celda de fin de semana.

> **Advertencia de escala.** Las diferencias entre los mejores modelos son del orden de **0,005–0,01 kW**. Con 25 días y 5 folds, eso está dentro del ruido. Ninguna conclusión de este documento debería leerse como "este modelo es significativamente mejor"; se leen como "estos modelos son indistinguibles en esta muestra".

---

## 1. Variables exógenas: clima

### 1.1 Fuente

Open-Meteo Archive para el campus La Nubia (5,0296 N, −75,4720 W, 2.054 m), 26 variables horarias entre el 6-10-2026 y el 30-11-2026. Se alinean **1.316 horas de clima** con las 814 horas de consumo. El caché queda en `data/processed/clima_horario.csv`.

### 1.2 Correlación con el consumo

| Variable | r (Pearson) | ρ (Spearman) | p |
|---|---:|---:|---:|
| Radiación difusa | **0,567** | 0,351 | < 0,001 |
| Evapotranspiración | 0,537 | 0,331 | < 0,001 |
| Radiación solar | 0,537 | 0,340 | < 0,001 |
| Ráfagas de viento | 0,532 | 0,299 | < 0,001 |
| Altura de la capa límite | 0,517 | 0,294 | < 0,001 |
| Horas de sol | 0,484 | 0,309 | < 0,001 |
| Temperatura | 0,454 | 0,255 | < 0,001 |
| Temperatura aparente | 0,448 | 0,249 | < 0,001 |

**Lectura.** El clima acompaña el consumo: la radiación difusa encabeza con r = 0,57 y la temperatura con 0,45, todas con p < 0,001. La relación es **descriptiva**: cuando el bloque está activo también hay más radiación y más temperatura. No es un efecto causal y no se usa para pronosticar.

**Control de robustez.** Si se quita la media horaria a ambas series —comparar solo la variación dentro de la misma hora— la correlación cae a 0,01–0,13. Ese control es el que explica por qué el clima no entra al modelo: buena parte de la relación es el ciclo diario compartido. Se deja anotado para que "el clima correlaciona" no se lea como "el clima explica".

### 1.3 Energía diaria

| Variable | r | p |
|---|---:|---:|
| Radiación total | −0,217 | 0,296 |
| Humedad media | +0,163 | 0,435 |
| Lluvia total | −0,160 | 0,444 |
| Temperatura media | −0,147 | 0,484 |
| Temperatura máxima | −0,127 | 0,546 |

Ninguna es significativa con 25 días. El clima de Manizales es muy estable (16,5–18,6 °C de media diaria), así que no hay variación que explicar.

### 1.4 ¿Agregar clima mejora el pronóstico?

Mismos folds, mismas features, con y sin las 7 variables climáticas principales:

| Conjunto | Híbrido MAE mediana | Híbrido MAE media | RF MAE mediana | RF MAE media |
|---|---:|---:|---:|---:|
| Sin clima | **0,224** | **0,207** | **0,211** | 0,237 |
| Con clima | 0,233 | 0,220 | 0,241 | **0,226** |

El clima **no ayuda**: empeora al híbrido en mediana y media, y empeora al RF en mediana. La única celda que mejora (media del RF) es ruido de folds.

**Conclusión.** El clima es un **buen descriptor** del comportamiento (r hasta 0,57) pero **no una variable útil para pronosticar**: no mejora el MAE y la relación se diluye al controlar la hora. La carga es de ocupación, no térmica (ver sección 4). Si el edificio tuviera HVAC con control por temperatura, la historia sería otra; con estos datos, no.

---

## 2. Feriados como variable exógena

| Tipo de día | Días | Energía media (kWh) | Desvío | Diferencia vs. laboral |
|---|---:|---:|---:|---:|
| Laboral | 13 | 282,51 | 5,44 | — |
| Fin de semana | 11 | 263,22 | 0,91 | −19,29 (−6,83 %) |
| Feriado | 1 | 262,91 | — | −19,60 (−6,94 %) |

El feriado del 16-11 es **indistinguible de un fin de semana**: 262,91 vs 263,22 kWh. Esa es la evidencia que justifica la regla `feriado → celda de fin de semana`. El efecto es de **−19,6 kWh/día**, 30 veces más grande que cualquier efecto climático.

**Caveat:** hay un solo feriado observado. La regla es un prior razonable, no un parámetro estimado con precisión.

---

## 3. Índice de consumo esperado: una sola variable

Para describir el comportamiento con **una sola variable** se construye el índice:

```text
ICE(t) = c(hora, tipo de día) + w(clima)
```

- `c(hora, tipo)` es la climatología por celda: 48 celdas (24 horas × laboral/fin de semana), con el feriado en la celda de fin de semana.
- `w(clima)` es un ajuste lineal sobre 7 variables climáticas (temperatura, humedad, nubosidad, radiación, lluvia, presión, viento).

Se ajusta con Ridge y se evalúa con **validación cruzada por día** (GroupKFold, 5 folds): el índice de un día nunca se calcula con ese mismo día.

| Variable | r (CV) | R² (CV) |
|---|---:|---:|
| **Índice completo (hora + tipo + clima)** | **0,927** | **0,858** |
| Hora × tipo de día, sin clima | 0,929 | 0,860 |
| Solo clima | 0,501 | 0,247 |
| Índice completo, en muestra | 0,938 | 0,878 |

**Lectura.**

- Una sola variable describe el **86 % de la varianza** de la potencia horaria. Es el número que resume el comportamiento del bloque.
- El clima **no agrega**: ΔR² = −0,002. Se mantiene dentro del índice porque forma parte de la descripción, no porque mejore la predicción.
- "Solo clima" llega a 0,50 porque el clima acompaña la actividad del día; describe, no explica.
- El índice **sin** la regla de feriado (feriado tratado como laboral) baja a r = 0,892 (R² = 0,795). Codificar bien el feriado sube la correlación de 0,89 a 0,93.

Figura: `reports/figures/07_indice_consumo.png` (dispersión índice vs. real y una semana con el feriado 16-11).

## 4. Ocupación: el driver del consumo

`data/recursos/horarios_s1_lelect.csv` trae la ocupación horaria programada: tres salas (S1-101, S1-202, S1-212), la sala de máquinas y cuatro oficinas fijas. Es determinista y se conoce de antemano, así que se usa como feature sin fuga temporal.

| Variable | r (Pearson) | ρ (Spearman) | r dentro de la misma hora |
|---|---:|---:|---:|
| Oficinas activas | **0,920** | 0,771 | **0,776** |
| Ocupación total (salas + oficinas) | 0,912 | 0,793 | 0,781 |
| Salas programadas | 0,754 | 0,726 | 0,675 |
| Radiación difusa (el mejor del clima) | 0,567 | 0,351 | 0,012 |

**La diferencia con el clima no es el tamaño de `r`, es que sobrevive al control.** Comparando solo la misma hora, la ocupación mantiene 0,78; el clima cae a 0,01. La ocupación no acompaña el ciclo: lo explica.

**Horario de oficina.** Las oficinas están activas de 6:00 a 20:00. En esas horas la potencia media es **12,29 kW** contra **10,98 kW** fuera: **+1,31 kW (+12,0 %)**.

**En el modelo.** Se agregó como feature del GBM del residuo (`ocupacion_total_s1`, `salas_s1_programadas`, `oficinas_activas`). En los mismos 5 folds: mediana 0,224 → **0,214 kW**, media 0,207 → 0,204. Mejora el fold del feriado (0,132 → 0,114) y empeora el de las pruebas Oxford (0,258 → 0,286), porque la ocupación programada no captura del todo esa carga. Un modelo con **solo ocupación** iguala al híbrido (media 0,203): el edificio consume según quién está adentro.

Cuando el horario no cubre una fecha (después del 9-12), el modelo usa la ocupación media por hora y tipo de día que guarda el bundle, así que degrada al comportamiento del calendario en vez de fallar.

Figura: `reports/figures/08_ocupacion.png`.

## 5. Horizonte máximo: 24 h

`forecast_day(historia, bundle)` devuelve **exactamente 24 valores** (`h = 1..24`), pronosticados de forma **directa**, sin recursión. No hay horizonte mayor: el modelo semanal se eliminó del proyecto. El máximo del sistema es 24 h.

---

## 6. Benchmark: híbrido, Random Forest y XGBoost

### 4.1 Modelos

| Modelo | Cómo predice |
|---|---|
| `clim48` | Media por hora × tipo de día (baseline) |
| `hibrido_gbm` | `c(h,w)` + GBM del residuo |
| `rf_directo` | RF sobre `y`, 500 árboles, hoja 5 |
| `rf_residuo` | `c(h,w)` + RF del residuo |
| `xgb_directo` | XGBoost sobre `y`, 600 árboles, profundidad 4 |
| `xgb_directo_reg` | XGBoost directo regularizado (profundidad 3, λ=10) |
| `xgb_residuo` | `c(h,w)` + XGBoost del residuo |
| `xgb_residuo_reg` | `c(h,w)` + XGBoost del residuo más regularizado (profundidad 2, λ=50) |

Todos reciben `feriado` como feature explícita. El híbrido y los residuales heredan la regla de feriado a través de la climatología.

### 4.2 MAE por fold (kW)

| Fold | clim48 | híbrido | rf_directo | rf_residuo | xgb_directo | xgb_dir_reg | xgb_residuo | xgb_res_reg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,259 | 0,257 | **0,203** | 0,254 | 0,264 | 0,252 | 0,256 | 0,250 |
| 2 | 0,200 | 0,163 | 0,170 | **0,156** | 0,186 | 0,165 | 0,168 | 0,170 |
| 3 (16-11) | **0,121** | 0,132 | 0,365 | 0,136 | 0,393 | 0,375 | 0,142 | 0,137 |
| 4 | 0,234 | 0,268 | 0,249 | 0,256 | 0,254 | 0,268 | 0,268 | 0,260 |
| 5 (holdout) | 0,240 | 0,224 | **0,192** | 0,214 | 0,209 | 0,224 | 0,222 | 0,221 |

### 4.3 Resumen

| Modelo | MAE mediana | MAE media | RMSE mediana |
|---|---:|---:|---:|
| **rf_residuo** | 0,214 | **0,203** | 0,351 |
| xgb_residuo_reg | 0,221 | 0,208 | 0,350 |
| **hibrido_gbm** | 0,224 | 0,209 | 0,359 |
| clim48 | 0,234 | 0,211 | 0,367 |
| xgb_residuo | 0,222 | 0,211 | 0,355 |
| **rf_directo** | **0,203** | 0,236 | **0,306** |
| xgb_directo_reg | 0,252 | 0,257 | 0,375 |
| xgb_directo | 0,254 | 0,261 | 0,387 |

### 4.4 Lectura

1. **El fold 3 es el juez.** Contiene el 16-11. Los modelos **directos** se caen: `rf_directo` 0,365 y `xgb_directo` 0,393, contra 0,121–0,142 de los residuales. Un modelo directo tiene que aprender de los datos que un feriado consume como un domingo, y con **un solo feriado** no puede. El offset de climatología le regala esa regla a los residuales.
2. **Los directos ganan cuando no hay feriado y pierden cuando hay.** `rf_directo` tiene la mejor mediana (0,203), el mejor RMSE (0,306) y el mejor holdout (0,192), pero la peor media (0,236) por el fold 3. Es el modelo más **frágil**.
3. **XGBoost residual ≈ híbrido.** 0,208 vs 0,209 de media. No hay ganancia práctica por cambiar de algoritmo.
4. **RF residual es el mejor en media (0,203)**, pero la diferencia con el híbrido es **0,006 kW** (3 %), dentro del ruido entre folds.

**Decisión.** Se mantiene el **híbrido** como modelo desplegado: está a 0,006 kW del mejor, es el más simple de los tres, y su regla de feriado es explícita y auditable. `rf_residuo` queda documentado como alternativa válida; no se adopta porque la ganancia no es significativa y obliga a versionar otro bundle.

---

## 7. Interpretabilidad

Aumento de MAE al barajar cada feature. Sirve para saber **qué usa el modelo**, no para mejorarlo.

### 7.1 Importancia por permutación (benchmark, fold 5)

En el híbrido se permuta el **GBM del residuo**; la climatología no aparece porque es un offset, no una feature.

| Feature | Híbrido | RF directo | XGB directo |
|---|---:|---:|---:|
| `hour_cos1` | 0,000 | **0,203** | **0,217** |
| `target_dow` | 0,001 | 0,015 | **0,113** |
| `prev_week` | 0,001 | 0,089 | 0,070 |
| `prev_day` | **0,027** | 0,044 | 0,010 |
| `dow_sin` | 0,001 | 0,039 | 0,006 |
| `target_weekend` | 0,000 | 0,036 | 0,002 |
| `target_hour` | 0,007 | 0,003 | 0,000 |
| `std24` | 0,003 | 0,000 | 0,000 |

### 7.2 SHAP del XGBoost directo

| Feature | \|SHAP\| medio (kW) |
|---|---:|
| `hour_cos1` | 0,271 |
| `prev_week` | 0,227 |
| `target_dow` | 0,180 |
| `prev_day` | 0,048 |
| `target_weekend` | 0,044 |
| `dow_sin` | 0,039 |
| `feriado` | 0,039 |
| `target_hour` | 0,033 |

Coincide con la permutación: hora, día de la semana y la semana anterior. `feriado` aparece octavo, con poco peso, porque el modelo solo vio un feriado.

### 7.3 El GBM del bundle desplegado (con ocupación)

Mismo ejercicio sobre el modelo que realmente se usa: GBM entrenado con los folds 1-4, permutado sobre el fold 5 (fuera de muestra). MAE base 0,286 kW.

| Feature | Aumento de MAE (kW) |
|---|---:|
| `prev_day` | 0,0098 |
| `prev_week` | 0,0074 |
| `hour_cos1` | 0,0063 |
| `oficinas_activas` | 0,0051 |
| `target_dow` | 0,0025 |
| `target_hour` | 0,0016 |
| `hour_sin2` | 0,0016 |
| `hour_sin3` | 0,0011 |
| `salas_s1_programadas` | **−0,0060** |
| `ocupacion_total_s1` | **−0,0098** |

**Lectura.** El modelo desplegado sigue apoyándose en la persistencia (`prev_day`, `prev_week`) y en algo de hora. La ocupación es mixta: `oficinas_activas` suma, pero `salas_s1_programadas` y `ocupacion_total_s1` restan. No es un error: el horario es semanal y la climatología ya lo codifica, así que las features de ocupación son **colineales con el calendario** y, en una semana normal, barajarlas no empeora el MAE. La ocupación aporta en las excepciones (pruebas, reservas), no en la rutina. Eso explica por qué la ganancia de MAE fue de solo 0,01 kW y por qué igual la dejamos: portabilidad y eventos.

### 7.4 Qué nos dice

- **Los modelos directos son, en la práctica, un calendario.** `hour_cos1` + `target_dow` + `prev_week` explican casi todo. Aprenden la forma del día desde cero.
- **El híbrido delega la forma a la climatología y usa el GBM para el nivel.** Su feature dominante es `prev_day`, no la hora. Eso es exactamente el diseño: `c(h,w)` pone el perfil y `g(x)` corrige el nivel reciente.
- **El clima no aparece en ningún top.** Ni temperatura, ni radiación, ni humedad. Es la contracara de la sección 1.
- **La interpretabilidad explica el fallo del fold 3.** Un modelo directo no tiene forma de saber que un feriado consume como un domingo; lo tendría que ver muchas veces. La regla del híbrido lo resuelve con conocimiento, no con datos.
- **La ocupación ilustra el límite de la correlación.** Correlaciona 0,92, pero en el GBM su aporte es marginal porque el calendario ya la contiene. Sin la interpretabilidad, o se descartaba (mal) o se sobrevendía (peor).

**Qué no da.** No es causal, no es estable con 33 días y reparte el crédito entre features correlacionadas (`hour_sin1`, `hour_cos1`, `hour_sin2`). Es una herramienta de diagnóstico, no una prueba.

Figuras: `reports/figures/06_interpretabilidad.png` (benchmark) y `09_importancia_bundle.png` (bundle desplegado).

---

## 8. Límites

- 25 días completos, **un** feriado y 5 folds. Las diferencias menores a 0,01 kW no son significativas.
- El clima viene de un reanálisis en grilla, no de una estación en el campus. Puede haber error de representación local.
- El feriado 2027 y los días futuros no tienen dato; la regla es un prior.
- La ocupación programada cubre hasta el 9-12 y el semestre termina el 12-12. Fuera de ese rango el modelo usa la ocupación media por hora y tipo de día.
- La comparación usa la misma partición temporal para todos los modelos, pero un solo `random_state`. La estabilidad entre semillas del RF se empezó a medir y quedó fuera de este documento.

---

## 9. Archivos

| Archivo | Qué es |
|---|---|
| `occupancy.py` | Carga el horario, arma las features y aplica el fallback por hora |
| `analysis/occupancy_check.py` | ¿La ocupación mejora el 24 h? 5 folds |
| `analysis/occupancy_analysis.py` | Clima vs ocupación y horario de oficina |
| `data/recursos/horarios_s1_lelect.csv` | Ocupación horaria programada |
| `reports/tables/01_exogenas_comparacion.csv` | Tabla comparada de variables exógenas |
| `reports/tables/01_ocupacion_modelo.csv` | MAE por fold con y sin ocupación |
| `reports/figures/08_ocupacion.png` | Ocupación vs potencia y curva laboral |
| `analysis/model_benchmark.py` | Benchmark RF / híbrido / XGBoost + importancias + SHAP |
| `analysis/rf_comparison.py` | Primera comparación del RF contra la selección previa |
| `analysis/rf_stability.py` | Estabilidad del RF entre semillas |
| `data/processed/clima_horario.csv` | Caché horario de Open-Meteo |
| `reports/tables/01_clima_correlaciones_horarias.csv` | Correlación cruda y residual |
| `reports/tables/01_clima_correlaciones_diarias.csv` | Correlación con la energía diaria |
| `reports/tables/01_feriado_efecto.csv` | Energía media por tipo de día |
| `reports/tables/01_clima_modelo.csv` | Test con y sin clima |
| `reports/tables/01_benchmark_modelos.csv` | MAE/RMSE por fold y modelo |
| `reports/tables/01_importancia_permutacion.csv` | Importancia por permutación |
| `reports/tables/01_shap_xgb.csv` | Importancia SHAP del XGBoost |
| `reports/figures/06_interpretabilidad.png` | Comparación de importancias |
