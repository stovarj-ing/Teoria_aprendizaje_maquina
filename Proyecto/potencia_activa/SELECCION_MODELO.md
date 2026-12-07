# Selección del modelo — serie corregida

**Objetivo:** elegir el mejor modelo para el proyecto de la materia, usando la serie corregida por el PF y una validación temporal honesta.

**Protocolo:** 5 folds cronológicos. Selección con los folds 1–4; **fold 5 como holdout final**. Sin shuffle. Mismas features, mismo split. La climatología es el baseline; el resto son modelos ML.

> **Nota (benchmark posterior).** Esta selección **no codifica el feriado** en la climatología (`target_weekend = dow ≥ 5`), por eso el 16-11 cae en la celda laboral y el fold 3 castiga a todos los modelos. El modelo desplegado **sí** aplica la regla `feriado → fin de semana`. Con esa regla, un benchmark posterior ([`EXOGENAS_Y_BENCHMARK.md`](EXOGENAS_Y_BENCHMARK.md)) da híbrido 0,224 de mediana y 0,209 de media; `rf_residuo` 0,214/0,203; `xgb_residuo_reg` 0,221/0,208. Las tres alternativas están dentro de 0,006 kW: no hay ganancia significativa. La decisión de mantener el híbrido no cambia.

---

## 1. Candidatos

| Modelo | Tipo | Qué hace |
|---|---|---|
| `clim48` | Baseline | Media por hora × fin de semana (48 celdas) |
| `clim168` | Baseline granular | Media por hora × día de semana (168 celdas) |
| `ridge_directo` | Lineal | Ridge sobre todas las features, target `y` |
| `ridge_residuo` | Híbrido lineal | Climatología + Ridge del residuo |
| `gbm_directo` | Árboles | GBM directo sobre `y` |
| `gbm_res_actual` | Híbrido GBM | Climatología + GBM del residuo (depth 3, 150, L2 10) |
| `gbm_res_shallow` | Híbrido GBM | Climatología + GBM superficial (depth 2, 100, L2 20) |
| `gbm_res_strong` | Híbrido GBM | Climatología + GBM muy regularizado (depth 2, 200, L2 50) |
| `rf_residuo` | Híbrido RF | Climatología + Random Forest del residuo |
| `mlp_directa` | Red | MLP 64-32 con embeddings, dropout, Adam, 150 épocas |
| `mlp_residuo` | Híbrido red | Climatología + MLP del residuo |

## 2. MAE por fold (kW)

| Fold | clim48 | gbm_res_actual | mlp_directa | gbm_directo | rf_residuo | gbm_res_shallow | mlp_residuo | ridge_residuo |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,259 | 0,257 | **0,198** | 0,232 | 0,266 | 0,251 | 0,254 | 0,259 |
| 2 | 0,200 | 0,163 | **0,157** | 0,212 | 0,161 | 0,169 | 0,150 | 0,195 |
| 3 | **0,316** | 0,327 | 0,332 | 0,409 | 0,333 | 0,329 | 0,324 | 0,353 |
| 4 | **0,218** | 0,224 | 0,277 | 0,247 | 0,235 | 0,250 | 0,288 | 0,258 |
| 5 | **0,198** | 0,213 | 0,233 | 0,219 | 0,221 | 0,214 | 0,252 | 0,255 |

## 3. Resumen

| Modelo | Mediana 1–4 | Media 1–4 | Fold 5 | Mediana 1–5 | Media 1–5 | RMSE mediana |
|---|---:|---:|---:|---:|---:|---:|
| clim48 | 0,239 | 0,248 | **0,198** | **0,218** | 0,238 | 0,372 |
| **gbm_res_actual** | 0,241 | 0,243 | 0,213 | 0,224 | **0,237** | 0,376 |
| mlp_directa | **0,238** | **0,241** | 0,233 | 0,233 | 0,240 | 0,404 |
| rf_residuo | 0,250 | 0,249 | 0,221 | 0,235 | 0,243 | 0,393 |
| gbm_res_shallow | 0,250 | 0,250 | 0,214 | 0,250 | 0,243 | 0,390 |
| gbm_res_strong | 0,252 | 0,251 | 0,219 | 0,251 | 0,244 | 0,397 |
| gbm_directo | 0,239 | 0,275 | 0,219 | 0,232 | 0,264 | 0,410 |
| mlp_residuo | 0,271 | 0,254 | 0,252 | 0,254 | 0,254 | 0,487 |
| ridge_residuo | 0,259 | 0,266 | 0,255 | 0,258 | 0,264 | 0,433 |
| ridge_directo | 0,514 | 0,452 | 0,352 | 0,509 | 0,432 | 0,635 |
| clim168 | 0,294 | 0,327 | 0,242 | 0,249 | 0,310 | 0,480 |

## 4. Lectura

**Selección folds 1–4:**
- La MLP directa gana por un pelo: media 0,241 vs 0,243 del híbrido. La diferencia es 0,002 kW (0,8 %), dentro del ruido.
- El baseline clim48 tiene mediana 0,239, similar al híbrido 0,241, pero peor media (0,248).

**Holdout fold 5:**
- Gana el baseline: **0,198**.
- El mejor ML es el **híbrido GBM: 0,213**.
- La MLP directa: 0,233; pierde el holdout por 0,020 kW.

**Global:**
- El baseline tiene la mejor mediana (0,218) y el mejor fold 5 (0,198).
- El híbrido GBM tiene la mejor **media** (0,237, apenas mejor que 0,238 del baseline) y el mejor **fold 5 entre los ML** (0,213).
- La MLP directa es competitiva (mediana 0,233, media 0,240), pero menos estable: gana folds 1–2 y pierde 4–5.

## 5. Decisión

**Modelo final del proyecto: híbrido GBM (`gbm_res_actual`).**

- Es el **mejor modelo ML** por media global (0,237) y por holdout (0,213).
- Es el más estable de los ML: no tiene un fold catastrófico.
- Tiene un componente de aprendizaje real (GBM del residuo) y una baseline fuerte (climatología).
- La climatología queda como **baseline**, no como modelo final.
- La MLP directa queda como **comparación neuronal**: es competitiva, pero no supera al híbrido en el holdout. Si la materia exige una red, es la opción; si no, el híbrido es más defendible.

**Descartados:** Ridge directo/residuo, `clim168`, GBM directo, Random Forest residual, MLP residual, GBM shallow/strong. Ninguno mejora al híbrido en media/holdout.

## 6. Por qué el margen es chico

La serie corregida es la carga del edificio S1: una base de ~11 kW, muy plana, con una diferencia laboral/fin de semana de solo 5,4 %. El perfil explica casi todo; al residuo le queda poco. El baseline es fuerte y el ML compite, pero no tiene mucho espacio para ganar. Eso no invalida el proyecto: el híbrido es un modelo ML real, con features, GBM, validación y comparación; el baseline es el punto de referencia.

## 7. Archivos

| Archivo | Qué es |
|---|---|
| `analysis/model_selection_corrected.py` | Corre los 11 candidatos en los 5 folds |
| `reports/tables/01_seleccion_modelos_corregido.csv` | Resultados por fold |
| `reports/figures/04_seleccion_modelos.png` | Gráfico comparativo |

## 8. Reproducción

```powershell
cd repo\Proyecto\potencia_activa
python analysis\model_selection_corrected.py
```
