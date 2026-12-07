# Corrección del target: PF del medidor viejo

**Fecha:** 01-12-2026
**Hallazgo:** el `P` de `medidor200_1min.csv` está sesgado por un PF mal medido. El analizador nuevo, con la misma `S`, `I` y `V`, mide un PF ≈ 0,99 y una energía activa ≈ 2× mayor. La serie corregida es la referencia.

---

## 1. La evidencia

Mismo día, 21-11-2026:

| Cantidad | Viejo (1 min) | Nuevo (5 min) | Diferencia |
|---|---:|---:|---:|
| Energía activa | 135,8 kWh | **262,6 kWh** | 1,93× |
| Energía aparente | 256,6 kVAh | 265,1 kVAh | +3,3 % |
| Corriente media | 30,8 A | 31,0 A | +0,6 % |
| Tensión | 207,2 V (L-L) | 120,2 V (L-N) | ≈ igual |
| PF medio | **0,511** | **0,990** | 1,94× |

El `P` viejo es exactamente `S × PF_viejo`:

```text
P_viejo = 256,6 × 0,511 ≈ 131 kWh
P_nuevo = 265,1 × 0,990 ≈ 262 kWh
```

La `S`, la `I` y la `V` coinciden; el `P`, `Q` y `PF` no. **El medidor viejo mide bien la carga aparente, pero mal la potencia activa.** La explicación más probable es una configuración errónea del canal de PF/P/Q. El analizador nuevo trae la energía activa correcta.

## 2. Serie corregida

Se construyó:

```text
P_corr(viejo) = S_viejo × 0,99
P(nuevo)      = ActiveEnergy_Total / duración
```

- Viejo: 6-10 al 21-11, corregido con `S × 0,99`.
- Nuevo: 20-11 al 30-11, energía activa del analizador.
- Univado: 6-10 al 30-11.
- 814 horas válidas, **28 días válidos**, **25 días completos**.
- Validación 21-11: corregido **254,0 kWh** vs nuevo **262,6 kWh**, diferencia **3,27 %**.

Archivos:

| Archivo | Qué es |
|---|---|
| `data/processed/medidor200_1min_corregido.csv` | Serie de 1 min corregida |
| `data/processed/potencia_horaria_corregida.csv` | Serie horaria corregida |
| `reports/tables/01_diario_corregido.csv` | Tabla diaria corregida |
| `reports/tables/01_correccion_validacion.csv` | Validación 21-11 |

## 3. Modelo 24 h corregido

Mismos 5 folds, mismas features, mismo híbrido. MAE test (kW):

| Fold | Climatología | Híbrido | GBM puro |
|---:|---:|---:|---:|
| 1 | 0,259 | 0,257 | 0,232 |
| 2 | 0,200 | **0,163** | 0,212 |
| 3 | **0,316** | 0,327 | 0,409 |
| 4 | **0,218** | 0,224 | 0,247 |
| 5 | **0,198** | 0,213 | 0,219 |
| **Mediana** | **0,218** | 0,224 | 0,232 |

**Lectura:** la **climatología es el baseline** (mediana 0,218, holdout 0,198). El **híbrido GBM es el mejor modelo ML** (media 0,237, holdout ML 0,213); gana los folds 1 y 2 y pierde 3, 4 y 5 por márgenes chicos. La ventaja del híbrido sobre la climatología que había en el target viejo (0,274 vs 0,298) se reduce con el target corregido, pero el híbrido sigue siendo el mejor ML y el modelo final del proyecto. La carga del edificio es más plana; el baseline es fuerte.

El bundle final es el **híbrido GBM**:

```text
models/pronostico_24h_corregido.joblib
```

Demo con la serie corregida:

```text
Energía 24 h: 282,6 kWh
Pico:         13,30 kW a las 11:00
```

### Selección de modelos

Se probaron 11 candidatos: climatología, climatología por día de semana, Ridge directo/residual, GBM directo, GBM residual (actual/shallow/strong), Random Forest residual, MLP directa y MLP residual. Selección con folds 1–4; fold 5 como holdout.

| Modelo | Media 1–5 | Fold 5 |
|---|---:|---:|
| Climatología (baseline) | 0,238 | **0,198** |
| **Híbrido GBM** | **0,237** | **0,213** |
| MLP directa | 0,240 | 0,233 |
| GBM directo | 0,264 | 0,219 |
| RF residual | 0,243 | 0,221 |
| MLP residual | 0,254 | 0,252 |
| Ridge residual | 0,264 | 0,255 |

**Decisión:** el **híbrido GBM** es el mejor modelo ML (media 0,237 y mejor holdout ML 0,213). La climatología es el baseline (mejor mediana y holdout global). La MLP directa es competitiva pero inestable. Detalle completo en `SELECCION_MODELO.md`.

## 4. Modelo semanal corregido

25 días completos; el modelo final es **climatología pura**, sin naive:

| Modelo | MAE (kWh/día) | RMSE | MAPE | Cobertura 80 % | Skill vs naive |
|---|---:|---:|---:|---:|---:|
| **Climatología** | **3,408** | **4,867** | **1,23 %** | **82,1 %** | **+34,7 %** |
| Climatología + naive | 3,892 | 6,094 | 1,40 % | 81,0 % | 0 % |

**El naive fallback ya no ayuda.** En la serie corregida, el mismo día de la semana anterior es peor que la media del tipo de día; usarlo empeora el MAE (3,892 vs 3,408) y el skill vs climatología cae a −14,2 %. El modelo final es **climatología sola**.

## 5. Proyección 2027 corregida

| Indicador | Valor |
|---|---:|
| Feriados 2027 | 19 |
| En día laboral | 16 |
| Energía proyectada por feriado | 263,1 kWh/día |
| Día laboral comparable | 282,4 kWh/día |
| Ahorro medio vs laboral | 19,3 kWh/día |
| Ahorro total | 308 kWh |
| Feriados con riesgo alto | 0 |

El **8-12-2027** (miércoles) se proyecta en **263,1 kWh** vs **282,4 kWh** de un miércoles normal. No es un día de riesgo de consumo alto; es un día de bajo consumo. El ahorro es menor que en el target viejo (19,3 vs 36,1 kWh/día) porque la carga del edificio es más plana.

**Predicción del feriado 8-12 (2026 y 2027).** El modelo sabe que el día es feriado y usa el perfil de fin de semana, sin residuo:

```text
24 h: 10,87 a 11,10 kW; energía 263,3 kWh
Pico: 11,10 kW a las 10:00
Diario: 263,1 kWh  [258,1, 269,7]
Día laboral comparable: 282,4 kWh
Ahorro: 19,3 kWh
p_excede: 0,326 | riesgo alto: no
```

El 24 h y el semanal son coherentes (263,3 vs 263,1 kWh). El 2026-12-08 (martes) y el 2027-12-08 (miércoles) dan prácticamente lo mismo porque el prior es el perfil de fin de semana. Archivos: `reports/tables/01_feriado_8dic.csv` y `01_feriado_8dic_24h.csv`; script `analysis/forecast_holiday_dec8.py`.

## 6. Qué cambia en el proyecto

1. **Los números absolutos viejos están en la escala sesgada.** El `MAE 0,274 kW`, `150 kWh/día`, `3,6 kWh/día` y el `16-11 = 131,3 kWh` no son la potencia activa real. La escala corregida es ~2×; el 16-11 corregido es **262,9 kWh**.
2. **Los patrones relativos se mantienen.** El perfil, el fin de semana y el feriado siguen; lo que cambia es la escala.
3. **El modelo real es más simple.** Con la serie corregida, la **climatología** gana en 24 h y en semanal. El híbrido GBM y la MLP no aportan; la carga del edificio es plana.
4. **El chatbot cambia de foco.** Con una carga plana, las alertas de “consumo alto” son menos útiles; el valor está en anomalías, calidad de energía y mantenimiento. La proyección 2027 sigue sirviendo para planificar feriados.
5. **La prueba del 8-12 usa la serie corregida.** El script `analysis/prospective_test.py` ya carga `potencia_horaria_corregida.csv` por defecto y usa climatología pura. La serie actual termina el 30-11; faltan datos hasta el 7-12.

## 7. Archivos y scripts

| Archivo | Qué es |
|---|---|
| `analysis/build_corrected_series.py` | Corrige el P viejo y une el tramo nuevo |
| `analysis/retrain_corrected_24h.py` | Reentrena el 24 h corregido |
| `analysis/build_corrected_24h_bundle.py` | Genera el bundle de climatología corregida |
| `analysis/weekly_model_corrected.py` | Reentrena el semanal corregido |
| `reports/tables/01_metricas_folds_corregido.csv` | MAE/RMSE por fold corregido |
| `reports/tables/01_resumen_corregido.csv` | Resumen 24 h corregido |
| `reports/tables/01_semanal_backtest_corregido.csv` | Backtest semanal corregido |
| `reports/tables/01_feriados_2027_corregido.csv` | Proyección 2027 corregida |
| `models/pronostico_24h_corregido.joblib` | Bundle 24 h climatología corregida |

## 8. Caveat

La evidencia de que el PF viejo está mal es fuerte (misma `S`, `I` y `V`; `P` exactamente `S × 0,511`; el nuevo `P` es `S × 0,990`), pero conviene confirmar con el manual o la configuración del medidor. Si el PF viejo fuera real, la diferencia sería un cambio de carga, no un error de medición; el nuevo analizador seguiría siendo la referencia para la energía activa.
