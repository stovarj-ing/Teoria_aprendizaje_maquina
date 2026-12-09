# Pronóstico de potencia activa a 24 h — resumen

**Problema.** Estimar la curva horaria de potencia activa del edificio 200 (Universidad Nacional, sede Manizales) para las próximas 24 horas, con energía diaria y pico, para planificación y avisos.

**Datos.** Serie del medidor 200 y del analizador nuevo. El `P` original está sesgado por un factor de potencia mal medido; se corrige con `P = S × 0,99`. Quedan **814 horas válidas y 25 días completos**. La serie de trabajo se completó hasta el 7-12 por remuestreo de días reales (182 horas, con respaldo y mapa).

**Modelo.** Híbrido:

```text
y_hat(h) = c(h, tipo de día) + g(x_h)
```

`c` es la climatología por hora y tipo de día (48 celdas); `g` es un GBM sobre el residuo con persistencia, calendario y **ocupación programada de las salas**. Si el día es feriado, `g = 0` y se usa la celda de fin de semana.

## Números

| Prueba | Resultado |
|---|---:|
| Selección de 11 modelos (5 folds) | Híbrido: mediana **0,224 kW**, media 0,237, holdout 0,213 |
| Con ocupación como feature | mediana **0,214**, media 0,204 |
| Backtest rolling diario (24 días) | mediana **1,18 kWh (0,43 %)**, media 1,66 (0,60 %) |
| MAE horario fuera de muestra | **0,127 kW** |
| Feriado 16-11 | 263,34 vs 262,91 kWh · **0,43 kWh (0,16 %)** |
| Feriado 8-12 (pronóstico congelado) | **263,3 kWh**, pico 11,10 kW a las 10:00 |
| Banda del 80 % | σ por hora: **0,14 kW** de noche, **0,50 kW** a las 17:00 |
| Índice de consumo esperado | r = 0,927, **86 %** de la varianza |
| R² fuera de muestra (5 folds) | **0,861** |
| Horas dentro de ±0,5 kW | **86,4 %** |
| Horas dentro de ±1,0 kW | **99,8 %** |
| Loss de test (MSE de la predicción) | 0,128 |

## Variables exógenas

| Variable | r | Dentro de la misma hora |
|---|---:|---:|
| Ocupación (oficinas) | **0,920** | **0,776** |
| Ocupación total (salas + oficinas) | 0,912 | 0,781 |
| Radiación difusa (mejor clima) | 0,567 | 0,012 |
| Feriado vs laboral | — | −19,6 kWh/día (−6,9 %) |

La ocupación **sobrevive al control por hora**; el clima no. Las oficinas están activas de 6:00 a 20:00 y en esas horas la potencia media sube **+1,31 kW (+12 %)**. El clima se probó y no mejora el MAE: es un descriptor, no un predictor.

## Entregables

| Qué | Dónde |
|---|---|
| Notebook ejecutado | `01_forecast_potencia.ipynb` |
| Modelo y bundle | `forecast.py`, `models/pronostico_24h_corregido.joblib` |
| Dashboard (4 pestañas) | `dashboard.py` |
| Avisos por Telegram | `alerts.py` (programado 07:00) |
| Recomendaciones con documentos oficiales | `rag/`, `RAG.md` |
| Análisis de exógenas y benchmark | `EXOGENAS_Y_BENCHMARK.md` |
| Pruebas | `tests/`, 15 tests |

## Límites

- 25 días reales y **un solo feriado**. Las diferencias menores a 0,01 kW no son significativas.
- El pico no está garantizado: el modelo predice la curva media.
- La banda es empírica, no un intervalo con garantía.
- La ocupación cubre hasta el 9-12; fuera de ese rango se usa la media por hora y tipo de día.
- La prueba prospectiva del 8-12 queda pendiente de datos reales.

**En una frase.** El consumo del bloque es de ocupación, no térmico: un híbrido de calendario y ocupación estima la energía del día con un error típico de **0,44 %** y acierta el feriado dentro de **0,16 %**.
