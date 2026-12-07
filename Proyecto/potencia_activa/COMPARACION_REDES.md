# Comparación: híbrido GBM vs perceptrones (MLP)

**Pregunta:** ¿se puede hacer el modelo con capas y perceptrones, de manera correcta y con buena precisión? ¿Es realizable? ¿Cómo se compara con el híbrido?

**Respuesta corta:** sí, es realizable; se entrenó una MLP con embeddings, dropout y validación temporal. **No supera de forma clara al híbrido.** La MLP directa gana en mediana pero es inestable; la MLP sobre el residuo es competitiva y es la mejor variante neuronal. El híbrido GBM sigue siendo el modelo principal por estabilidad e interpretabilidad.

![Comparación híbrido vs MLP](reports/figures/03_comparacion_redes.png)

---

## 1. Arquitectura de la MLP

Se probaron dos variantes con la misma arquitectura:

| Variante | Target | Predicción |
|---|---|---|
| **MLP directa** | `y = P(t0+h)` | `y_hat = MLP(x)` |
| **MLP residual** | `r = y - c(h,w)` | `y_hat = c(h,w) + MLP(x)` |

**Arquitectura:**

```text
Entrada:
  - 22 features numéricas estandarizadas
  - embedding de hora:    24 -> 4
  - embedding de día:      7 -> 3

Red:
  concat(22 + 4 + 3 = 29)
    -> Linear(29, 64) -> ReLU -> Dropout(0.1)
    -> Linear(64, 32) -> ReLU -> Dropout(0.1)
    -> Linear(32, 1)

Pérdida:      MSE
Optimizador:  Adam (lr=1e-3, weight_decay=1e-4)
Batch:        256
Épocas:       150 fijas
Parámetros:   ~4.150
```

La MLP residual usa exactamente la misma red, pero el target es `r = y - c(h,w)`. La climatología se suma afuera.

## 2. Validación

- **Mismos 5 folds** que el híbrido: bloques cronológicos de días de origen, sin shuffle.
- **Mismas features** y mismo split train/test.
- **Sin ajuste de hiperparámetros con test**: la arquitectura se fijó a priori.
- **Sin early stopping en la comparación final**: en los primeros folds la validación temporal tendría un solo día; eso haría el early stopping poco confiable. Se usan 150 épocas fijas para todas las variantes.
- Estandarización ajustada solo con train.
- La MLP se reentrena con todo el train después de la validación.

## 3. Resultados por fold

MAE test (kW):

| Fold | Híbrido GBM | MLP residual | MLP directa |
|---:|---:|---:|---:|
| 1 | 0,392 | **0,383** | 0,804 |
| 2 | **0,274** | 0,276 | 0,258 |
| 3 | **0,220** | 0,250 | 0,208 |
| 4 | 0,259 | **0,230** | 0,239 |
| 5 | 0,643 | **0,634** | 0,660 |

**Resumen:**

| Modelo | MAE mediana | MAE media | RMSE mediana | Brecha mediana |
|---|---:|---:|---:|---:|
| Híbrido GBM | 0,274 | 0,358 | 0,454 | 0,229 |
| MLP residual | 0,276 | **0,354** | **0,412** | 0,266 |
| MLP directa | **0,258** | 0,434 | 0,404 | 0,212 |

## 4. Lectura honesta

**La MLP directa tiene la mejor mediana (0,258), pero la peor media (0,434).** ¿Por qué? Porque en el fold 1 explota: `0,804 kW` contra `0,392` del híbrido. La mediana esconde ese fracaso. En folds 2–4 es competitiva o mejor; en el fold 5 vuelve a quedar atrás. Es **inestable**.

**La MLP residual es la mejor variante neuronal:** media `0,354` vs `0,358`, RMSE mediana `0,412` vs `0,454`, y sigue de cerca al híbrido en todos los folds. Pero la mediana es levemente peor (`0,276` vs `0,274`) y la brecha train/test es mayor (`0,266` vs `0,229`). No es un triunfo claro.

**El híbrido GBM sigue siendo el más estable:** no gana todos los folds, pero no tiene un fold catastrófico como la MLP directa. Es más interpretable y más rápido de entrenar.

## 5. Por qué la MLP no despega

1. **Datos efectivos.** Hay 573 orígenes y 30 días; las ventanas se solapan. El tamaño efectivo es de decenas de días, no de 10.227 filas.
2. **Capacidad.** La MLP tiene ~4.150 parámetros; el híbrido tiene 48 celdas + 150 árboles × 8 hojas ≈ 1.248. Más capacidad con los mismos datos es más sobreajuste.
3. **El prior de la climatología.** El híbrido recibe el perfil como prior; la MLP directa tiene que aprenderlo desde cero. La MLP residual hereda ese prior y por eso es más estable.
4. **Brecha train/test.** En el fold 1 la MLP directa tiene `MAE_train ≈ 0,049` y `MAE_test ≈ 0,804`; memoriza el train pequeño y no generaliza.

## 6. ¿Qué haría si el curso exige una red?

- **Usar la MLP residual**, no la MLP directa: es la variante más estable y compite con el híbrido.
- **Mantener el híbrido GBM como modelo principal** y presentar la MLP como comparación. La conclusión honesta es: “la red es realizable, pero con 30 días no supera al híbrido; con 3–6 meses de datos podría mejorar”.
- **No ajustar la red contra el test.** La arquitectura se fija a priori; si se prueba más de una, se reporta la comparación completa.
- **Reportar mediana y media**, no solo la mediana. La MLP directa parece mejor por mediana, pero su media la delata.

## 7. Archivos

| Archivo | Qué es |
|---|---|
| `analysis/neural_comparison.py` | Entrena y evalúa híbrido vs MLP en los 5 folds |
| `analysis/plot_neural_comparison.py` | Genera el gráfico comparativo |
| `reports/tables/01_comparacion_redes.csv` | Resultados por fold |
| `reports/figures/03_comparacion_redes.png` | Gráfico de mediana/media y por fold |

## 8. Reproducción

```powershell
cd repo\Proyecto\potencia_activa
python analysis\neural_comparison.py
python analysis\plot_neural_comparison.py
```

La comparación es reproducible con `random_state=0` y semillas fijas de PyTorch.
