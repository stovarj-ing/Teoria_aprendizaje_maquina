# Diagrama de flujo del modelo híbrido 24 h

Este documento muestra cómo se construye una predicción con el modelo híbrido: **climatología por hora/tipo de día + GBM del residuo**. Las fórmulas están en texto plano para que se lean en cualquier visor.

![Flujo del modelo híbrido](reports/figures/02_flujo_hibrido.png)

---

## 1. Diagrama de bloques

```text
                         +----------------------+
                         |  1. ENTRADA          |
                         |  P_s, s <= t0        |
                         |  calendario          |
                         |  h = 1..24           |
                         +----------+-----------+
                                    |
                                    v
                         +----------------------+
                         |  2. FEATURES         |
                         |  x(t0,h)             |
                         |  lags, roll, std     |
                         |  prev_day, prev_week |
                         |  hora, dow, weekend  |
                         |  h, Fourier          |
                         +----+------------+----+
                              |            |
              +---------------+            +----------------+
              |                                             |
              v                                             v
   +----------------------+                    +----------------------+
   | 3A. CLIMATOLOGÍA     |                    | 3B. GBM DEL RESIDUO  |
   | c(h,w) = media de y  |                    | r = y - c(h,w)       |
   | 48 celdas            |                    | g(x) ≈ r             |
   +----------+-----------+                    +----------+-----------+
              |                                             |
              +------------------+--------------------------+
                                 |
                                 v
                      +----------------------+
                      | 4. SUMA HÍBRIDA      |
                      | y_hat = c(h,w)+g(x)  |
                      +----------+-----------+
                                 |
                                 v
                      +----------------------+
                      | 5. VECTOR 24 h       |
                      | y_hat(t0+1..t0+24)   |
                      +----------+-----------+
                                 |
                                 v
                      +----------------------+
                      | 6. POST-PROCESO      |
                      | energía, pico,       |
                      | intervalo, anomalía, |
                      | alerta y sugerencia  |
                      +----------------------+
```

**Versión Mermaid** (editable en GitHub/Obsidian):

```mermaid
flowchart TD
    A["1. Entrada<br/>P_s, s <= t0<br/>calendario<br/>h = 1..24"] --> B["2. Features x(t0,h)<br/>lags, roll, std<br/>prev_day, prev_week<br/>hora, dow, weekend, Fourier"]
    B --> C["3A. Climatología<br/>c(h,w) = media de y<br/>48 celdas"]
    B --> D["3B. GBM del residuo<br/>r = y - c(h,w)<br/>g(x) ~ r"]
    C --> E["4. Suma híbrida<br/>y_hat = c + g"]
    D --> E
    E --> F["5. Vector 24 h<br/>y_hat(t0+1..t0+24)"]
    F --> G["6. Post-proceso<br/>energía, pico, intervalo, anomalía, alerta"]
```

---

## 2. Matemática de cada bloque

### Bloque 1 — Entrada

```text
P_s          : potencia horaria observada, s <= t0
t0           : origen del pronóstico
h            : horizonte, h = 1..24
calendario   : hora, día de semana y fin de semana de t0+h
```

El modelo recibe la historia hasta `t0` y el calendario del futuro. El calendario es determinista; no es una predicción.

### Bloque 2 — Features

Para cada horizonte `h` se construye un vector:

```text
x(t0,h) = [
    P_t0, lag1, lag24, lag168,
    roll3, roll6, roll24, std24,
    prev_day, prev_week,
    hora, dow, weekend,
    h,
    Fourier(hora), Fourier(dow)
]
```

Con:

```text
lag1     = P(t0 - 1)
lag24    = P(t0 - 24)
lag168   = P(t0 - 168)
roll3    = media de P(t0-2 .. t0)
roll6    = media de P(t0-5 .. t0)
roll24   = media de P(t0-23 .. t0)
std24    = desviación estándar de P(t0-23 .. t0)
prev_day = P(t0 + h - 24)      <- misma hora del día anterior
prev_week= P(t0 + h - 168)     <- misma hora de la semana anterior
```

**Por qué no hay fuga:**

```text
h <= 24    =>  t0 + h - 24 <= t0
h <= 24    =>  t0 + h - 168 < t0
```

`prev_day` y `prev_week` son valores pasados, no futuros. El target es `P(t0+h)`, con `h > 0`: estrictamente futuro.

### Bloque 3A — Climatología

Para cada hora `h` y tipo de día `w` (0 = laboral, 1 = fin de semana):

```text
c(h,w) = (1 / n_hw) * sum(y_i)
```

La suma recorre las filas de entrenamiento cuya hora es `h` y cuyo tipo de día es `w`.

- Son `24 x 2 = 48` celdas.
- Es el estimador de máxima verosimilitud bajo un modelo de celda constante.
- Es una **tabla**, no una función: no generaliza a combinaciones no vistas.
- Es el **prior** del modelo: aporta el perfil típico.

### Bloque 3B — GBM del residuo

Primero se calcula el residuo de cada fila de entrenamiento:

```text
r_i = y_i - c(h_i, w_i)
```

El GBM se entrena para predecir `r`, no `y`:

```text
g(x) = nu * sum_{m=1}^{M} T_m(x)
```

- `T_m`: árbol de regresión.
- `nu`: tasa de aprendizaje.
- `M`: número de árboles.
- Cada árbol se ajusta a los residuos que quedan.
- El valor de una hoja `R_jm` con `n` filas es:

```text
gamma_jm = sum(r_i) / (n_jm + lambda)
```

- `lambda`: penalización L2 sobre el valor de la hoja.
- Hiperparámetros usados: `depth=3`, `M=150`, `nu=0.03`, `lambda=10`, `min_samples_leaf=30`.

**Interpretación:** el GBM no reconstruye el perfil; solo aprende la **corrección** respecto del perfil. Es equivalente a un GBM con un offset no constante igual a `c(h,w)`.

### Bloque 4 — Suma híbrida

```text
y_hat(t0+h) = c(h,w) + g(x(t0,h))
```

La identidad del error es:

```text
y - y_hat = (y - c) - g = r - g
```

- Si `g = 0`, el modelo es la climatología.
- Si `c = 0`, el modelo es el GBM puro.
- El híbrido contiene a los dos.

### Bloque 5 — Vector de 24 h

```text
y_hat = ( y_hat(t0+1), y_hat(t0+2), ..., y_hat(t0+24) )
```

Es un pronóstico **directo multi-horizonte**: cada `h` se predice desde `t0`, sin usar predicciones intermedias. No hay recursión ni acumulación de errores.

### Bloque 6 — Post-proceso

**Energía diaria:**

```text
E_hat = sum_{h=1}^{24} y_hat(t0+h)     [kWh]
```

**Pico:**

```text
P_max = max_h y_hat(t0+h)
h*    = argmax_h y_hat(t0+h)
```

**Intervalo:**

```text
[ y_hat + q10,  y_hat + q90 ]
```

donde `q10` y `q90` son los cuantiles empíricos de los residuos.

**Anomalía (después del hecho):**

```text
z = (E_hat - E) / sigma
```

Si `|z| > 3`, se marca anomalía.

**Alerta y sugerencia:** el chatbot usa el nivel de alerta, la probabilidad de exceder el umbral y la sugerencia asociada.

---

## 3. Ejemplo numérico

Para el **17-11-2026 a las 10:00**, con origen en el 16-11 a las 23:00:

```text
c(10, laboral) = 9,90 kW      <- perfil típico
g(x)           = +0,19 kW     <- corrección del GBM
y_hat          = 10,09 kW
real           = 10,03 kW

error climatología = +0,14 kW
error híbrido      = +0,06 kW
```

La climatología se queda corta; el GBM la corrige hacia arriba; el híbrido queda más cerca.

A las 15:00 del mismo día:

```text
c(15, laboral) = 9,19 kW
g(x)           = +0,27 kW
y_hat          = 9,46 kW
real           = 10,89 kW
```

El híbrido mejora, pero no alcanza el pico. El modelo predice la **media**, no el máximo.

---

## 4. Por qué funciona

```text
Varianza total = varianza del perfil + varianza del residuo
```

- La climatología captura el perfil, que explica la mayor parte de la varianza.
- El GBM solo aprende la desviación, que es más pequeña y más estacionaria.
- Si el GBM aprendiera `y` desde cero, tendría que reconstruir el perfil con 25 días: overfitting.
- Si solo aprende `r`, el perfil queda protegido y la corrección es pequeña.

Resultados (mediana de 5 folds):

| Modelo | MAE | RMSE | Skill |
|---|---:|---:|---:|
| **Híbrido** | **0,274** | **0,454** | **0,634** |
| Climatología | 0,298 | 0,477 | 0,574 |
| GBM puro | 0,307 | 0,474 | 0,600 |

El híbrido mejora ~8 % a la climatología y ~11 % al GBM puro.

**La parte honesta:** en el fold 5 el híbrido sube a `0,643 kW` y la climatología le gana por `0,011 kW`. La causa principal es el 16-11 festivo. Sin ese día, el híbrido baja a `0,212 kW` y su `R²` sube a `0,961`. El modelo es bueno en el régimen normal; falla cuando cambia el régimen y falta el covariado.

---

## 5. El modelo semanal no es este híbrido

Para evitar confusiones:

| Modelo | Cómo funciona | Para qué |
|---|---|---|
| **Híbrido 24 h** | climatología + GBM del residuo | Curva horaria y pico del día 1 |
| **Semanal chatbot** | climatología 4 tipos + prior de feriado + naive fallback | 7 energías diarias para la semana |

El semanal **no usa GBM**: con 17 días completos, un GBM o un Ridge sobreajustan. Se probó Ridge y empeoró el backtest (`5,87` vs `5,43 kWh`). Por eso el semanal es climatología + reglas, no el híbrido.

---

## 6. Archivos

| Archivo | Qué es |
|---|---|
| `reports/figures/02_flujo_hibrido.png` | Diagrama de flujo |
| `reports/figures/02_flujo_hibrido.svg` | Versión vectorial |
| `analysis/draw_flow.py` | Script que genera el diagrama |
| `FORMULACION_MATEMATICA.md` | Desarrollo matemático completo |
