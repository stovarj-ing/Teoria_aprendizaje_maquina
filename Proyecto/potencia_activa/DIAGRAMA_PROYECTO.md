# Flujo del proyecto y matemática de la predicción

Este documento muestra **todo el flujo** del proyecto, desde los datos crudos hasta el chatbot, con el foco en **cómo se construye la predicción** y qué ecuaciones se aplican en cada bloque.

![Flujo del proyecto](reports/figures/05_flujo_proyecto.png)

---

## 1. Flujo completo

```text
[1] Fuentes de datos
     Medidor 200 (1 min): P, S, I, V, PF
     Analizador (5 min): energía activa/aparente, V/I por fase, PF
              |
              v
[2] Corrección PF y unión
     P_viejo = S x 0.99
     P_nuevo = E_activa / dt
     serie corregida: 814 h válidas, 28 días, 25 completos
              |
      +-------+--------------------------+
      |                                  |
      v                                  v
[3] Serie horaria                 [3b] Serie diaria
    P(t) = media horaria              E(d) = suma de P
      |                                  |
      v                                  v
[4] Features x(t0,h)              [4b] Modelo semanal
    lags, rolls, std,                 E_hat(d) = mu_tipo(d)
    prev_day, prev_week,              tipo = laboral/sab/dom/feriado
    calendario, h, Fourier            mu_feriado = mu_fin_de_semana
      |                                  |
      v                                  v
[5] Modelo 24 h                   [5b] Pronóstico semanal
    normal:  y_hat = c + g            7 energías diarias
    feriado: y_hat = c(h,1), g=0      intervalo 80 %
      |                                proyección 2027
      v                                  |
[6] Predicción 24 h                      |
    y_hat(t0+1..t0+24)                   |
      |                                  |
      v                                  |
[7] Post-proceso                         |
    energía, pico, intervalo, anomalía   |
      |                                  |
      +----------------+-----------------+
                       |
                       v
[8] Chatbot: alarmas, sugerencias y planificación
```

---

## 2. Matemática de cada bloque

### Bloque 1–2 — Datos y corrección PF

El medidor viejo reporta `P` con un PF erróneo. Se corrige con la energía aparente `S`:

```text
P_corr(t) = S(t) * PF_ref,     PF_ref = 0.99
```

El analizador nuevo reporta energía activa por intervalo. La potencia media es:

```text
P(t) = E_activa(t) / dt
```

Validación 21-11: `P_corr` = 254,0 kWh vs analizador 262,6 kWh; diferencia 3,27 %.

### Bloque 3 — Serie horaria y diaria

```text
P(t) = (1/n_t) * sum(P_minuto)
E(d) = sum_{t in dia d} P(t)
```

Reglas: una hora con menos de 30 min es faltante; un día con menos de 20 h no es completo.

### Bloque 4 — Features

Para un origen `t0` y horizonte `h`:

```text
x(t0,h) = [
    P_t0, lag1, lag24, lag168,
    roll3, roll6, roll24, std24,
    prev_day = P(t0+h-24),
    prev_week = P(t0+h-168),
    hora, dow, weekend, h,
    Fourier(hora), Fourier(dow)
]
```

Todas las features son medibles en `t0`; el target es `P(t0+h)`.

### Bloque 5 — Climatología

```text
c(h,w) = (1/n_hw) * sum(y_i)
```

`h` = hora, `w` = 1 si fin de semana o feriado, 0 si laboral. Son 48 celdas. Es el **baseline** y el **prior** del híbrido.

Para feriado:

```text
c(h, feriado) = c(h, fin de semana)
```

### Bloque 6 — GBM del residuo

```text
r = y - c(h,w)
g(x) = nu * sum_{m=1}^{M} T_m(x)
y_hat = c(h,w) + g(x)
```

El GBM no aprende `y`: aprende el residuo `r`. La pérdida es cuadrática:

```text
L = sum_i (r_i - g(x_i))^2 + lambda * complejidad(g)
```

En cada iteración:

```text
r_i^(m) = y_i - F_(m-1)(x_i)
gamma_jm = sum(r_i) / (n_jm + lambda)
F_m = F_(m-1) + nu * gamma_jm
```

Hiperparámetros: `depth=3`, `M=150`, `nu=0.03`, `lambda=10`, `min_samples_leaf=30`.

### Bloque 7 — Post-proceso

```text
E_hat = sum_h y_hat(t0+h)          [kWh]
P_max = max_h y_hat
h* = argmax_h y_hat
intervalo = [y_hat + q10, y_hat + q90]
z = (E_hat - E) / sigma
```

### Bloque 8 — Semanal y chatbot

```text
E_hat(d) = mu_tipo(d)
tipo = laboral / sabado / domingo / feriado
mu_feriado = mu_fin_de_semana
```

El semanal no usa GBM: con 25 días completos y una carga plana, la climatología es suficiente. El chatbot usa:

- 24 h para la curva del día 1.
- Semanal para la semana y la proyección 2027.
- Alarmas si `p_excede > 0.5/0.8` o si el límite superior supera el umbral.
- Sugerencias de mantenimiento, equipos encendidos y calidad de energía.

---

## 3. ¿Cómo converge matemáticamente?

Hay dos mecanismos distintos:

### 3.1 Climatología: solución cerrada

La media por celda minimiza el error cuadrático:

```text
d/dc sum(y_i - c)^2 = 0  =>  c = media(y_i)
```

No hay iteración ni optimizador. Es un promedio.

### 3.2 GBM: descenso funcional por gradiente

El GBM minimiza la pérdida cuadrática en el espacio de funciones:

```text
F_0(x) = c(h,w)                  <- offset: la climatología
F_m(x) = F_(m-1)(x) + nu * T_m(x)
```

En cada iteración:

1. Se calcula el gradiente negativo del loss: `y - F_(m-1)`, que es el residuo.
2. Se ajusta un árbol `T_m` a ese residuo.
3. Cada hoja toma el paso de Newton `gamma = sum(r)/(n + lambda)`.
4. Se actualiza con `nu = 0.03`.

Con `nu` suficientemente chico, la pérdida de entrenamiento **decrece en cada iteración** y converge a un mínimo local. No es SGD ni Adam: es **gradient boosting**, un descenso por gradiente en el espacio de funciones. La convergencia se detiene a las 150 iteraciones; el holdout decide si el modelo generaliza.

### 3.3 Híbrido: identidad del error

```text
y - y_hat = (y - c) - g = r - g
```

El error del híbrido es el error del GBM sobre el residuo. Si `g = 0`, es la climatología; si `c = 0`, es el GBM puro. El híbrido contiene a los dos.

### 3.4 Selección del modelo

No hay convergencia de optimizador en la selección: hay **validación temporal**. Se probaron 11 modelos con 5 folds; se seleccionó con folds 1–4 y se evaluó en el fold 5. El híbrido GBM es el mejor ML:

```text
híbrido:  MAE 0.224 (mediana), 0.237 (media), 0.213 (holdout)
climatología: 0.218 (mediana), 0.238 (media), 0.198 (holdout)
MLP directa: 0.233 (mediana), 0.240 (media), 0.233 (holdout)
```

---

## 4. Ejemplo real: 26-11-2026

Origen: 25-11 a las 23:00. Target: 26-11, 24 horas. Modelo: híbrido corregido.

| Hora | c(h,w) | g(x) | y_hat | real |
|---:|---:|---:|---:|---:|
| 00:00 | 11,021 | −0,035 | 10,987 | 10,974 |
| 04:00 | 11,011 | −0,020 | 10,991 | 10,920 |
| 08:00 | 12,373 | −0,102 | 12,271 | 12,269 |
| 10:00 | 13,133 | −0,077 | 13,057 | 13,227 |
| 12:00 | 12,474 | −0,104 | 12,370 | 12,448 |
| 16:00 | 12,678 | −0,100 | 12,579 | 12,620 |
| 20:00 | 11,060 | +0,005 | 11,065 | 11,170 |
| 23:00 | 11,006 | −0,020 | 10,986 | 11,105 |

**Resultado del día:**

```text
Energía pronosticada: 281,32 kWh
Energía real:         282,80 kWh
Error:                 −1,48 kWh (−0,52 %)
Pico pronosticado:     13,126 kW
Pico real:             13,227 kW
MAE en las 24 h:        0,0955 kW
```

La ecuación aplicada, hora por hora, es:

```text
y_hat(t) = c(hora(t), tipo_dia(t)) + g(x(t0, h))
```

Por ejemplo, a las 10:00:

```text
c(10, laboral) = 13,133 kW
g(x)           = -0,077 kW
y_hat          = 13,057 kW
real           = 13,227 kW
```

El GBM corrige la climatología hacia abajo; en esa hora el real queda por encima, pero el error diario es solo 0,52 %.

---

## 5. Ejemplo feriado: 8-12

El modelo **sabe que es feriado** y usa el perfil de fin de semana, sin residuo:

```text
y_hat(t) = c(hora(t), 1)
```

Resultado:

```text
Energía 24 h: 263,3 kWh
Pico:         11,10 kW a las 10:00
Diario:       263,1 kWh  [258,1, 269,7]
Día laboral:  282,4 kWh
Ahorro:       19,3 kWh
p_excede:     0,326
Riesgo alto:  no
```

El 2026-12-08 (martes) y el 2027-12-08 (miércoles) dan prácticamente lo mismo porque el prior es el perfil de fin de semana.

---

## 6. Precisión y seguridad

| Métrica | 24 h híbrido |
|---|---:|
| MAE horario | 0,224 kW (mediana); 0,238 (media); 0,213 (holdout) |
| RMSE | 0,478 kW |
| MAPE | 2,09 %; holdout 1,85 % |
| Error diario mediano | 2,15 kWh (0,82 %) |
| Error feriado 16-11 | 0,43 kWh (0,16 %) con la regla de fin de semana |
| Skill vs naive | 46,4 % |
| Skill vs climatología | 0,2 % |

**Seguridad operativa:** es un modelo de planificación, no de control automático. El baseline es fuerte, el pico no está garantizado y la muestra es corta (25 días completos). Se usa con intervalo, margen y revisión humana.

---

## 7. Archivos

| Archivo | Qué es |
|---|---|
| `reports/figures/05_flujo_proyecto.png` | Diagrama del flujo completo |
| `analysis/draw_project_flow.py` | Script que genera el diagrama |
| `FORMULACION_MATEMATICA.md` | Desarrollo matemático completo |
| `DIAGRAMA_MODELO.md` | Flujo detallado del híbrido 24 h |
| `SELECCION_MODELO.md` | Selección de los 11 modelos |
| `CORRECCION_PF.md` | Corrección del target por el PF |
| `analysis/forecast_holiday_dec8.py` | Predicción del feriado 8-12 |
