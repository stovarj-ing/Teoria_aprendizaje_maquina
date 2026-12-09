"""Genera y ejecuta la libreta del proyecto con la serie corregida.

La libreta usa la serie corregida por el PF, el híbrido climatología + GBM y
la regla de feriado. Los resultados de selección, backtest y análisis se leen
de las tablas ya calculadas; la libreta entrena el híbrido en vivo para
mostrar el pipeline completo.
"""

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent
MD = new_markdown_cell
CODE = new_code_cell


def build(cells, filename):
    path = ROOT / filename
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    nbformat.write(nb, path)
    print(f"Ejecutando {filename} ...")
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.write(nb, path)
    print(f"OK {path}")


cells = [
    MD(r"""# Pronóstico de potencia activa a 24 horas

**Objetivo:** predecir la potencia activa del bloque universitario en las próximas **24 horas**, con resolución horaria.

**Enfoque:** pronóstico multi-paso directo. Para cada hora de origen $t_0$, el modelo predice los 24 valores futuros:

$$
\hat Y_{t_0+h}=f_\theta(x_{t_0},h),\qquad h=1,\dots,24.
$$

**Modelo final:** híbrido entre una climatología por hora y tipo de día y un GBM sobre el residuo:

$$
\hat y(h) = c(h,w) + g(x_h),
$$

con una regla explícita: si el día es **feriado**, $g=0$ y se usa la celda de fin de semana.

> **Serie corregida.** El `P` original está sesgado por un factor de potencia mal medido. El analizador nuevo mide un PF ≈ 0,99, así que la serie se reconstruye con $P = S \times 0{,}99$. Todos los resultados de esta libreta usan la serie corregida.
"""),

    CODE("""import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

pd.set_option("display.width", 180)
plt.rcParams.update({
    "figure.figsize": (11, 4), "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
})

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
TZ = "America/Bogota"
TAB = ROOT / "reports" / "tables"
print("Directorio:", ROOT)"""),

    MD(r"""## 1. Datos

Serie horaria corregida. Una hora con menos de 30 minutos de datos queda como faltante; no se imputa. Un día es **completo** si tiene sus 24 horas."""),

    CODE("""h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria_corregida.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
h = h.sort_index()
p = h["P"]

valid = p.dropna()
diario = pd.DataFrame({
    "energia_kwh": p.resample("1D").sum(min_count=24),
    "horas": p.resample("1D").count(),
})
diario["completo"] = diario["horas"] >= 24

print(f"Horas válidas: {len(valid)} de {len(p)}")
print(f"Rango: {valid.index.min():%Y-%m-%d %H:%M} a {valid.index.max():%Y-%m-%d %H:%M}")
print(f"Días completos: {int(diario['completo'].sum())} de {len(diario)}")

fig, ax = plt.subplots()
valid.plot(ax=ax, lw=0.8, color="#1f3a5f")
ax.set_title("Serie horaria corregida")
ax.set_ylabel("Potencia activa (kW)")
ax.set_xlabel("")
plt.tight_layout()
plt.show()"""),

    MD(r"""### Corrección del factor de potencia

El medidor viejo reporta `P = S × 0,51`, casi la mitad de la energía activa real. Con el PF medido por el analizador (≈0,99), la corrección es `P = S × 0,99`. La validación del 21-11 compara esa serie corregida con la energía activa del analizador:"""),

    CODE("""val = pd.read_csv(TAB / "01_correccion_validacion.csv")
display(val.round(2))
print(f"Ratio de energía nueva/vieja: {float(val['ratio_kwh'].iloc[0]):.2f}")
print(f"Diferencia: {float(val['dif_%'].iloc[0]):.2f} %")"""),

    MD(r"""## 2. Análisis exploratorio

El perfil horario separa **laboral** de **fin de semana**. La autocorrelación dice cuánto pesa el pasado reciente y el mismo día anterior."""),

    CODE("""hora = valid.index.hour
finde = (valid.index.dayofweek >= 5).astype(int)
perfil = valid.groupby([hora, finde]).mean().unstack()
perfil.columns = ["laboral", "fin de semana"]

lags = [1, 2, 3, 6, 12, 24, 48, 168]
acf = [float(valid.corr(valid.shift(l))) for l in lags]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
perfil.plot(ax=axes[0], marker="o", ms=3)
axes[0].set_title("Perfil horario por tipo de día")
axes[0].set_xlabel("Hora")
axes[0].set_ylabel("kW")

axes[1].bar([str(l) for l in lags], acf, color="#2e8b57")
axes[1].set_title("Autocorrelación")
axes[1].set_xlabel("Rezago (h)")
axes[1].set_ylim(-0.15, 1)
plt.tight_layout()
plt.show()

display(pd.Series(acf, index=lags, name="r").round(3).to_frame())"""),

    MD(r"""### Ocupación programada

`data/recursos/horarios_s1_lelect.csv` trae la ocupación horaria de las tres salas y las cuatro oficinas. Es determinista y se conoce de antemano, así que entra al modelo como feature. La comparación con el clima es la parte defendible: **la ocupación sobrevive al control por hora, el clima no**."""),

    CODE("""from occupancy import FEATURES as OCUP_FEATURES, load_schedule

sched = load_schedule()
oc = pd.concat([valid.rename("P"), sched[OCUP_FEATURES]], axis=1).dropna()

r_ocup = oc["P"].corr(oc["ocupacion_total_s1"])
r_dentro = oc.groupby(oc.index.hour).apply(
    lambda g: g["P"].corr(g["ocupacion_total_s1"]), include_groups=False).mean()

oficina = oc["oficinas_activas"] > 0.05
print(f"r ocupación:            {r_ocup:.3f}")
print(f"r dentro de la hora:    {r_dentro:.3f}")
print(f"P en oficina vs fuera:  {oc.loc[oficina, 'P'].mean():.2f} vs "
      f"{oc.loc[~oficina, 'P'].mean():.2f} kW")

laboral = oc[oc.index.dayofweek < 5]
perfil_p = laboral.groupby(laboral.index.hour)["P"].mean()
perfil_oc = laboral.groupby(laboral.index.hour)["ocupacion_total_s1"].mean()

fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(perfil_p.index, perfil_oc.values, color="#cbd5e1", width=0.75, label="Ocupación")
ax.set_ylabel("Ocupación programada")
ax.set_xlabel("Hora")
ax2 = ax.twinx()
ax2.plot(perfil_p.index, perfil_p.values, color="#2563eb", lw=2.4, marker="o", ms=4)
ax2.set_ylabel("Potencia media (kW)")
ax.set_xticks(range(0, 24, 2))
ax.set_title("Curva laboral y ocupación programada")
plt.tight_layout()
plt.show()"""),

    MD(r"""**Lectura.** La persistencia a 1 h es alta (0,88) y cae rápido: a 24 h queda en 0,27 y a 168 h en 0,05. El nivel del día cambia, así que el mismo día anterior no alcanza. Por eso el modelo usa el perfil horario como esqueleto y el GBM solo corrige el nivel reciente.

## 3. Dataset multi-horizonte

Para cada hora de origen $t_0$ se arman 24 filas, una por horizonte. Las features son medibles en $t_0$ (sin fuga) o deterministas (calendario)."""),

    CODE("""H = 24
d = h[["P"]].copy()
d["lag1"] = d["P"].shift(1)
d["lag24"] = d["P"].shift(24)
d["lag168"] = d["P"].shift(168)
d["roll3"] = d["P"].rolling(3).mean()
d["roll6"] = d["P"].rolling(6).mean()
d["roll24"] = d["P"].rolling(24).mean()
d["std24"] = d["P"].rolling(24).std()

from calendar_co import is_holiday

filas = []
for t in d.index:
    if t + pd.Timedelta(hours=H) > d.index.max():
        break
    p0 = d.loc[t, "P"]
    if np.isnan(p0):
        continue

    def g(col, default):
        v = d.loc[t, col]
        return default if np.isnan(v) else v

    lag24 = g("lag24", p0)
    lag168 = g("lag168", lag24)
    roll3, roll6, roll24 = g("roll3", p0), g("roll6", p0), g("roll24", p0)
    std24, lag1 = g("std24", 0.0), g("lag1", p0)

    for k in range(1, H + 1):
        tt = t + pd.Timedelta(hours=k)
        y = d.loc[tt, "P"]
        if np.isnan(y):
            continue
        prev_day = d["P"].get(tt - pd.Timedelta(hours=24), np.nan)
        if np.isnan(prev_day):
            continue
        prev_week = d["P"].get(tt - pd.Timedelta(hours=168), np.nan)
        if np.isnan(prev_week):
            prev_week = prev_day
        a1 = 2 * np.pi * tt.hour / 24
        ad = 2 * np.pi * tt.dayofweek / 7
        filas.append(dict(
            origin=t, target=tt, origin_day=t.date(), horizon=k, y=y,
            P_origin=p0, lag1=lag1, lag24=lag24, lag168=lag168,
            roll3=roll3, roll6=roll6, roll24=roll24, std24=std24,
            prev_day=prev_day, prev_week=prev_week,
            target_hour=tt.hour, target_dow=tt.dayofweek,
            target_weekend=int(tt.dayofweek >= 5),
            feriado=int(is_holiday(tt.date())),
            origin_hour=t.hour, origin_dow=t.dayofweek,
            hour_sin1=np.sin(a1), hour_cos1=np.cos(a1),
            hour_sin2=np.sin(2 * a1), hour_cos2=np.cos(2 * a1),
            hour_sin3=np.sin(3 * a1), hour_cos3=np.cos(3 * a1),
            dow_sin=np.sin(ad), dow_cos=np.cos(ad),
        ))

df = pd.DataFrame(filas)

from occupancy import FEATURES as OCUP_FEATURES, load_schedule
sched = load_schedule()
df = df.merge(sched[OCUP_FEATURES], left_on="target", right_index=True, how="left")
print("Sin ocupación:", int(df[OCUP_FEATURES].isna().any(axis=1).sum()))

FEATURES = ["horizon", "P_origin", "lag1", "lag24", "lag168",
            "roll3", "roll6", "roll24", "std24",
            "prev_day", "prev_week", "target_hour", "target_dow",
            "target_weekend", "feriado", "origin_hour", "origin_dow",
            "hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2",
            "hour_sin3", "hour_cos3", "dow_sin", "dow_cos"] + OCUP_FEATURES

dias = np.array(sorted(set(df["origin_day"])))
blocks = np.array_split(dias, 6)
print(f"Filas: {len(df):,} | días de origen: {len(dias)}")
print("Bloques (días):", [len(b) for b in blocks])"""),

    MD(r"""## 4. Validación: climatología vs. híbrido

Cinco folds cronológicos: se entrena con los bloques anteriores y se evalúa con el siguiente. El fold 5 es el holdout final. La climatología usa la regla de producción: **feriado → celda de fin de semana**."""),

    CODE("""def evaluar_fold(k):
    train_days = set().union(*blocks[:k])
    test_days = set(blocks[k])
    tr = df[df.origin_day.isin(train_days)].copy()
    te = df[df.origin_day.isin(test_days)].copy()

    tr["weekend_prod"] = ((tr["target_dow"] >= 5) | (tr["feriado"] == 1)).astype(int)
    te["weekend_prod"] = ((te["target_dow"] >= 5) | (te["feriado"] == 1)).astype(int)

    c48 = tr.groupby(["target_hour", "weekend_prod"])["y"].mean()
    fb = float(tr["y"].mean())
    tr["clim"] = [c48.get((a, b), fb) for a, b in zip(tr.target_hour, tr.weekend_prod)]
    te["clim"] = [c48.get((a, b), fb) for a, b in zip(te.target_hour, te.weekend_prod)]
    tr["resid"] = tr["y"] - tr["clim"]

    gbm = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=150,
        l2_regularization=10.0, min_samples_leaf=30, random_state=0)
    gbm.fit(tr[FEATURES], tr["resid"])
    pred = te["clim"].values + gbm.predict(te[FEATURES])

    return {
        "fold": k,
        "clim48": mean_absolute_error(te.y, te["clim"]),
        "hibrido": mean_absolute_error(te.y, pred),
        "rmse_clim": mean_squared_error(te.y, te["clim"]) ** 0.5,
        "rmse_hib": mean_squared_error(te.y, pred) ** 0.5,
    }

res = pd.DataFrame([evaluar_fold(k) for k in range(1, 6)]).set_index("fold")
display(res.round(3))
print("Resumen:")
display(res[["clim48", "hibrido"]].agg(["median", "mean"]).round(3))"""),

    MD(r"""### Selección de 11 modelos

La comparación completa (climatología, Ridge, GBM, Random Forest, MLP) se corrió aparte y quedó en `reports/tables/01_seleccion_modelos_corregido.csv`. El híbrido es el mejor modelo ML; la climatología es el baseline. Esa selección no incluía la ocupación; el modelo desplegado sí la usa."""),

    CODE("""sel = pd.read_csv(TAB / "01_seleccion_modelos_corregido.csv")
piv = sel.pivot(index="fold", columns="modelo", values="MAE")
display(piv.round(3))

resumen = sel.groupby("modelo")["MAE"].agg(["median", "mean"]).sort_values("median")
resumen.columns = ["MAE mediana", "MAE media"]
display(resumen.round(3))"""),

    MD(r"""## 5. Modelo final y función de pronóstico

El bundle guarda la climatología, el fallback y el GBM del residuo, que ahora incluye la ocupación programada. `forecast_day(historia, bundle)` devuelve las próximas 24 horas desde la última hora válida y busca la ocupación de cada hora objetivo en el horario; si no la encuentra, usa la media por hora y tipo de día."""),

    CODE("""from forecast import forecast_day, forecast_holiday, summary_forecast

bundle = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")
print("Bundle:", bundle["tipo"], "| fallback:", round(bundle["fallback"], 3))

hist = p.loc[:"2026-11-28 23:00"].dropna()
fc = forecast_day(hist, bundle)
print("Ventana:", fc["target"].min(), "->", fc["target"].max())
display(fc.round({"P_hat": 3, "P_clim": 3, "resid_hat": 3}).head(8))
print(summary_forecast(fc))"""),

    CODE("""real29 = p.loc["2026-11-29":"2026-11-29 23:00"].dropna()
fig, ax = plt.subplots()
ax.fill_between(fc["target"], fc["lower"], fc["upper"], color="#2563eb", alpha=0.12,
                label="Banda 80 %")
ax.plot(real29.index, real29.values, color="#0f172a", lw=2, label="Real")
ax.plot(fc["target"], fc["P_hat"], color="#2563eb", lw=2.2, label="Pronóstico")
ax.plot(fc["target"], fc["P_clim"], color="#94a3b8", ls=":", lw=1.4, label="Climatología")
ax.set_title("Pronóstico del 29-11 con origen en el 28-11 23:00")
ax.set_ylabel("kW")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

err = summary_forecast(fc)["energia_kwh"] - real29.sum()
print(f"Energía: {summary_forecast(fc)['energia_kwh']:.1f} kWh vs {real29.sum():.1f} real "
      f"({err:+.2f} kWh)")
print(f"Sigma por hora: {fc['sigma'].min():.2f} a {fc['sigma'].max():.2f} kW")"""),

    MD(r"""### Regla de feriado

Si el día es festivo, el edificio no tiene ocupación laboral. El modelo usa la celda de fin de semana y **anula el residuo**: `g = 0`. Se valida con el 16-11, el único feriado medido."""),

    CODE("""fc16 = forecast_holiday("2026-11-16", bundle)
real16 = p.loc["2026-11-16":"2026-11-16 23:00"].dropna()
s16 = summary_forecast(fc16)
print(f"16-11: {s16['energia_kwh']:.2f} kWh vs {real16.sum():.2f} real "
      f"({s16['energia_kwh'] - real16.sum():+.2f} kWh)")
print(f"Pico: {s16['pico_kw']:.2f} kW a las {pd.Timestamp(s16['hora_pico']):%H:%M}")
print(f"MAE horario: {np.mean(np.abs(fc16.set_index('target')['P_hat'].reindex(real16.index).values - real16.values)):.4f} kW")

fc8 = forecast_holiday("2026-12-08", bundle)
s8 = summary_forecast(fc8)
print(f"\\n8-12-2026: {s8['energia_kwh']:.1f} kWh | pico {s8['pico_kw']:.2f} kW "
      f"a las {pd.Timestamp(s8['hora_pico']):%H:%M}")"""),

    MD(r"""## 6. Backtest rolling día por día

Cada día se pronostica solo con historia anterior. El resultado está en `reports/tables/01_backtest_diario_24h.csv`."""),

    CODE("""bt = pd.read_csv(TAB / "01_backtest_diario_24h.csv", parse_dates=["fecha"])
err = bt["pred_kwh"] - bt["real_kwh"]
ape = (err.abs() / bt["real_kwh"] * 100)

print(f"Días: {len(bt)}")
print(f"Error mediano: {err.abs().median():.2f} kWh ({ape.median():.2f} %)")
print(f"Error medio:   {err.abs().mean():.2f} kWh ({ape.mean():.2f} %)")
print(f"MAE horario:   {bt['mae_kw'].mean():.3f} kW")
print(f"Peor día:      {bt.loc[err.abs().idxmax(), 'fecha']:%d-%m-%Y} "
      f"({err.loc[err.abs().idxmax()]:+.2f} kWh)")

fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(bt["fecha"], bt["real_kwh"], color="#cbd5e1", width=0.7, label="Real")
ax.plot(bt["fecha"], bt["pred_kwh"], color="#2563eb", marker="o", ms=4, lw=2, label="Pronóstico")
ax.set_title("Backtest rolling: energía diaria")
ax.set_ylabel("kWh")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()"""),

    MD(r"""## 7. Variables exógenas y benchmark

El clima del campus se probó con Open-Meteo. Correlaciona en crudo (radiación difusa 0,57) pero no mejora el modelo. El feriado es la variable que manda."""),

    CODE("""corr = pd.read_csv(TAB / "01_clima_correlaciones_horarias.csv")
display(corr.head(8)[["variable", "r", "rho", "p"]].round(3))

fer = pd.read_csv(TAB / "01_feriado_efecto.csv")
display(fer.round(2))"""),

    CODE("""bench = pd.read_csv(TAB / "01_benchmark_modelos.csv")
bpiv = bench.pivot(index="fold", columns="modelo", values="MAE")
bres = pd.DataFrame({
    "MAE mediana": bpiv.median(),
    "MAE media": bpiv.mean(),
    "Holdout": bpiv.loc[5],
}).sort_values("MAE media")
display(bres.round(3))"""),

    MD(r"""### Interpretabilidad

Importancia por permutación en el fold 5. Los modelos directos se apoyan en la hora y el día de la semana; el híbrido, en el nivel reciente, porque la forma ya la pone la climatología. Ninguna variable climática aparece."""),

    CODE("""Image(filename=str(ROOT / "reports" / "figures" / "06_interpretabilidad.png"), width=900)"""),

    MD(r"""## 8. Limitaciones y próximos pasos

- **25 días completos y un solo feriado.** La climatología tiene ~25 muestras por celda laboral y ~7 por celda de fin de semana. Es un MVP metodológico, no un modelo de producción.
- **El clima no entra.** Se probó y no aporta; la carga es de ocupación.
- **El pico no está garantizado.** El modelo predice la curva media, no el máximo.
- **La banda es empírica por hora.** σ(hora) encogida hacia la global: se achica de noche y se abre en el pico. No es un intervalo garantizado.
- **La prueba prospectiva del 8-12** está definida y pendiente de datos reales.

**Para consolidar:** más meses de serie continua, un modelo de cuantiles para el intervalo y la prueba prospectiva del 8-12.

---

| Archivo | Qué es |
|---|---|
| `forecast.py` | `forecast_day`, `forecast_holiday`, `summary_forecast` |
| `models/pronostico_24h_corregido.joblib` | Climatología, fallback y GBM del residuo |
| `dashboard.py` | Interfaz Streamlit con 4 pestañas |
| `alerts.py` | Avisos del día por Telegram |
| `EXOGENAS_Y_BENCHMARK.md` | Clima, feriados, benchmark e interpretabilidad |
"""),
]

build(cells, "01_forecast_potencia.ipynb")
