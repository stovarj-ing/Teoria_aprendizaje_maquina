"""Índice de consumo esperado (ICE): una sola variable que combina
hora, tipo de día y clima.

ICE(t) = c(hora, tipo de día) + w(clima)

- `c` es la climatología por celda (48 celdas: 24 horas x laboral/fin de semana).
- `w` es un ajuste lineal sobre las variables climáticas.

Se reporta la correlación múltiple del índice con la potencia y cuánto
agrega el clima, con validación cruzada por día (GroupKFold), para que el
número no sea optimista. El objetivo es descriptivo, no mejorar el modelo.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from calendar_co import is_holiday  # noqa: E402

TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
CLIMA = ROOT / "data" / "processed" / "clima_horario.csv"
TZ = "America/Bogota"

WEATHER = ["temperature_2m", "relative_humidity_2m", "cloud_cover",
           "shortwave_radiation", "precipitation", "pressure_msl", "wind_speed_10m"]


def load() -> pd.DataFrame:
    h = pd.read_csv(HOURLY, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    p = h["P"].rename("P").sort_index()

    w = pd.read_csv(CLIMA, index_col=0)
    w.index = pd.to_datetime(w.index)
    w.index = w.index.tz_localize(TZ) if w.index.tz is None else w.index.tz_convert(TZ)
    w = w.dropna(axis=1, how="all")

    df = pd.concat([p, w[WEATHER]], axis=1).dropna()
    df["hora"] = df.index.hour
    df["dow"] = df.index.dayofweek
    df["feriado"] = [int(is_holiday(t.date())) for t in df.index]
    df["weekend"] = ((df["dow"] >= 5) | (df["feriado"] == 1)).astype(int)
    df["celda"] = df["hora"] * 2 + df["weekend"]
    df["fecha"] = df.index.date
    return df


def onehot(celda: pd.Series, categorias) -> pd.DataFrame:
    return pd.DataFrame(
        {f"celda_{c}": (celda == c).astype(float) for c in categorias},
        index=celda.index,
    )


def cv_scores(X: pd.DataFrame, y: pd.Series, groups, alpha=1.0):
    """Predicciones fuera de muestra por día y R²."""
    oof = np.full(len(y), np.nan)
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(X, y, groups):
        model = Ridge(alpha=alpha)
        model.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = model.predict(X.iloc[te])
    ss_res = float(np.sum((y - oof) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot
    r = float(np.corrcoef(y, oof)[0, 1])
    return oof, r, r2


def main():
    df = load()
    y = df["P"]
    groups = df["fecha"].values
    cats = sorted(df["celda"].unique())

    X_cell = onehot(df["celda"], cats)
    scaler = StandardScaler()
    X_w = pd.DataFrame(scaler.fit_transform(df[WEATHER]), columns=WEATHER, index=df.index)
    X_full = pd.concat([X_cell, X_w], axis=1)

    oof_cell, r_cell, r2_cell = cv_scores(X_cell, y, groups)
    oof_full, r_full, r2_full = cv_scores(X_full, y, groups)

    print("=== Índice de consumo esperado (validación cruzada por día) ===")
    print(f"n = {len(df)} horas | {df['fecha'].nunique()} días")
    print(f"Solo hora x tipo de día : r = {r_cell:.3f}  R2 = {r2_cell:.3f}")
    print(f"Con clima agregado      : r = {r_full:.3f}  R2 = {r2_full:.3f}")
    print(f"Aporte del clima        : dR2 = {r2_full - r2_cell:+.4f}")

    # correlación de cada bloque por separado (fuera de muestra)
    oof_w, r_w, r2_w = cv_scores(X_w, y, groups)
    print(f"Solo clima              : r = {r_w:.3f}  R2 = {r2_w:.3f}")

    # en muestra, para comparar
    m = Ridge(alpha=1.0).fit(X_full, y)
    pred_in = m.predict(X_full)
    r_in = float(np.corrcoef(y, pred_in)[0, 1])
    print(f"En muestra (referencia) : r = {r_in:.3f}  R2 = {1 - np.sum((y-pred_in)**2)/np.sum((y-y.mean())**2):.3f}")

    # Spearman del índice fuera de muestra
    rho = float(stats.spearmanr(y, oof_full)[0])
    print(f"Spearman del índice     : rho = {rho:.3f}")

    out = pd.DataFrame({
        "ts": df.index,
        "P": y.values,
        "ICE": oof_full,
        "ICE_sin_clima": oof_cell,
        "celda": df["celda"].values,
        "hora": df["hora"].values,
        "weekend": df["weekend"].values,
    })
    out.to_csv(TAB / "01_indice_consumo.csv", index=False)
    print("\nGuardado en", TAB / "01_indice_consumo.csv")

    # figura: dispersión y serie de una semana
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    ax.scatter(out["P"], out["ICE"], s=12, alpha=0.45, color="#2563eb", edgecolor="none")
    lo = min(out["P"].min(), out["ICE"].min())
    hi = max(out["P"].max(), out["ICE"].max())
    ax.plot([lo, hi], [lo, hi], "--", color="#94a3b8", linewidth=1.2)
    ax.set_xlabel("Potencia observada (kW)")
    ax.set_ylabel("Índice de consumo esperado (kW)")
    ax.set_title(f"Índice vs. real — r = {r_full:.3f}, R² = {r2_full:.3f}", fontsize=11, fontweight="bold")
    ax.grid(color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    sem = out[(out["ts"] >= "2026-11-16") & (out["ts"] < "2026-11-23")]
    ax.plot(sem["ts"], sem["P"], color="#0f172a", linewidth=2, label="Observado")
    ax.plot(sem["ts"], sem["ICE"], color="#2563eb", linewidth=2, label="Índice")
    ax.set_title("Una semana: 16-11 (feriado) al 22-11", fontsize=11, fontweight="bold")
    ax.set_ylabel("Potencia (kW)")
    ax.legend(frameon=False, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG / "07_indice_consumo.png", dpi=200, facecolor="white")
    fig.savefig(FIG / "07_indice_consumo.svg", facecolor="white")
    print("Figura guardada en", FIG / "07_indice_consumo.png")


if __name__ == "__main__":
    main()
