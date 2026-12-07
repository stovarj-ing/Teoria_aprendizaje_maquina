"""Comparación: híbrido GBM vs MLP (perceptrones) en los mismos 5 folds.

Modelos:
- híbrido GBM (actual): climatología + GBM del residuo.
- MLP directa: red sobre y.
- MLP híbrida: climatología + MLP del residuo.

La MLP usa embeddings para hora y día de semana, estandarización,
dropout, weight decay y early stopping con validación temporal.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

H = 24
h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert("America/Bogota")
h = h[["P", "n"]].copy()

h["lag1"] = h["P"].shift(1)
h["lag24"] = h["P"].shift(24)
h["lag168"] = h["P"].shift(168)
h["roll3"] = h["P"].rolling(3).mean()
h["roll6"] = h["P"].rolling(6).mean()
h["roll24"] = h["P"].rolling(24).mean()
h["std24"] = h["P"].rolling(24).std()

rows = []
for t in h.index:
    if t + pd.Timedelta(hours=H) > h.index.max():
        break
    p0 = h.loc[t, "P"]
    if np.isnan(p0):
        continue

    def g(col, default):
        v = h.loc[t, col]
        return default if np.isnan(v) else v

    lag24 = g("lag24", p0); lag168 = g("lag168", lag24)
    roll3 = g("roll3", p0); roll6 = g("roll6", p0); roll24 = g("roll24", p0)
    std24 = g("std24", 0.0); lag1 = g("lag1", p0)
    for k in range(1, H + 1):
        tt = t + pd.Timedelta(hours=k)
        y = h.loc[tt, "P"]
        if np.isnan(y):
            continue
        prev_day = h["P"].get(tt - pd.Timedelta(hours=24), np.nan)
        if np.isnan(prev_day):
            continue
        prev_week = h["P"].get(tt - pd.Timedelta(hours=168), np.nan)
        if np.isnan(prev_week):
            prev_week = prev_day
        a1 = 2 * np.pi * tt.hour / 24
        ad = 2 * np.pi * tt.dayofweek / 7
        rows.append(dict(origin=t, target=tt, origin_day=t.date(), horizon=k, y=y,
                         P_origin=p0, lag1=lag1, lag24=lag24, lag168=lag168,
                         roll3=roll3, roll6=roll6, roll24=roll24, std24=std24,
                         prev_day=prev_day, prev_week=prev_week,
                         target_hour=tt.hour, target_dow=tt.dayofweek,
                         target_weekend=int(tt.dayofweek >= 5),
                         origin_hour=t.hour, origin_dow=t.dayofweek,
                         hour_sin1=np.sin(a1), hour_cos1=np.cos(a1),
                         hour_sin2=np.sin(2*a1), hour_cos2=np.cos(2*a1),
                         hour_sin3=np.sin(3*a1), hour_cos3=np.cos(3*a1),
                         dow_sin=np.sin(ad), dow_cos=np.cos(ad)))
df = pd.DataFrame(rows)

FEATURES = ["horizon", "P_origin", "lag1", "lag24", "lag168",
            "roll3", "roll6", "roll24", "std24",
            "prev_day", "prev_week", "target_hour", "target_dow",
            "target_weekend", "origin_hour", "origin_dow",
            "hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2",
            "hour_sin3", "hour_cos3", "dow_sin", "dow_cos"]
NUM = [f for f in FEATURES if f not in ("target_hour", "target_dow")]

days = np.array(sorted(set(df["origin_day"])))
blocks = np.array_split(days, 6)


class MLP(nn.Module):
    def __init__(self, n_num, hidden=(64, 32), p=0.1, emb_hour=4, emb_dow=3):
        super().__init__()
        self.hour_emb = nn.Embedding(24, emb_hour)
        self.dow_emb = nn.Embedding(7, emb_dow)
        d = n_num + emb_hour + emb_dow
        layers = []
        for hh in hidden:
            layers += [nn.Linear(d, hh), nn.ReLU(), nn.Dropout(p)]
            d = hh
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, xn, xh, xd):
        e = torch.cat([xn, self.hour_emb(xh), self.dow_emb(xd)], dim=1)
        return self.net(e).squeeze(1)


def _tensors(frame, scaler_num, scaler_y=None):
    xn = torch.tensor(scaler_num.transform(frame[NUM]), dtype=torch.float32)
    xh = torch.tensor(frame["target_hour"].values.astype(np.int64), dtype=torch.long)
    xd = torch.tensor(frame["target_dow"].values.astype(np.int64), dtype=torch.long)
    y = None
    if scaler_y is not None:
        y = torch.tensor(scaler_y.transform(frame[["y"]].values).ravel(), dtype=torch.float32)
    return xn, xh, xd, y


def fit_mlp(fit, val, full, target_col="y", seed=0, max_epochs=150, patience=25,
            batch=256, early_stopping=False):
    torch.manual_seed(seed)
    np.random.seed(seed)

    fit = fit.copy(); val = val.copy(); full = full.copy()
    for f in (fit, val, full):
        f["y"] = f[target_col]

    def run_train(xn, xh, xd, y, epochs):
        m = MLP(len(NUM))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        n = len(y)
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(n)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = loss_fn(m(xn[idx], xh[idx], xd[idx]), y[idx])
                loss.backward()
                opt.step()
        return m

    sc_num = StandardScaler().fit(fit[NUM])
    sc_y = StandardScaler().fit(fit[["y"]])
    xn_f, xh_f, xd_f, y_f = _tensors(fit, sc_num, sc_y)
    xn_v, xh_v, xd_v, y_v = _tensors(val, sc_num, sc_y)

    if not early_stopping:
        full["y"] = full[target_col]
        sc_num_full = StandardScaler().fit(full[NUM])
        sc_y_full = StandardScaler().fit(full[["y"]])
        xn_full, xh_full, xd_full, y_full = _tensors(full, sc_num_full, sc_y_full)
        model_full = run_train(xn_full, xh_full, xd_full, y_full, max_epochs)
        return model_full, sc_num_full, sc_y_full, max_epochs

    # early stopping con validación temporal
    model = MLP(len(NUM))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best = float("inf"); best_ep = 0; best_state = None
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(y_f))
        for i in range(0, len(y_f), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(xn_f[idx], xh_f[idx], xd_f[idx]), y_f[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_fn(model(xn_v, xh_v, xd_v), y_v))
        if v < best - 1e-5:
            best = v; best_ep = ep + 1
            best_state = {k: vv.detach().clone() for k, vv in model.state_dict().items()}
        if ep + 1 - best_ep >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    full["y"] = full[target_col]
    sc_num_full = StandardScaler().fit(full[NUM])
    sc_y_full = StandardScaler().fit(full[["y"]])
    xn_full, xh_full, xd_full, y_full = _tensors(full, sc_num_full, sc_y_full)
    model_full = run_train(xn_full, xh_full, xd_full, y_full, max(1, best_ep))
    return model_full, sc_num_full, sc_y_full, best_ep


def predict_mlp(model, scaler_num, scaler_y, frame):
    xn, xh, xd, _ = _tensors(frame, scaler_num)
    model.eval()
    with torch.no_grad():
        p = model(xn, xh, xd).numpy().reshape(-1, 1)
    return scaler_y.inverse_transform(p).ravel()


def main():
    out = []
    for k in range(1, 6):
        train_days = set().union(*blocks[:k])
        test_days = set(blocks[k])
        tr = df[df.origin_day.isin(train_days)].copy()
        te = df[df.origin_day.isin(test_days)].copy()
        if len(te) == 0:
            continue

        clim = tr.groupby(["target_hour", "target_weekend"])["y"].mean()
        for x in (tr, te):
            x["clim"] = [clim.get((a, b), tr["y"].mean()) for a, b in zip(x.target_hour, x.target_weekend)]
        tr["resid"] = tr["y"] - tr["clim"]
        te["resid"] = te["y"] - te["clim"]

        # validación temporal: últimos 20% de los días de train
        dtr = sorted(set(tr["origin_day"]))
        n_val = max(1, int(round(0.2 * len(dtr))))
        val_days = set(dtr[-n_val:])
        fit_days = set(dtr[:-n_val])
        fit = tr[tr.origin_day.isin(fit_days)].copy()
        val = tr[tr.origin_day.isin(val_days)].copy()

        # 1) híbrido GBM (referencia)
        t0 = time.time()
        gbm = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03,
                                            max_iter=150, l2_regularization=10.0,
                                            min_samples_leaf=30, random_state=0)
        gbm.fit(tr[FEATURES], tr["resid"])
        p_tr = tr["clim"] + gbm.predict(tr[FEATURES])
        p_te = te["clim"] + gbm.predict(te[FEATURES])
        out.append({"fold": k, "modelo": "hibrido_gbm",
                    "MAE_train": mean_absolute_error(tr.y, p_tr),
                    "MAE_test": mean_absolute_error(te.y, p_te),
                    "RMSE_test": mean_squared_error(te.y, p_te) ** 0.5,
                    "segundos": time.time() - t0})

        # 2) MLP directa sobre y
        t0 = time.time()
        m, scn, scy, ep = fit_mlp(fit, val, tr, target_col="y", seed=0,
                                  early_stopping=False, max_epochs=150)
        p_tr = predict_mlp(m, scn, scy, tr)
        p_te = predict_mlp(m, scn, scy, te)
        out.append({"fold": k, "modelo": "mlp_y", "epocas": ep,
                    "MAE_train": mean_absolute_error(tr.y, p_tr),
                    "MAE_test": mean_absolute_error(te.y, p_te),
                    "RMSE_test": mean_squared_error(te.y, p_te) ** 0.5,
                    "segundos": time.time() - t0})

        # 3) MLP híbrida sobre el residuo
        t0 = time.time()
        m2, scn2, scy2, ep2 = fit_mlp(fit, val, tr, target_col="resid", seed=0,
                                      early_stopping=False, max_epochs=150)
        p_tr = tr["clim"] + predict_mlp(m2, scn2, scy2, tr)
        p_te = te["clim"] + predict_mlp(m2, scn2, scy2, te)
        out.append({"fold": k, "modelo": "mlp_residuo", "epocas": ep2,
                    "MAE_train": mean_absolute_error(tr.y, p_tr),
                    "MAE_test": mean_absolute_error(te.y, p_te),
                    "RMSE_test": mean_squared_error(te.y, p_te) ** 0.5,
                    "segundos": time.time() - t0})

        print(f"fold {k} listo")

    res = pd.DataFrame(out)
    res["gap"] = res["MAE_test"] - res["MAE_train"]
    res.to_csv(TAB / "01_comparacion_redes.csv", index=False)

    print("\nMAE test por fold:")
    piv = res.pivot(index="fold", columns="modelo", values="MAE_test")
    print(piv.round(3).to_string())
    print("\nResumen:")
    summ = res.groupby("modelo").agg(
        MAE_test_mediana=("MAE_test", "median"),
        MAE_test_media=("MAE_test", "mean"),
        RMSE_test_mediana=("RMSE_test", "median"),
        gap_mediano=("gap", "median"),
    ).sort_values("MAE_test_mediana")
    print(summ.round(3).to_string())

    # gráfico de barras
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    s = summ["MAE_test_mediana"]
    ax.barh(s.index, s.values, color=["#111111", "#2e8b57", "#d9822b"][:len(s)])
    ax.set_xlabel("MAE test mediano (kW)")
    ax.set_title("Comparación: híbrido vs MLP (5 folds)")
    for i, v in enumerate(s.values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    fig.savefig(FIG / "03_comparacion_redes.png", dpi=150, bbox_inches="tight")
    print("\nGuardado en", TAB / "01_comparacion_redes.csv")


if __name__ == "__main__":
    main()
