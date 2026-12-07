"""Selección de modelos sobre la serie corregida.

Candidatos: climatología, Ridge, GBM (varias regularizaciones), Random Forest
y MLP residual/directa. Selección con folds 1-4; fold 5 como holdout final.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "reports" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

H = 24
h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria_corregida.csv", index_col=0)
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


def _tensors(frame, scn, scy=None):
    xn = torch.tensor(scn.transform(frame[NUM]), dtype=torch.float32)
    xh = torch.tensor(frame["target_hour"].values.astype(np.int64), dtype=torch.long)
    xd = torch.tensor(frame["target_dow"].values.astype(np.int64), dtype=torch.long)
    y = None
    if scy is not None:
        y = torch.tensor(scy.transform(frame[["y"]].values).ravel(), dtype=torch.float32)
    return xn, xh, xd, y


def fit_mlp(train, target_col="y", seed=0, epochs=150, batch=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = train.copy()
    tr["y"] = tr[target_col]
    scn = StandardScaler().fit(tr[NUM])
    scy = StandardScaler().fit(tr[["y"]])
    xn, xh, xd, y = _tensors(tr, scn, scy)
    m = MLP(len(NUM))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    n = len(y)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(m(xn[idx], xh[idx], xd[idx]), y[idx]).backward()
            opt.step()
    return m, scn, scy


def pred_mlp(m, scn, scy, frame):
    xn, xh, xd, _ = _tensors(frame, scn)
    m.eval()
    with torch.no_grad():
        p = m(xn, xh, xd).numpy().reshape(-1, 1)
    return scy.inverse_transform(p).ravel()


def climb(tr, te, group_cols, fallback=None):
    clim = tr.groupby(group_cols)["y"].mean()
    fb = tr["y"].mean() if fallback is None else fallback
    return np.array([clim.get(tuple(v), fb) for v in te[group_cols].values]), clim, fb


def main():
    results = []
    for k in range(1, 6):
        train_days = set().union(*blocks[:k])
        test_days = set(blocks[k])
        tr = df[df.origin_day.isin(train_days)].copy()
        te = df[df.origin_day.isin(test_days)].copy()
        if len(te) == 0:
            continue
        c48_map = tr.groupby(["target_hour", "target_weekend"])["y"].mean()
        tr["clim48"] = [c48_map.get((a, b), tr["y"].mean()) for a, b in zip(tr.target_hour, tr.target_weekend)]
        te["clim48"] = [c48_map.get((a, b), tr["y"].mean()) for a, b in zip(te.target_hour, te.target_weekend)]
        tr["resid"] = tr["y"] - tr["clim48"]
        te["resid"] = te["y"] - te["clim48"]

        def add(name, pred, t0):
            results.append({"fold": k, "modelo": name,
                            "MAE": mean_absolute_error(te.y, pred),
                            "RMSE": mean_squared_error(te.y, pred) ** 0.5,
                            "segundos": time.time() - t0})

        # baseline 48
        t0 = time.time(); add("clim48", te["clim48"].values, t0)
        # baseline 168
        t0 = time.time()
        p168, _, fb168 = climb(tr, te, ["target_hour", "target_dow"])
        add("clim168", p168, t0)

        # Ridge directo
        t0 = time.time()
        ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))])
        ridge.fit(tr[FEATURES], tr["y"])
        add("ridge_directo", ridge.predict(te[FEATURES]), t0)

        # Ridge residual
        t0 = time.time()
        ridge_r = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))])
        ridge_r.fit(tr[FEATURES], tr["resid"])
        add("ridge_residuo", te["clim48"].values + ridge_r.predict(te[FEATURES]), t0)

        # GBM directo
        t0 = time.time()
        gbm_d = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05,
                                              max_iter=500, l2_regularization=1.0,
                                              min_samples_leaf=15, random_state=0)
        gbm_d.fit(tr[FEATURES], tr["y"])
        add("gbm_directo", gbm_d.predict(te[FEATURES]), t0)

        # GBM residual actual
        t0 = time.time()
        gbm_r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03,
                                              max_iter=150, l2_regularization=10.0,
                                              min_samples_leaf=30, random_state=0)
        gbm_r.fit(tr[FEATURES], tr["resid"])
        add("gbm_res_actual", te["clim48"].values + gbm_r.predict(te[FEATURES]), t0)

        # GBM residual superficial
        t0 = time.time()
        gbm_s = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.03,
                                              max_iter=100, l2_regularization=20.0,
                                              min_samples_leaf=30, random_state=0)
        gbm_s.fit(tr[FEATURES], tr["resid"])
        add("gbm_res_shallow", te["clim48"].values + gbm_s.predict(te[FEATURES]), t0)

        # GBM residual fuerte
        t0 = time.time()
        gbm_f = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02,
                                              max_iter=200, l2_regularization=50.0,
                                              min_samples_leaf=50, random_state=0)
        gbm_f.fit(tr[FEATURES], tr["resid"])
        add("gbm_res_strong", te["clim48"].values + gbm_f.predict(te[FEATURES]), t0)

        # Random Forest residual
        t0 = time.time()
        rf = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                   max_features=0.6, n_jobs=-1, random_state=0)
        rf.fit(tr[FEATURES], tr["resid"])
        add("rf_residuo", te["clim48"].values + rf.predict(te[FEATURES]), t0)

        # MLP residual
        t0 = time.time()
        m, scn, scy = fit_mlp(tr, target_col="resid", seed=0, epochs=150)
        add("mlp_residuo", te["clim48"].values + pred_mlp(m, scn, scy, te), t0)

        # MLP directa
        t0 = time.time()
        m2, scn2, scy2 = fit_mlp(tr, target_col="y", seed=0, epochs=150)
        add("mlp_directa", pred_mlp(m2, scn2, scy2, te), t0)

        print(f"fold {k} listo")

    res = pd.DataFrame(results)
    res.to_csv(TAB / "01_seleccion_modelos_corregido.csv", index=False)
    piv = res.pivot(index="fold", columns="modelo", values="MAE")
    print("\nMAE por fold:")
    print(piv.round(3).to_string())
    summ = res.groupby("modelo").agg(
        MAE_mediana=("MAE", "median"), MAE_media=("MAE", "mean"),
        RMSE_mediana=("RMSE", "median"), segundos=("segundos", "mean"),
    ).sort_values("MAE_mediana")
    print("\nResumen:")
    print(summ.round(3).to_string())
    sel = summ.drop(index=[i for i in ["clim48", "clim168"] if i in summ.index])
    print("\nMejor modelo ML (mediana folds 1-5):", sel.index[0], "->", round(sel.iloc[0]["MAE_mediana"], 3))
    print("Baseline clim48:", round(summ.loc["clim48", "MAE_mediana"], 3))
    print("Fold 5 por modelo:")
    print(piv.loc[5].round(3).sort_values().to_string())


if __name__ == "__main__":
    main()
