"""End-to-end demand forecasting pipeline.

Generates a synthetic retail panel, compares baselines with ML on a 7-day-ahead task,
adds split-conformal prediction intervals, and exports docs/data.js for the dashboard.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge

from metrics import bias, conformal_quantile, mae, rmse, wape

SEED, HORIZON, DAYS = 42, 7, 730
N_CAL, N_TEST = 60, 84
OUT = Path(__file__).resolve().parents[1] / "docs" / "data.js"
FEATURES = ["lag_7", "lag_14", "lag_21", "lag_28", "roll_mean_28", "dow", "month", "promo", "price", "sku"]
LABELS = {"lag_7": "Demand 7 days ago", "lag_14": "Demand 14 days ago", "lag_21": "Demand 21 days ago",
          "lag_28": "Demand 28 days ago", "roll_mean_28": "28-day average", "dow": "Day of week",
          "month": "Month", "promo": "Promotion", "price": "Price", "sku": "Product"}


def make_data(rng):
    """12 products: 9 steady sellers and 3 slow, intermittent ones."""
    dates = pd.date_range("2023-01-01", periods=DAYS)
    rows = []
    for s in range(12):
        slow = s >= 9
        base = rng.uniform(1.2, 2.5) if slow else rng.uniform(18, 70)
        t = np.arange(DAYS)
        weekly = 1 + rng.uniform(.15, .4) * np.sin(2 * np.pi * (t - rng.integers(7)) / 7)
        yearly = 1 + rng.uniform(.1, .35) * np.sin(2 * np.pi * (t - rng.integers(365)) / 365)
        trend = 1 + rng.uniform(-.1, .3) * t / DAYS
        promo = (rng.random(DAYS) < .08).astype(int)
        price = rng.uniform(4, 40) * (1 - .2 * promo)
        mu = base * weekly * yearly * trend * (1 + .6 * promo)
        rows.append(pd.DataFrame({"date": dates, "sku": s, "promo": promo, "price": price.round(2),
                                  "demand": rng.poisson(mu * rng.gamma(40, 1 / 40, DAYS))}))
    return pd.concat(rows, ignore_index=True)


def add_features(df):
    df = df.sort_values(["sku", "date"]).copy()
    g = df.groupby("sku")["demand"]
    for k in (7, 14, 21, 28):  # lags >= horizon, so no leakage
        df[f"lag_{k}"] = g.shift(k)
    df["roll_mean_28"] = g.transform(lambda x: x.shift(HORIZON).rolling(28).mean())
    df["dow"], df["month"] = df["date"].dt.dayofweek, df["date"].dt.month
    return df.dropna().reset_index(drop=True)


def main():
    rng = np.random.default_rng(SEED)
    df = add_features(make_data(rng))
    days = np.sort(df["date"].unique())
    test_start, cal_start = days[-N_TEST], days[-N_TEST - N_CAL]
    tr, cal, te = df[df.date < cal_start], df[(df.date >= cal_start) & (df.date < test_start)], df[df.date >= test_start].copy()

    ridge = Ridge(alpha=1.0).fit(tr[FEATURES[:-1]], tr.demand)
    gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=.06, categorical_features=[FEATURES.index("sku")],
                                        random_state=SEED).fit(tr[FEATURES], tr.demand)
    preds = {
        "Seasonal naive": lambda d: d["lag_7"].values,
        "28-day average": lambda d: d["roll_mean_28"].values,
        "Ridge regression": lambda d: np.clip(ridge.predict(d[FEATURES[:-1]]), 0, None),
        "Gradient boosting": lambda d: np.clip(gbm.predict(d[FEATURES]), 0, None),
    }
    metrics = {n: {"WAPE": wape(te.demand, f(te)), "RMSE": rmse(te.demand, f(te)),
                   "MAE": mae(te.demand, f(te)), "Bias": bias(te.demand, f(te))} for n, f in preds.items()}

    # Conformal intervals: one half-width per product from the calibration window.
    te["ml"], te["naive"] = preds["Gradient boosting"](te), preds["Seasonal naive"](te)
    cal_res = (cal.demand - np.clip(gbm.predict(cal[FEATURES]), 0, None)).abs()
    q = {s: conformal_quantile(cal_res[cal.sku == s], .9) for s in te.sku.unique()}
    te["lo"] = (te.ml - te.sku.map(q)).clip(lower=0)
    te["hi"] = te.ml + te.sku.map(q)
    coverage = float(((te.demand >= te.lo) & (te.demand <= te.hi)).mean())

    daily = te.groupby("date")[["demand", "ml", "naive", "lo", "hi"]].sum().round(1)
    skus = [{"sku": f"SKU-{s + 1:02d}", "avg_demand": round(float(g.demand.mean()), 1), "unit_cost": round(float(g.price.mean()), 2),
             "sigma_ml": round(float((g.demand - g.ml).std()), 2), "sigma_naive": round(float((g.demand - g.naive).std()), 2),
             "wape_ml": round(wape(g.demand, g.ml), 3), "wape_naive": round(wape(g.demand, g.naive), 3),
             "intermittent": bool((g.demand == 0).mean() > .1)} for s, g in te.groupby("sku")]

    imp = permutation_importance(gbm, te[FEATURES], te.demand, n_repeats=3, random_state=SEED, scoring="neg_mean_absolute_error")
    importance = sorted(({"feature": LABELS[f], "value": round(float(v), 3)} for f, v in zip(FEATURES, imp.importances_mean)),
                        key=lambda d: -d["value"])

    result = {"metrics": {m: {k: round(v, 4) for k, v in d.items()} for m, d in metrics.items()}, "coverage": round(coverage, 3),
              "dates": [str(d.date()) for d in daily.index], "series": {c: daily[c].tolist() for c in daily.columns},
              "skus": skus, "importance": importance, "horizon": HORIZON, "test_days": N_TEST}
    OUT.write_text("window.RESULTS = " + json.dumps(result) + ";\n")
    for n, m in metrics.items():
        print(f"{n:18s} WAPE {m['WAPE']:.3f}  RMSE {m['RMSE']:.2f}  Bias {m['Bias']:+.3f}")
    print(f"90% interval coverage: {coverage:.3f}  ->  {OUT}")


if __name__ == "__main__":
    main()
