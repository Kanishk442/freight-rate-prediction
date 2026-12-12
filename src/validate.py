"""Expanding-window time validation + unseen-city stress test."""
import numpy as np
import pandas as pd
from features import load, build_features, daily_market_index
from model import Model, clean_mask


def metrics(y, p, clean):
    ape = np.abs(p - y) / y
    return {"MAE": np.abs(p - y).mean(), "MAPE%": 100 * ape.mean(), "MedAPE%": 100 * ape.median(),
            "MAE_clean": np.abs(p - y)[clean].mean(), "MAPE_clean%": 100 * ape[clean].mean()}


def run(df, tr, te, X, kind):
    if kind == "baseline":
        band = pd.qcut(df.distance, 20, labels=False, duplicates="drop")
        rpm = df.posted_rate / df.distance
        table = rpm[tr].groupby([df.equipment[tr], band[tr]]).median()
        return np.array([table[(e, b)] for e, b in zip(df.equipment[te], band[te])]) * df.distance[te].to_numpy()
    return Model(kind).fit(df[tr], X[tr]).predict(df[te], X[te])


if __name__ == "__main__":
    df = load("data/train_test.csv")
    daily = daily_market_index(df)
    X = build_features(df, daily)
    clean = clean_mask(df, X)          # used only to report clean-row metrics
    static = X.assign(trend=0.0, quarter_end=0.0)
    variants = {
        "baseline": ("baseline", X),
        "ridge_no_time_features": ("ridge", static),
        "ridge_FINAL": ("ridge", X),
        "lgbm": ("lgbm", X),
        "ridge_lgbm_blend": ("blend", X),
        "ridge_no_market_index": ("ridge", X.assign(market_index=1.0)),
        "ridge_with_quote_signal": ("ridge", X.assign(quote_signal=df.quote_signal)),
    }
    # each fold predicts the 2 months after the training window, like Nov-Dec after Jan-Oct
    folds = [(f"2025-{m:02d}-01", f"2025-{m + 2:02d}-01") for m in range(4, 10)]
    rows = []
    for start, end in folds:
        tr = df.date < start
        te = (df.date >= start) & (df.date < end)
        for name, (kind, feats) in variants.items():
            p = run(df, tr, te, feats, kind)
            rows.append({"model": name, "fold": start[:7], **metrics(df.posted_rate[te], p, clean[te])})
    res = pd.DataFrame(rows)
    res.to_csv("outputs/cv_folds.csv", index=False)
    summary = res.drop(columns="fold").groupby("model", sort=False).mean().round(2)
    summary.to_csv("outputs/cv_summary.csv")
    print(summary.to_string())
    print(res[res.model == "ridge_FINAL"].round(2).to_string(index=False))

    # Unseen cities: hold out 8 cities from training, test on Sep-Oct loads touching them
    rng = np.random.default_rng(42)
    cities = rng.choice(sorted(df.pickup.unique()), 8, replace=False)
    touch = df.pickup.isin(cities) | df.delivery.isin(cities)
    tr = (df.date < "2025-09-01") & ~touch
    te = (df.date >= "2025-09-01") & touch
    unseen = metrics(df.posted_rate[te], run(df, tr, te, X, "ridge"), clean[te])
    pd.DataFrame([unseen]).round(2).to_csv("outputs/cv_unseen_city.csv", index=False)
    print("unseen-city", {k: round(float(v), 2) for k, v in unseen.items()}, int(te.sum()))
    print("outlier share", round(float(1 - clean.mean()), 4))
