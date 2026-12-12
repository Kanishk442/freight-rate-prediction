"""Data loading, cleaning and feature engineering."""
import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def build_features(df, daily_index):
    """daily_index: Series date -> median market_index (inputs only, no labels)."""
    X = pd.DataFrame(index=df.index)
    weight = df.weight.abs()                       # negative weights are sign errors
    X["weight_missing"] = weight.isna().astype(int)
    X["weight"] = weight.fillna(31400)
    X["log_distance"] = np.log(df.distance)
    X["inv_distance"] = 100 / df.distance
    for e in EQUIPMENT:
        X[f"eq_{e}"] = (df.equipment == e).astype(int)
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[c] = df[c]                               # coordinates generalise to unseen cities
    X["circuity"] = df.distance / haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    X["market_index"] = df.date.map(daily_index)   # daily median removes row noise, fills gaps
    X["trend"] = (df.date - pd.Timestamp("2025-01-01")).dt.days / 365
    days_left = (df.date + pd.offsets.QuarterEnd(0) - df.date).dt.days
    X["quarter_end"] = np.clip(1 - days_left / 30, 0, None)   # rates ramp up in the last 30 days of a quarter
    return X


def daily_market_index(*frames):
    return pd.concat([f[["date", "market_index"]] for f in frames]).groupby("date").market_index.median()
