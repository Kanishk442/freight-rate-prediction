"""Fit on all labelled data and write both prediction files."""
import pandas as pd
from features import load, build_features, daily_market_index
from model import Model

train = load("data/train_test.csv")
val = load("data/validation.csv")
daily = daily_market_index(train, val)     # market_index is an input column, so no label leakage
model = Model("ridge").fit(train, build_features(train, daily))

out = pd.read_csv("data/validation_predictions_template.csv")
pred = pd.Series(model.predict(val, build_features(val, daily)), index=val.load_id)
out["predicted_rate"] = out.load_id.map(pred).round(2)
out.to_csv("validation_predictions.csv", index=False)

# December file has no coordinates or market_index: look them up
dec = pd.read_csv("data/december_chart_inputs.csv")
coords = pd.concat([train, val]).groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
full = dec.assign(date=pd.to_datetime(dec.date))
for side in ("pickup", "delivery"):
    for axis in ("lat", "lon"):
        full[f"{side}_{axis}"] = full[side].map(coords[f"pickup_{axis}"])
dec["predicted_rate"] = model.predict(full, build_features(full, daily)).round(2)
dec.to_csv("data/december_chart_inputs.csv", index=False)
print(out.predicted_rate.describe().round(2))
print(dec[["date", "predicted_rate"]].to_string(index=False))
