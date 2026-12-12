"""Data-quality checks quoted in the report."""
import numpy as np
from features import load, build_features, daily_market_index
from model import clean_mask

train, val = load("data/train_test.csv"), load("data/validation.csv")
for name, d in (("train", train), ("validation", val)):
    print(name, len(d), "negative weight:", int((d.weight < 0).sum()), "missing weight:", int(d.weight.isna().sum()),
          "missing market_index:", int(d.market_index.isna().sum()))
X = build_features(train, daily_market_index(train))
print("corrupted labels:", int((~clean_mask(train, X)).sum()))
print("unseen cities:", sorted((set(val.pickup) | set(val.delivery)) - (set(train.pickup) | set(train.delivery))))

rpm = train.posted_rate / train.distance
print("quote_signal vs rate/mile, Spearman by month (train):")
print(train.groupby(train.date.dt.month).apply(lambda g: g.quote_signal.corr(rpm[g.index], method="spearman")).round(2).to_string())
# Validation has no labels: compare with a distance-only proxy for rate/mile instead
for name, d in (("train", train), ("validation", val)):
    proxy = -np.log(d.distance)
    print(name, "quote_signal vs short-haul proxy by month:",
          d.groupby(d.date.dt.month).apply(lambda g: g.quote_signal.corr(proxy[g.index], method="spearman")).round(2).to_dict())
