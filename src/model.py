"""Models. Target is log(rate per mile); predictions are converted back to dollars."""
import numpy as np
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer

OUTLIER_LOG_DEV = 0.35
SPLINE = ["log_distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def ridge():
    ct = ColumnTransformer([("spline", SplineTransformer(n_knots=6, degree=3), SPLINE)], remainder=StandardScaler())
    return make_pipeline(ct, Ridge(alpha=1.0))


def gbm(rounds=1500):
    return lgb.LGBMRegressor(objective="huber", alpha=0.05, n_estimators=rounds, learning_rate=0.02,
                             num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1)


def target(df):
    return np.log(df.posted_rate / df.distance)


def clean_mask(df, X):
    """Flag corrupted labels: far from a robust fit on the same training data."""
    y = target(df)
    keep = y.between(0, np.log(5))
    for _ in range(2):
        m = ridge().fit(X[keep], y[keep])
        keep = np.abs(y - m.predict(X)) < OUTLIER_LOG_DEV
    return keep


class Model:
    def __init__(self, kind="ridge"):
        self.kind = kind

    def fit(self, df, X):
        keep = clean_mask(df, X)
        y = target(df)[keep]
        self.parts = {"ridge": [ridge()], "lgbm": [gbm()], "blend": [ridge(), gbm()]}[self.kind]
        for p in self.parts:
            p.fit(X[keep], y)
        return self

    def predict(self, df, X):
        z = np.mean([p.predict(X) for p in self.parts], axis=0)
        return np.exp(z) * df.distance.to_numpy()
