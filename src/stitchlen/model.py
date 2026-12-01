"""Train, evaluate and use the stitch-length model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .features import CATEGORICAL, NUMERIC, build_features, main_stitch_length

VALID_RANGE = (15.0, 60.0)     # x10 mm. Outside this range is a typo (0, 1, 82 ...)


def load_xy(df: pd.DataFrame, use_buyer: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    X = build_features(df)
    y = df["St.Len"].map(main_stitch_length)
    ok = y.between(*VALID_RANGE)
    X, y = X[ok], y[ok]
    cats = [c for c in CATEGORICAL if c in X and (use_buyer or c != "buyer")]
    X = X[cats + NUMERIC]
    return X, y, recipe_key(X)


def recipe_key(X: pd.DataFrame) -> pd.Series:
    """What a planner would reuse. Rows with the same recipe must not be in both train and test."""
    return X["fabric_type"] + "|" + X["gsm"].astype(str) + "|" + X["yarn_ne"].round(1).astype(str) + "|" + X["gauge"].astype(str)


def make_pipeline(columns: list[str]) -> Pipeline:
    cats = [c for c in CATEGORICAL if c in columns]
    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), cats)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=600,
        learning_rate=0.06,
        max_leaf_nodes=48,
        min_samples_leaf=20,
        l2_regularization=0.5,
        categorical_features=list(range(len(cats))),
        random_state=0,
    )
    return Pipeline([("pre", pre), ("gbr", model)])


@dataclass
class Scores:
    mae: float
    within_05: float          # share of predictions within ±0.5 (= ±0.05 mm)
    within_10: float

    def row(self) -> str:
        return f"MAE {self.mae:.2f} | ±0.5: {self.within_05:.0%} | ±1.0: {self.within_10:.0%}"


def score(y_true, y_pred) -> Scores:
    err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return Scores(float(err.mean()), float((err <= 0.5).mean()), float((err <= 1.0).mean()))


def _lookup_key(X: pd.DataFrame) -> pd.Series:
    return X["fabric_type"] + "|" + X["yarn_ne"].round(0).astype(str)


def fit_lookup(X_train, y_train) -> dict:
    """What a planner does today: median of past jobs with the same fabric type and yarn count."""
    return {"by_key": y_train.groupby(_lookup_key(X_train)).median(),
            "by_family": y_train.groupby(X_train["fabric_family"]).median(),
            "overall": float(y_train.median())}


def apply_lookup(lookup: dict, X_test) -> np.ndarray:
    pred = _lookup_key(X_test).map(lookup["by_key"])
    pred = pred.fillna(X_test["fabric_family"].map(lookup["by_family"])).fillna(lookup["overall"])
    return pred.to_numpy(dtype=float)


def baseline_predict(X_train, y_train, X_test) -> np.ndarray:
    return apply_lookup(fit_lookup(X_train, y_train), X_test)


def evaluate(df: pd.DataFrame, use_buyer: bool = True, seed: int = 0) -> dict:
    """Two honest tests:
    random   - new orders of recipes we have seen before (everyday case)
    unseen   - recipes the model has never seen (new development / new buyer request)
    """
    X, y, recipe = load_xy(df, use_buyer)
    results = {"rows": len(X)}
    splits = {
        "random": train_test_split(np.arange(len(X)), test_size=0.2, random_state=seed),
        "unseen": next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, recipe)),
    }
    for name, (tr, te) in splits.items():
        pipe = make_pipeline(list(X.columns)).fit(X.iloc[tr], y.iloc[tr])
        results[name] = {
            "model": score(y.iloc[te], pipe.predict(X.iloc[te])),
            "baseline": score(y.iloc[te], baseline_predict(X.iloc[tr], y.iloc[tr], X.iloc[te])),
        }
    return results


def train(df: pd.DataFrame, use_buyer: bool = True) -> Pipeline:
    X, y, _ = load_xy(df, use_buyer)
    return make_pipeline(list(X.columns)).fit(X, y)


def train_bundle(df: pd.DataFrame, use_buyer: bool = True) -> dict:
    """Model plus what it learned from: used by `check` to flag new recipes and out-of-range inputs."""
    X, y, recipe = load_xy(df, use_buyer)
    return {
        "pipe": make_pipeline(list(X.columns)).fit(X, y),
        "lookup": fit_lookup(X, y),
        "recipes": set(recipe),
        "fabric_types": set(X["fabric_type"]),
        "gsm_range": (float(X["gsm"].min()), float(X["gsm"].max())),
        "rows": len(X),
    }


def load_bundle(path: str) -> dict:
    import joblib
    obj = joblib.load(path)
    if isinstance(obj, Pipeline):            # older model files: the pipeline alone
        obj = {"pipe": obj}
    return obj


def predict_one(pipe: Pipeline, **job) -> float:
    """job keys: fabric_type, gsm, mc_dia, yarn_count, composition, buyer (optional)."""
    row = pd.DataFrame([{
        "Fabric Type": job["fabric_type"], "GSM": job["gsm"], "Mc Dia": job["mc_dia"],
        "Yarn Count": job["yarn_count"], "Composition": job.get("composition", ""),
        "Buyer": job.get("buyer", ""), "Color": "", "Yarn Brand": "", "Lot No": "", "St.Len": "",
    }])
    X = build_features(row)
    cols = list(pipe.feature_names_in_)
    for c in cols:
        if c not in X:
            X[c] = ""
    return float(pipe.predict(X[cols])[0])
