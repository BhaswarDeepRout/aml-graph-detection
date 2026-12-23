"""Load the stored features, cut out folds, and train the two learned baselines."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import ROOT
from src.features.build import CATEGORICAL


def load_features(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features and, separately, the labels and facts used only for scoring."""
    return pd.read_parquet(ROOT / cfg["features"]), pd.read_parquet(ROOT / cfg["rows"])


def between(rows: pd.DataFrame, days: list) -> np.ndarray:
    day = rows["timestamp"].dt.normalize()
    return day.between(pd.Timestamp(days[0]), pd.Timestamp(days[1])).to_numpy()


def train_lightgbm(X, y, params: dict, trees: int, cfg: dict, seed: int = 0):
    settings = cfg["lightgbm"]["fixed"] | params | {"seed": seed}
    return lgb.train(settings, lgb.Dataset(X, y), num_boost_round=trees)


def train_logistic(X: pd.DataFrame, y, alpha: float, cfg: dict):
    """Counts and amounts are very skewed, so they are logged before scaling."""
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    prepare = make_column_transformer(
        (make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), numeric),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    )
    model = LogisticRegression(alpha=alpha, max_iter=cfg["logistic"]["max_iter"])
    return make_pipeline(prepare, model).fit(X, y)
