"""LightGBM's ``subsample`` must take effect when set, without changing the
default model the ML ranker (pre-registered) uses."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
lgb = pytest.importorskip("lightgbm")

from models.ml_models import LightGBMModel  # noqa: E402


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    return X, X[:, 0] + rng.normal(size=300)


def test_explicit_subsample_turns_bagging_on():
    assert LightGBMModel(subsample=0.8).params["subsample_freq"] == 1
    assert LightGBMModel().params["subsample_freq"] == 0
    assert LightGBMModel(subsample=0.8, subsample_freq=0).params["subsample_freq"] == 0


def test_default_model_matches_the_old_effective_model():
    """The old default (subsample 0.8 with bagging off) is the model ml_ranker ran."""
    X, y = _data()
    kw = dict(n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=4, random_state=42)
    old = lgb.LGBMRegressor(subsample=0.8, verbose=-1, **kw).fit(X, y).predict(X).astype(np.float32)
    m = LightGBMModel(**kw)
    m.fit(X, y)
    assert np.array_equal(m.predict(X).astype(np.float32), old)
