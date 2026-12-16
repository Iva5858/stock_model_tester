"""MarkovSwitching reads its fitted parameters by name and forecasts the
mean-deviation AR model correctly (regression test for the positional bug,
where sigma2 was read as regime 0's AR coefficient)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

pytest.importorskip("statsmodels")

from models.regime_models import MarkovSwitchingModel, regime_coefficients  # noqa: E402

NAMES = ["p[0->0]", "p[1->0]", "const[0]", "const[1]", "sigma2", "ar.L1[0]", "ar.L1[1]"]


def _fake_result(params, names=NAMES, filtered=((0.2, 0.8),)):
    p00, p10 = params[0], params[1]
    P = np.array([[p00, p10], [1 - p00, 1 - p10]])[..., None]   # P[i, j] = Pr(i | j)
    model = SimpleNamespace(param_names=names, regime_transition_matrix=lambda _: P)
    return SimpleNamespace(model=model, params=np.asarray(params, float),
                           filtered_marginal_probabilities=np.asarray(filtered, float))


def test_coefficients_are_read_by_name_not_position():
    res = _fake_result([0.9, 0.2, 0.01, -0.02, 99.0, 0.5, -0.3])
    mu, ar = regime_coefficients(res, 2, 1)
    assert mu.tolist() == [0.01, -0.02]
    assert ar[:, 0].tolist() == [0.5, -0.3]          # never sigma2 (99)


def test_shared_ar_terms():
    names = ["p[0->0]", "p[1->0]", "const[0]", "const[1]", "sigma2", "ar.L1", "ar.L2"]
    res = _fake_result([0.9, 0.2, 0.01, -0.02, 99.0, 0.4, 0.1], names=names)
    _, ar = regime_coefficients(res, 2, 2)
    assert ar.tolist() == [[0.4, 0.1], [0.4, 0.1]]


def test_one_step_forecast_matches_hand_calculation():
    params = [0.9, 0.2, 0.01, -0.02, 99.0, 0.5, -0.3]
    m = MarkovSwitchingModel()
    m._result = _fake_result(params)
    m._y_train = np.array([0.0, 0.03])
    pred = m.predict(np.zeros((1, 1)))[0]
    p_prev = np.array([0.2, 0.8])
    A = np.array([[0.9, 0.1], [0.2, 0.8]])                      # rows: from regime
    p_now = p_prev @ A
    mu, phi = np.array([0.01, -0.02]), np.array([0.5, -0.3])
    dev = 0.03 - p_prev @ mu
    assert pred == pytest.approx(p_now @ (mu + phi * dev), rel=1e-5)
