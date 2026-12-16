"""
Regime-switching models. Fit on y_train (return series) to detect latent market
regimes (bull / bear / sideways). Predict by propagating regime probabilities
forward using the learned transition matrix.
"""
from __future__ import annotations

import numpy as np

from .base_model import BaseModel, register


@register("HMM")
class HMMModel(BaseModel):
    """
    Gaussian Hidden Markov Model (hmmlearn).
    Identifies n_components latent regimes and predicts the expected return
    per step by weighting each regime's mean by the transition probability.
    """

    name = "HMM"

    def __init__(self, n_components: int = 3, covariance_type: str = "full",
                 n_iter: int = 100, random_state: int = 42, **kwargs):
        self.n_components = int(n_components)
        self.covariance_type = covariance_type
        self.n_iter = int(n_iter)
        self.random_state = int(random_state)
        self._model = None
        self._last_state = 0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            raise ImportError("pip install hmmlearn")
        obs = y_train.reshape(-1, 1)
        self._model = GaussianHMM(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        self._model.fit(obs)
        _, state_seq = self._model.decode(obs, algorithm="viterbi")
        self._last_state = int(state_seq[-1])

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        n = len(X_test)
        preds = np.empty(n, dtype=np.float32)
        A = self._model.transmat_       # (n_components, n_components)
        means = self._model.means_      # (n_components, 1)
        state = self._last_state
        for i in range(n):
            next_probs = A[state]
            preds[i] = float(np.dot(next_probs, means[:, 0]))
            state = int(np.argmax(A[state]))
        return preds

    def get_params(self) -> dict:
        return dict(n_components=self.n_components, covariance_type=self.covariance_type)


def regime_coefficients(res, k: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-regime means (k,) and AR coefficients (k, order) of a fitted
    statsmodels MarkovAutoregression, looked up by parameter name. Names are
    ``const[i]`` and ``ar.L{j}[i]`` (switching) or ``ar.L{j}`` (shared); the
    positional layout differs by version and option, so never index by position."""
    names = list(res.model.param_names)
    params = np.asarray(res.params, dtype=float)
    get = lambda name: params[names.index(name)]  # noqa: E731
    intercepts = np.array([get(f"const[{i}]") if f"const[{i}]" in names else get("const") for i in range(k)])
    ar = np.zeros((k, order))
    for j in range(1, order + 1):
        for i in range(k):
            name = f"ar.L{j}[{i}]" if f"ar.L{j}[{i}]" in names else f"ar.L{j}"
            ar[i, j - 1] = get(name)
    return intercepts, ar


@register("MarkovSwitching")
class MarkovSwitchingModel(BaseModel):
    """
    Hamilton's Markov-Switching Autoregression (statsmodels).
    Fits k_regimes AR(order) processes with regime-specific parameters.
    Out-of-sample prediction propagates the last filtered regime probabilities
    with the estimated transition matrix and weights each regime's AR forecast.
    """

    name = "MarkovSwitching"

    def __init__(self, k_regimes: int = 2, order: int = 1,
                 switching_ar: bool = True, **kwargs):
        self.k_regimes = int(k_regimes)
        self.order = int(order)
        self.switching_ar = bool(switching_ar)
        self._result = None
        self._y_train: np.ndarray = np.array([])

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        try:
            from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
        except ImportError:
            raise ImportError("pip install statsmodels")
        model = MarkovAutoregression(
            y_train,
            k_regimes=self.k_regimes,
            order=self.order,
            switching_ar=self.switching_ar,
        )
        self._result = model.fit(disp=False)
        self._y_train = y_train

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Multi-step forecast of the mean-deviation model
        y_t = mu[S_t] + sum_j ar_j[S_t] * (y_{t-j} - mu[S_{t-j}]) + e_t,
        with regime probabilities propagated by the estimated transition
        matrix from the last filtered probabilities, and each lagged regime
        mean replaced by its expectation under that lag's probabilities."""
        n = len(X_test)
        res = self._result
        k, order = self.k_regimes, self.order
        mu, ar = regime_coefficients(res, k, order)
        # statsmodels: P[i, j] = Pr(S_t = i | S_{t-1} = j); rows of A sum to 1
        P = np.asarray(res.model.regime_transition_matrix(res.params), dtype=float)[..., -1]
        A = P.T
        fmp = np.asarray(res.filtered_marginal_probabilities, dtype=float)   # (nobs, k)
        probs = fmp[-1]
        # lag j = 1..order: observed y and the expected regime mean at that time
        ys = [float(v) for v in self._y_train[-order:]][::-1]
        mus = [float(fmp[-j] @ mu) for j in range(1, order + 1)]

        preds = np.empty(n, dtype=np.float32)
        for t in range(n):
            probs = probs @ A
            dev = np.asarray(ys) - np.asarray(mus)                   # (order,)
            preds[t] = float(probs @ (mu + ar @ dev))
            ys = [float(preds[t])] + ys[:-1]
            mus = [float(probs @ mu)] + mus[:-1]
        return preds

    def get_params(self) -> dict:
        return dict(k_regimes=self.k_regimes, order=self.order)
