"""Bottom-up and MinT (shrinkage) reconciliation of point forecasts. Both return coherent forecasts:
every parent equals the sum of its children exactly (up to float rounding)."""
from __future__ import annotations

import numpy as np


def bottom_up(yhat: np.ndarray, S: np.ndarray) -> np.ndarray:
    n_leaf = S.shape[1]
    return S @ yhat[-n_leaf:]


def mint_shrink(yhat: np.ndarray, S: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """MinT with a shrinkage estimate of the base-forecast error covariance (Wickramasuriya et al. 2019).
    resid: (T, n_series) in-sample one-step errors of the base forecasts."""
    W = np.cov(resid, rowvar=False)
    d = np.diag(np.diag(W))
    # shrink toward the diagonal: lambda from Schafer-Strimmer on correlations
    sd = np.sqrt(np.diag(W))
    R = W / np.outer(sd, sd)
    n = resid.shape[0]
    z = (resid - resid.mean(0)) / sd
    var_r = np.zeros_like(R)
    for i in range(R.shape[0]):
        for j in range(R.shape[0]):
            w = z[:, i] * z[:, j]
            var_r[i, j] = n / (n - 1) ** 3 * ((w - w.mean()) ** 2).sum()
    off = ~np.eye(R.shape[0], dtype=bool)
    lam = float(np.clip(var_r[off].sum() / (R[off] ** 2).sum(), 0, 1))
    Ws = lam * d + (1 - lam) * W
    Wi = np.linalg.pinv(Ws)
    G = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
    return S @ (G @ yhat), lam
