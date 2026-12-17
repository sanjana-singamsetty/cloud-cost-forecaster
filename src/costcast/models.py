"""Baselines and a global LightGBM quantile model (direct multi-horizon) for daily cost."""
from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = (0.05, 0.5, 0.95)
H = 30


def naive(y: np.ndarray, h: int = H):
    return np.full(h, y[-1])


def seasonal_naive(y: np.ndarray, h: int = H):
    return np.array([y[-7 + (i % 7)] for i in range(h)])


def empirical_intervals(y: np.ndarray, point: np.ndarray, kind: str, window: int = 120):
    """Quantiles of past h-step errors of the same baseline (log ratio), applied to the point forecast."""
    n = len(y)
    errs = {h: [] for h in range(len(point))}
    for o in range(max(14, n - window), n - 1):
        f = (naive if kind == "naive" else seasonal_naive)(y[:o], len(point))
        for h in range(len(point)):
            if o + h < n:
                errs[h].append(np.log(max(y[o + h], 1e-6) / max(f[h], 1e-6)))
    out = {q: np.empty(len(point)) for q in QUANTILES}
    for h in range(len(point)):
        e = np.array(errs[h] or errs[0] or [0.0])
        for q in QUANTILES:
            out[q][h] = point[h] * np.exp(np.quantile(e, q)) if q != 0.5 else point[h]
    return out


FEATURES = ["h", "dow_target", "dom_target", "is_month_end_target", "last", "mean7", "mean28", "same_dow_last_week",
            "slope28", "std28_rel", "series_level", "log_mean28"]


def make_rows(y: np.ndarray, dates: pd.DatetimeIndex, origin: int, level_code: int, h_max: int = H):
    """Features known at the origin (index of the last observed day), one row per horizon."""
    hist = y[: origin + 1]
    last, m7, m28 = hist[-1], hist[-7:].mean(), hist[-28:].mean()
    slope = np.polyfit(np.arange(28), np.log(np.maximum(hist[-28:], 1e-6)), 1)[0]
    std = np.std(np.log(np.maximum(hist[-28:], 1e-6)))
    rows = []
    for h in range(1, h_max + 1):
        d = dates[origin] + pd.Timedelta(days=h)
        rows.append([h, d.dayofweek, d.day, float(d.is_month_end), last / m28, m7 / m28, 1.0,
                     hist[-7 + ((h - 1) % 7)] / m28, slope, std, level_code, np.log(m28)])
    return np.array(rows, dtype=np.float32), m28


class GlobalQuantile:
    """One LightGBM per quantile over all series and many past origins; target = y / mean28 at origin."""

    def __init__(self, n_estimators=300):
        self.n = n_estimators

    def fit(self, Y: np.ndarray, dates, levels_code, last_origin: int, step: int = 3):
        from lightgbm import LGBMRegressor

        X, T = [], []
        for s in range(Y.shape[1]):
            for o in range(60, last_origin - H + 1, step):
                xr, scale = make_rows(Y[:, s], dates, o, levels_code[s])
                X.append(xr)
                T.append(Y[o + 1: o + 1 + H, s] / scale)
        X, T = np.vstack(X), np.concatenate(T)
        self.models = {q: LGBMRegressor(objective="quantile", alpha=q, n_estimators=self.n, learning_rate=0.05,
                                        num_leaves=15, min_child_samples=50, random_state=0, verbose=-1).fit(X, T)
                       for q in QUANTILES}
        return self

    def predict(self, y, dates, origin, level_code):
        xr, scale = make_rows(y, dates, origin, level_code)
        out = {q: m.predict(xr) * scale for q, m in self.models.items()}
        lo, md, hi = out[0.05], out[0.5], out[0.95]
        md = np.clip(md, lo, hi)  # no quantile crossing
        return {0.05: np.minimum(lo, md), 0.5: md, 0.95: np.maximum(hi, md)}
