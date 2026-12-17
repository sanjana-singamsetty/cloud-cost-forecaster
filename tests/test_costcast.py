import numpy as np
import pandas as pd

from costcast.hierarchy import build
from costcast.models import make_rows
from costcast.reconcile import bottom_up, mint_shrink
from costcast.synth import generate


def test_reconciled_forecasts_are_coherent():
    df = generate()
    df["cost_clean"] = df["cost"]
    Y, S, names, levels = build(df)
    rnd = np.random.default_rng(0)
    yhat = Y.to_numpy()[-30:].T * rnd.uniform(0.9, 1.1, (len(names), 30))  # incoherent noisy forecasts
    resid = rnd.normal(size=(60, len(names)))
    for f in (bottom_up(yhat, S), mint_shrink(yhat, S, resid)[0]):
        leaf = f[-S.shape[1]:]
        np.testing.assert_allclose(S @ leaf, f, rtol=1e-9, atol=1e-6)


def test_features_ignore_the_future():
    y = np.arange(100, dtype=float) + 50
    dates = pd.date_range("2025-01-01", periods=100)
    a, _ = make_rows(y, dates, 60, 2)
    y2 = y.copy()
    y2[61:] = 1e9
    b, _ = make_rows(y2, dates, 60, 2)
    np.testing.assert_array_equal(a, b)
