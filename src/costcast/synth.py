"""Synthetic daily cloud bill (no public per-team billing data exists): company -> 4 teams -> 14 services.

Each service has a level, a growth trend with one or two changepoints, weekly seasonality (dev/test
spend drops at weekends, batch jobs spike on given weekdays), a month-end bump, multiplicative noise,
an occasional permanent level shift (migration), and one-off purchases (reserved-instance or support
prepayments) that are flagged in `one_off`. Seeded, so every number in the report is reproducible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HIERARCHY = {
    "platform": ["compute", "kubernetes", "networking", "observability"],
    "data": ["warehouse", "storage", "etl-batch", "streaming"],
    "ml": ["gpu-training", "inference", "feature-store"],
    "web": ["cdn", "app-servers", "databases"],
}
START, DAYS = "2024-07-01", 730


def generate(seed: int = 7) -> pd.DataFrame:
    rnd = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=DAYS, freq="D")
    t = np.arange(DAYS)
    dow = dates.dayofweek.to_numpy()
    rows = []
    for team, services in HIERARCHY.items():
        for svc in services:
            level = rnd.uniform(200, 3000)
            g1, g2 = rnd.uniform(-0.0003, 0.0015), rnd.uniform(-0.0005, 0.002)
            cp = rnd.integers(200, 600)
            trend = np.where(t < cp, g1 * t, g1 * cp + g2 * (t - cp))
            weekend = rnd.uniform(0.0, 0.35) if svc not in ("cdn", "inference", "databases") else rnd.uniform(0, 0.05)
            weekly = np.where(dow >= 5, -weekend, 0.0)
            if "batch" in svc or svc == "gpu-training":
                weekly = weekly + np.where(dow == rnd.integers(0, 5), rnd.uniform(0.2, 0.6), 0.0)
            month_end = np.where(dates.is_month_end, rnd.uniform(0, 0.15), 0.0)
            shift = np.zeros(DAYS)
            if rnd.random() < 0.4:
                s = rnd.integers(150, DAYS - 60)
                shift[s:] = rnd.uniform(-0.3, 0.4)
            noise = rnd.normal(0, rnd.uniform(0.03, 0.10), DAYS)
            cost = level * np.exp(trend + weekly + month_end + shift + noise)
            one_off = np.zeros(DAYS)
            for _ in range(rnd.integers(0, 3)):
                d = rnd.integers(30, DAYS)
                one_off[d] = level * rnd.uniform(8, 30)
            for i in range(DAYS):
                rows.append((dates[i], team, svc, float(cost[i] + one_off[i]), bool(one_off[i] > 0)))
    return pd.DataFrame(rows, columns=["date", "team", "service", "cost", "one_off"])
