"""Rolling-origin backtest: 6 monthly origins, 30-day horizon, every level of the hierarchy."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .hierarchy import build, detect_one_offs
from .models import QUANTILES, GlobalQuantile, empirical_intervals, naive, seasonal_naive
from .reconcile import bottom_up, mint_shrink
from .synth import generate

N_ORIGINS = 6
LEVEL_CODE = {"company": 0, "team": 1, "service": 2}


def pinball(y, qf):
    return float(np.mean([np.mean(np.maximum(q * (y - qf[q]), (q - 1) * (y - qf[q]))) for q in QUANTILES]))


def origins(dates):
    firsts = [i for i, d in enumerate(dates) if d.day == 1 and i + 30 <= len(dates)]
    return [i - 1 for i in firsts[-N_ORIGINS:]]


def run(results: Path, log=print):
    t0 = time.time()
    df = generate()
    flags = detect_one_offs(df)
    truth = df["one_off"].to_numpy()
    det = {"true": int(truth.sum()), "flagged": int(flags.sum()), "hits": int((flags & truth).sum())}
    df["cost_clean"] = df["cost"]
    for _, g in df.groupby(["team", "service"]):
        med = g["cost"].shift(1).rolling(28, min_periods=7).median()
        idx = g.index[flags.loc[g.index].to_numpy()]
        df.loc[idx, "cost_clean"] = med.loc[idx]
    Y, S, names, levels = build(df)
    dates, Yv = Y.index, Y.to_numpy()
    codes = [LEVEL_CODE[l] for l in levels]
    recs, coherence, budget = [], [], None
    for o in origins(dates):
        model = GlobalQuantile().fit(Yv, dates, codes, last_origin=o)
        base = {}
        for s in range(len(names)):
            y, yt = Yv[: o + 1, s], Yv[o + 1: o + 31, s]
            scale = y[-28:].mean()
            fc = {"lightgbm_quantile": model.predict(Yv[:, s], dates, o, codes[s])}
            for kind, fn in (("naive", naive), ("seasonal_naive", seasonal_naive)):
                fc[kind] = empirical_intervals(y, fn(y), kind)
            base[s] = fc
            for m, qf in fc.items():
                recs.append({"origin": str(dates[o].date()), "series": names[s], "level": levels[s], "method": m,
                             "pinball_rel": pinball(yt, qf) / scale, "coverage90": float(np.mean((yt >= qf[0.05]) & (yt <= qf[0.95]))),
                             "width90_rel": float(np.mean(qf[0.95] - qf[0.05]) / scale),
                             "mae_rel": float(np.mean(np.abs(yt - qf[0.5])) / scale),
                             "month_total_in_range": bool(qf[0.05].sum() <= yt.sum() <= qf[0.95].sum())})
        # reconcile the LightGBM medians; MinT residuals = 1-step errors of the base model over the last 56 days
        med = np.vstack([base[s]["lightgbm_quantile"][0.5] for s in range(len(names))])
        res = []
        for oo in range(o - 56, o):
            res.append([Yv[oo + 1, s] - model.predict(Yv[:, s], dates, oo, codes[s])[0.5][0] for s in range(len(names))])
        res = np.array(res)
        bu = bottom_up(med, S)
        mint, lam = mint_shrink(med, S, res)
        actual = Yv[o + 1: o + 31].T
        for tag, fcst in (("base", med), ("bottom_up", bu), ("mint_shrink", mint)):
            for s in range(len(names)):
                scale = Yv[o - 27: o + 1, s].mean()
                recs.append({"origin": str(dates[o].date()), "series": names[s], "level": levels[s], "method": f"recon_{tag}",
                             "mae_rel": float(np.mean(np.abs(actual[s] - fcst[s])) / scale)})
            leaf = fcst[-S.shape[1]:]
            coherence.append({"origin": str(dates[o].date()), "method": tag, "max_abs_gap": float(np.max(np.abs(S @ leaf - fcst)))})
        budget = {"origin": str(dates[o].date()), "month": str((dates[o] + pd.Timedelta(days=1)).strftime("%Y-%m")), "lambda": lam,
                  "rows": [{"series": names[s], "level": levels[s], "median_mint": float(mint[s].sum()),
                            "low": float(base[s]["lightgbm_quantile"][0.05].sum()), "high": float(base[s]["lightgbm_quantile"][0.95].sum()),
                            "actual": float(actual[s].sum())} for s in range(len(names)) if levels[s] != "service"]}
        log(f"origin {dates[o].date()} done ({time.time() - t0:.0f}s)")
    R = pd.DataFrame(recs)
    summ = {}
    for (m, lvl), g in R.groupby(["method", "level"]):
        summ.setdefault(m, {})[lvl] = {k: float(g[k].mean()) for k in ("pinball_rel", "coverage90", "width90_rel", "mae_rel", "month_total_in_range") if k in g and g[k].notna().any()}
    for m, g in R.groupby("method"):
        summ[m]["all"] = {k: float(g[k].mean()) for k in ("pinball_rel", "coverage90", "width90_rel", "mae_rel", "month_total_in_range") if k in g and g[k].notna().any()}
    out = {"data": {"series": len(names), "leaves": int(S.shape[1]), "days": int(len(dates)), "start": str(dates[0].date()),
                    "end": str(dates[-1].date()), "one_off_detection": det},
           "origins": [str(dates[o].date()) for o in origins(dates)], "summary": summ, "coherence": coherence,
           "budget_report": budget, "runtime_sec": round(time.time() - t0, 1)}
    sn, lg = summ["seasonal_naive"]["all"]["pinball_rel"], summ["lightgbm_quantile"]["all"]["pinball_rel"]
    out["pinball_improvement_vs_seasonal_naive_pct"] = 100 * (sn - lg) / sn
    results.mkdir(parents=True, exist_ok=True)
    (results / "results.json").write_text(json.dumps(out, indent=1, default=float))
    R.to_csv(results / "backtest_rows.csv", index=False)
    log(json.dumps({m: summ[m]["all"] for m in summ}, indent=1))
    log(f"pinball improvement vs seasonal naive: {out['pinball_improvement_vs_seasonal_naive_pct']:.1f}%")
    return out, Y
