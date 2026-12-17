# cloud-cost-forecaster: budget ranges that add up

Forecasts daily cloud spend for every service, team and the company 30 days ahead with 90% intervals
(global LightGBM quantile model, direct multi-horizon), and reconciles the forecasts with MinT so team
budgets sum to the company total exactly. Rolling-origin backtests over 6 months. CPU only, runs in ~2 minutes.

**Data is synthetic** (`src/costcast/synth.py`, seeded): company → 4 teams → 14 services, two years of daily
cost with trend changepoints, weekly and month-end seasonality, migrations and one-off purchases. No public
per-team bill exists; swap in your own export with columns `date, team, service, cost`.

## Results (6 monthly origins, all 19 series, from `reports/REPORT.md`)

| Method | pinball loss (rel.) | 90% coverage | interval width (rel.) |
|---|---|---|---|
| Naive | 0.0385 | 0.840 | 0.608 |
| Seasonal naive | 0.0232 | 0.861 | 0.350 |
| **LightGBM quantile** | **0.0169** | **0.863** | 0.259 |

- Pinball loss 27.1% lower than seasonal naive (target: better, **pass**).
- 90% interval coverage 0.863 (target 0.85–0.95, **pass**), but company- and team-level coverage is lower
  (0.80 and 0.82); see the report.
- MinT-reconciled forecasts add up exactly at every level; median MAE barely moves (0.0653 → 0.0648).
- Honest caveat: synthetic data whose structure the model's features were designed around.

## Install and run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q     # coherence + no-future-data tests
.venv/bin/costcast all            # synthetic bill -> 6-origin backtest -> reconciliation -> report
```

Demo: `cd space && python3 -m http.server` (budget report with ranges; static Hugging Face Space).

