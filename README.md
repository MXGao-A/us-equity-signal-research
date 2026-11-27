<div align="center">

# US Equity Cross-Sectional Signal Research

**A point-in-time research pipeline on CRSP, Compustat and I/B/E/S: 18 pre-specified signals, four size universes, cost-aware portfolio tests**

![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![stack](https://img.shields.io/badge/stack-pandas%20%C2%B7%20NumPy%20%C2%B7%20SciPy-4B8BBE)
![data](https://img.shields.io/badge/data-CRSP%20%C2%B7%20Compustat%20%C2%B7%20I%2FB%2FE%2FS-6f42c1)
![sample](https://img.shields.io/badge/sample-2.5M%20stock--months%20%C2%B7%201985%E2%80%932025-555555)
[![license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hero_dark.png">
  <img src="docs/figures/hero_light.png" alt="Left: out-of-sample composite rank IC rises from 0.028 in large caps to 0.038 in mid caps, 0.067 in small caps and 0.097 in micro caps. Right: growth of one dollar from 1990 to 2025 for the small-cap top-100 portfolio (19.7% a year), the equal-weighted small-cap universe (9.6%) and the cap-weighted large-cap benchmark (11.2%)." width="100%">
</picture>

[中文说明](docs/README.zh-CN.md)

</div>

This project builds a monthly US equity research database with no look-ahead, validates it against published factor returns, and tests whether a fixed set of stock-selection signals predicts returns in large, mid, small and micro caps. Each step asks the same question: does the result survive validation, out-of-sample data and trading costs?

## At a glance

| | Result |
|---|---|
| **Data** | 2.5 million stock-months of US common stocks, 1985–2025, with fundamentals aligned to earnings announcement dates |
| **Validation** | Rebuilt market, size, value and momentum factors correlate **0.98–1.00** with the published Fama-French series |
| **Signal strength** | Composite rank IC of **0.028** in the largest 1,000 stocks (t = 3.5) and **0.067** in ranks 2,001–3,000 (t = 10.7), out-of-sample 2000–2021 |
| **Small-cap portfolio** | 100 stocks, long-only: **+8.2% a year** over its equal-weighted universe after 30–100 bp costs (t = 6.0, information ratio 1.1); four-factor alpha 7.8% (t = 5.8) |
| **Large-cap portfolio** | +2.5% a year over the cap-weighted benchmark (t = 2.2), concentrated in 2000–2010 |
| **Tradability** | Micro caps have the highest IC (0.097) but lose **6.0% a year** against their universe at 300 bp costs |
| **Negative result** | Macro timing: 2 of 77 regime tests and 0 of 119 predictive regressions survive a false-discovery-rate correction |

Every number in this README comes from the logs and tables in [`results/`](results/); the charts are drawn from those tables by [`docs/make_figures.py`](docs/make_figures.py).

## Contents

- [Pipeline](#pipeline)
- [Data and validation](#data-and-validation)
- [Signals](#signals)
- [Results](#results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Reproducing](#reproducing)

## Pipeline

```mermaid
flowchart LR
    A[CRSP<br/>Compustat<br/>I/B/E/S] --> B[Point-in-time<br/>stock-month panel]
    B --> C{Replicate<br/>published factors}
    C -->|corr 0.98–1.00| D[18 signals<br/>5 groups]
    D --> E[Rank IC tests<br/>Newey-West t]
    E --> F[Portfolios<br/>net of costs]
    F --> G[Robustness<br/>size, liquidity, delay]
    D --> H[Macro timing<br/>negative result]
```

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `src/s01_panel.py` | Merge prices, fundamentals and analyst estimates into one stock-month panel |
| 2 | `src/s02_validate.py` | Rebuild the market, size, value and momentum factors and compare with the published series |
| 3 | `src/s03_signals.py` | Compute 18 signals and standardise them within each universe and sector |
| 4 | `src/s04_tests.py` | Rank IC, Newey-West t-statistics, quintile spreads, one-month-lag check |
| 5 | `src/s05_portfolio.py` | Composite score; long-short, top-100 and tilt portfolios with costs |
| 6 | `src/s06_macro.py` | 13 regime definitions, 17 macro predictors, 9 timing rules |
| 7 | `src/s07_robust.py` | Parameter sensitivity, random-portfolio baseline, yearly returns, industry view |
| 8 | `src/s08_extras.py` | Independent recomputation of the portfolio (difference: zero), summary tables |
| 9 | `src/s09_smallcap.py` | The same signals in small caps under progressively stricter filters |

## Data and validation

Every input is aligned to the date it became public:

- **Quarterly fundamentals** are used from the day after the earnings announcement date, with a 91-day fallback.
- **Annual book equity** is used six months after the fiscal year end.
- **Analyst estimates** are taken from the monthly consensus snapshot, using unadjusted values converted to the share basis of the same date.
- **Identifier and sector links** use only the record valid in that month.

Three data errors were found and corrected along the way:

| Issue | Symptom | Fix |
| --- | --- | --- |
| Stock splits | After a 10-for-1 split, per-share earnings appeared to fall by more than 70% while net income doubled | Apply the cumulative adjustment factor; use unadjusted analyst estimates |
| Fiscal-year rollover | Estimate revisions compared forecasts for two different fiscal years | Match forecasts by fiscal period end date |
| Delisting returns | Returns omitted the post-delisting loss in about 17% of performance delistings | Compound the delisting return when the last record does not include it |

The panel is then validated against an external benchmark. Factors rebuilt from it match the published Fama-French series, 1990–2025:

| Factor | Correlation with published series |
| --- | --- |
| Market | 1.0000 |
| Momentum (UMD) | 0.9991 |
| Size (SMB) | 0.9946 |
| Value (HML) | 0.9792 |

## Signals

All 18 signals, their directions and the combination rule were fixed before looking at results. Signals are rank-transformed and sector-demeaned; each group is an equal-weighted average, and the composite is an equal-weighted average of the five groups.

| Group | Signals |
| --- | --- |
| Value | Book-to-market, earnings yield, sales yield, forward earnings yield |
| Momentum | 12-month and 6-month return, skipping the latest month |
| Quality | Gross profitability, return on assets, low asset growth, margin improvement, low net issuance |
| Earnings | Standardised earnings surprise, revision breadth, estimate revision, sales acceleration |
| Low risk | Low beta, low volatility, low idiosyncratic volatility |

## Results

The sample is split into a design period (1990–1999), an out-of-sample period (2000–2021) and a holdout (2022–2025) that was opened only after all rules were fixed.

**Composite rank IC by universe** (Newey-West t-statistic in brackets)

| Universe | Design 1990–99 | Out-of-sample 2000–21 | Holdout 2022–25 |
| --- | --- | --- | --- |
| Large, top 1,000 | 0.033 (4.2) | 0.028 (3.5) | 0.040 (2.4) |
| Mid, 1,001–2,000 | 0.061 (7.3) | 0.038 (5.0) | 0.049 (2.9) |
| Small, 2,001–3,000 | 0.076 (9.8) | 0.067 (10.7) | 0.061 (4.2) |
| Micro, 3,001–4,000 | 0.086 (13.4) | 0.097 (18.7) | 0.147 (7.8) |

**Top-100 long-only portfolio, annualised net excess return** (t-statistic in brackets)

| Period | Large caps vs cap-weighted benchmark, 10 bp | Small caps (V2) vs equal-weighted universe, 30–100 bp |
| --- | --- | --- |
| Design 1990–99 | +1.0% (0.7) | +7.2% (3.3) |
| Out-of-sample 2000–21 | +3.4% (2.2) | +9.2% (5.2) |
| Holdout 2022–25 | +0.9% (0.3) | +5.6% (1.4) |
| 2011–2025 | +0.2% (0.1) | +6.3% (3.6) |
| Full sample | +2.5% (2.2) | +8.2% (6.0) |

Portfolio rules: 100 stocks, equal-weighted, monthly rebalancing; a holding is kept while it ranks in the top 200; at most 25 stocks per sector; price at least $5. Small-cap costs are 100 bp before 2001, 50 bp in 2001–2010 and 30 bp afterwards.

**Small-cap robustness, full sample**

| Version | Filter | Net excess, 30–100 bp | Net excess, 100 bp flat |
| --- | --- | --- | --- |
| V0 | Rank 2,001–3,000, price ≥ $5 | +9.0% (6.6) | +6.9% (5.1) |
| V1 | V0 + at least two years in Compustat | +9.7% (8.1) | +7.6% (6.4) |
| V2 | V1 + drop the least liquid 20% | +8.2% (6.0) | +6.1% (4.5) |
| V3 | V1 + keep the most liquid half only | +5.5% (3.6) | +3.3% (2.1) |
| V4 | V2 + signal used one month late | +6.0% (4.8) | +4.0% (3.2) |

The excess shrinks as liquidity rises, which is what a cost-of-trading explanation predicts. The headline results use V2.

**Statistical alpha versus tradable alpha.** The IC keeps rising as stocks get smaller, but the money does not. At the cost levels that apply to each universe, small caps keep most of their excess and micro caps lose all of it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/net_excess_by_cost_dark.png">
  <img src="docs/figures/net_excess_by_cost_light.png" alt="Annualised net excess return of the top-100 portfolio over its equal-weighted universe: large caps at 10 bp +2.5%, small caps at 30–100 bp +8.2%, small caps at 100 bp +6.1%, micro caps at 30–100 bp +6.6%, micro caps at 300 bp −6.0%" width="780">
</picture>

**Macro timing does not work.** Step 6 tests whether macro regimes (inflation, credit spreads, the yield curve, financial conditions and others) can tell when each signal group will pay. Of 77 regime comparisons, 7 look significant before correction and 2 survive a 10% false-discovery-rate correction. Of 119 predictive regressions, none survive. None of the nine timing rules improves the Sharpe ratio reliably.

## Limitations

- **No separate holdout for the small-cap test.** It was added after the large-cap results were known.
- **The latest four years are statistically weak.** The 2022–2025 small-cap excess is +5.6% with t = 1.4, and the four-factor alpha in that period is 1.1% (t = 0.3).
- **Costs are flat rates by period**, not stock-level bid-ask spreads. This is the least reliable input.
- **Fundamentals are restated values**, not the figures as first reported.
- **Capacity is small.** The median holding trades about $2 million a day; the portfolio has a maximum drawdown of 45% and annual turnover of about 260%.
- **Large-cap excess is concentrated in 2000–2010** (+6.9% a year) and is close to zero afterwards.

## Repository layout

```
notebooks/   The full pipeline as one notebook, with and without outputs
src/         One script per step, plus the backtest engine (lib.py)
src/experiments/   Mid-, small- and micro-cap extensions
results/     Logs, result tables and the original diagnostic charts
docs/        README charts and the script that draws them
data/        Where the input files go (not included, see data/README.md)
```

## Reproducing

The raw data is licensed through WRDS and cannot be redistributed. With your own access, export the tables listed in [`data/README.md`](data/README.md) into `data/`, then:

```bash
pip install -r requirements.txt
mkdir -p out
python src/s01_panel.py
python src/s02_validate.py
python src/s03_signals.py
HOLDOUT=1 python src/s04_tests.py
HOLDOUT=1 python src/s05_portfolio.py
HOLDOUT=1 python src/s06_macro.py
HOLDOUT=1 python src/s07_robust.py
python src/s08_extras.py
python src/s09_smallcap.py
```

The whole pipeline runs in about five minutes on a laptop. To read the results without running anything, open [`notebooks/equity_signal_pipeline_executed.ipynb`](notebooks/equity_signal_pipeline_executed.ipynb). Notebook text and code comments are in Chinese.

## Disclaimer

This is a research project on historical data. Nothing here is investment advice.

---

Mingxian Gao · [personal site](https://mxgao-a.github.io/personal-website/) · more projects: [SPX volatility surface](https://github.com/MXGao-A/spx-vol-surface), [LLM research agent for alpha factors](https://github.com/MXGao-A/FAgent)
