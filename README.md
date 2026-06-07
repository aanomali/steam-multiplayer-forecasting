<div align="center">

# Steam Multiplayer Player-Count Forecasting

**Multi-model time-series forecasting pipeline for 362 popular multiplayer Steam games.**
Naive, classical (SARIMA, ETS), pooled ML (Ridge, RF, XGBoost), and deep (LSTM) models compared under a strict temporal evaluation protocol with rolling-origin cross-validation.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Models](https://img.shields.io/badge/models-9_families%20·%2023_variants-orange)](reports/model_comparison.csv)
[![Games](https://img.shields.io/badge/games-362_multiplayer-blue)](data/processed/game_metadata.csv)
[![Observations](https://img.shields.io/badge/observations-38%2C821-blue)](data/processed/multiplayer_history.csv)
[![MASE](https://img.shields.io/badge/MASE-0.95_±_0.08-success)](reports/cv_summary.csv)

</div>

> **Headline result.** Across 4-fold rolling-origin cross-validation, XGBoost V3 achieves **MASE = 0.95 ± 0.08**, genuinely beating the naive baseline (MASE = 1.10) on monthly player counts — a problem where naive is notoriously hard to beat because of strong AR(1) autocorrelation.

<p align="center">
  <img src="reports/cv_plot.png" alt="Rolling-origin CV results" width="850"/>
</p>

---

## Why this project

Forecasting how many people will play a game next month is genuinely useful (capacity planning, marketing, analyst coverage) but methodologically tricky:

- The autoregressive signal is huge — predicting "next month = this month" already explains ~96% of the log-variance, so any model has to add real value beyond that.
- Games range from ~100 to ~1,000,000 concurrent players. A metric like MAE alone is misleading; scale-aware metrics like MAPE and MASE are essential.
- Most published Steam-forecasting papers report a single high R² without a naive baseline. This project shows what an honest, MASE-anchored, cross-validated comparison looks like.

## TL;DR — Method

Three feature-engineering rounds, each isolating the contribution of one design choice:

| Version | Adds | Best model | Best MASE |
|---|---|---|---:|
| **V1** | Lag + rolling + calendar + metadata + genre one-hot | XGBoost | 1.164 |
| **V2** | + Sale / COVID flags · **diff target** · Huber loss | XGBoost V2 | 1.060 |
| **V3** | + Steam News API monthly activity features | Ensemble V3 | **1.049** |

The single biggest improvement came from reformulating the prediction target as the *difference over naive* — letting the model focus on the residual instead of relearning the AR(1) signal.

Four-fold rolling-origin CV then confirms the gain isn't a property of one lucky split:

| Model | MAE | MAPE | **MASE** | DirAcc |
|---|---:|---:|---:|---:|
| Naive | 1,234 ± 136 | 16.8% ± 0.2 | 1.10 ± 0.10 | 0.0% |
| LSTM V3 | 1,163 ± 114 | 15.0% ± 0.6 | 1.01 ± 0.08 | 62.1% ± 1.5 |
| Ensemble V3 | 1,106 ± 114 | 14.0% ± 0.3 | 0.96 ± 0.08 | 65.2% ± 1.0 |
| **XGBoost V3** | **1,102 ± 116** | **13.7% ± 0.2** | **0.95 ± 0.08** | **65.6% ± 0.9** |

---

## Quick Start

```bash
# 1. clone and install
git clone https://github.com/aanomali/steam-multiplayer-forecasting.git
cd steam-multiplayer-forecasting
pip install -r requirements.txt

# 2. build the feature matrix (V2 features, written to data/processed/features.csv)
python scripts/build_features.py

# 3. add Steam-News features (V3)
python scripts/fetch_steam_news.py           # ~25 min, hits Steam Web API
python scripts/build_features_v3.py

# 4. train and evaluate every model
python scripts/models/baseline.py            # naive / seasonal_naive / drift
python scripts/models/classical.py           # SARIMA + ETS
python scripts/models/ml.py                  # Ridge / RF / XGBoost  (V1)
python scripts/models/ml_v2.py               # diff target + Huber   (V2)
python scripts/models/ml_v3.py               # + Steam News          (V3)
python scripts/models/deep.py                # LSTM (V1)
python scripts/models/deep_v2.py             # LSTM (V2)
python scripts/models/deep_v3.py             # LSTM (V3)
python scripts/models/ensemble.py            # V2 ensembles
python scripts/models/ensemble_v3.py         # V3 ensembles

# 5. compare every model
python scripts/compare_models.py             # writes reports/model_comparison.{csv,png}

# 6. rolling-origin CV to verify robustness
python scripts/cv_evaluation.py              # ~3 min on CPU, writes reports/cv_summary.csv
```

Want only the headline number? After step 1:

```bash
python scripts/build_features.py
python scripts/build_features_v3.py     # (after running fetch_steam_news.py)
python scripts/cv_evaluation.py
```

---

## Pipeline

```
SteamCharts (raw histories)        Steam Store API           Steam Web API
       │  619 games                  │  metadata               │  ISteamNews
       ▼                             ▼                         ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │  build_multiplayer_dataset.py     filters to Multi-player + ≥36 mo  │
 │      → 362 games × 38,821 monthly rows                              │
 └─────────────────────────────────────────────────────────────────────┘
       │
       ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │  eda.py    distributions, ADF/KPSS, ACF/PACF, STL, age effect       │
 │      → reports/eda/  (9 diagnostic figures)                         │
 └─────────────────────────────────────────────────────────────────────┘
       │
       ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │  build_features.py  →  features.csv     (V2: 54 features)           │
 │  fetch_steam_news.py + build_features_v3.py  →  features_v3.csv     │
 │                                          (V3: 64 features)          │
 └─────────────────────────────────────────────────────────────────────┘
       │
       ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │  scripts/models/   uniform prediction frame per model:              │
 │      appid, game_name, date, model,                                 │
 │      log_avg_t, y_true_log, y_pred_log, y_true, y_pred              │
 │   →  reports/predictions/<model>.csv                                │
 └─────────────────────────────────────────────────────────────────────┘
       │
       ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │  compare_models.py     MAE · RMSE · MAPE · sMAPE · R² ·             │
 │  cv_evaluation.py      DirAcc · MASE   (4-fold rolling-origin CV)   │
 │   →  reports/model_comparison.{csv,png}, reports/cv_{summary,plot}  │
 └─────────────────────────────────────────────────────────────────────┘
```

---

## Project structure

```
steam-multiplayer-forecasting/
├── data/
│   ├── raw/
│   │   ├── appids.csv                  # 619 candidate Steam appids
│   │   └── histories/                  # 619 per-game SteamCharts CSVs
│   └── processed/
│       ├── game_metadata.csv           # 362 multiplayer games + categories
│       ├── multiplayer_history.csv     # cleaned monthly history
│       ├── steam_news_monthly.csv      # monthly Steam-news counts
│       └── metadata_cache.csv          # Steam Store API cache
├── scripts/
│   ├── build_multiplayer_dataset.py    # filter to multiplayer + ≥36 mo
│   ├── collect_appids.py               # scrape SteamCharts top-list
│   ├── eda.py                          # 9 EDA figures + console report
│   ├── build_features.py               # V2 feature matrix
│   ├── build_features_v3.py            # adds Steam News features (V3)
│   ├── fetch_steam_news.py             # ISteamNews/GetNewsForApp
│   ├── compare_models.py               # aggregate all predictions
│   ├── cv_evaluation.py                # 4-fold rolling-origin CV
│   ├── generate_report.py              # build Project_Report.docx
│   └── models/
│       ├── common.py                   # metrics, IO, prediction frame
│       ├── baseline.py                 # naive · seasonal_naive · drift
│       ├── classical.py                # SARIMA · ETS (per-game)
│       ├── ml.py / ml_v2.py / ml_v3.py # Ridge · RF · XGBoost
│       ├── deep.py / deep_v2.py / deep_v3.py     # LSTM
│       └── ensemble.py / ensemble_v3.py
├── reports/
│   ├── model_comparison.{csv,png}      # all 23 model variants side by side
│   ├── cv_summary.csv · cv_plot.png    # rolling-origin CV results
│   ├── per_game_winners.csv            # per-game best model
│   ├── Project_Report.docx             # full 12-section academic report
│   └── eda/                            # diagnostic figures
├── requirements.txt
├── CITATION.cff
├── LICENSE  (MIT)
└── README.md
```

---

## Methodology highlights

### 1. The diff-target reformulation

The biggest single improvement.

```python
# V1: model has to relearn the (very strong) AR(1) signal
target_v1 = log1p(avg_players[t + 1])

# V2: model only has to learn the deviation from naive
target_v2 = log1p(avg_players[t + 1]) - log1p(avg_players[t])
y_pred_log = log1p(avg_players[t]) + model.predict(features)   # at inference
```

Effect on XGBoost: MASE 1.164 → 1.060 (-9%), RMSE 10,662 → 4,487 (-58%).
Feature importance redistributed from a single `log_avg` (74%) to a wider set including `quarter`, sale flags, `is_free`, and seasonal `month_cos`.

### 2. Pseudo-Huber loss

V1 XGBoost had a fat right tail — `RMSE / MAE ≈ 7` — driven by a handful of games whose volatility the squared loss disproportionately amplified. Switching to `objective="reg:pseudohubererror"` with `huber_slope=0.1` cut RMSE by more than half without hurting MAE.

### 3. Steam News auxiliary features

Per-month news / announcement counts from `ISteamNews/GetNewsForApp` were aggregated and added as 10 features (`news_count`, lags 1–6, rolling means 3 / 6 / 12, log-cumulative, has-news indicator).

Effect was asymmetric and interesting:

| Metric | V2 → V3 | Verdict |
|---|---|---|
| MAE / RMSE | ~unchanged | News doesn't help error *magnitude*. |
| **DirAcc** | 64.7% → 66.1% | News carries direction signal. |
| **MASE** (CV) | 1.06 → 0.95 (ens.) | News helps when it matters most. |

The news features rarely appear in the XGBoost top-15 by importance, but the LSTM clearly benefits — its MASE drops from 1.153 (V2) to 1.084 (V3).

### 4. Rolling-origin cross-validation

A single train/test split for a 14-year monthly panel could easily land on a lucky or adversarial window. Four folds with test windows starting at **2023-12, 2024-05, 2024-10, 2025-03** (each 11 months long, expanding training window) confirm the result is stable:

- Mean MASE 0.95 ± 0.08 for XGBoost V3 (n = 4 folds).
- 3 of 4 folds achieve MASE < 1, i.e. genuinely beat naive.
- Model rankings are identical in every fold: **XGBoost ≥ Ensemble > LSTM > naive**.

---

## Metrics

Eight metrics, each chosen to surface a different aspect of error:

| Metric | What it measures | Why include it |
|---|---|---|
| **MAE** | mean abs error, raw scale | sezgisel, outlier-tolerant |
| **RMSE** | root mean square error | outlier-sensitive — reveals heavy tails |
| **MAE_log / RMSE_log** | same on `log1p(players)` | matches the model loss surface |
| **MAPE / sMAPE** | percentage errors | scale-independent — games span 4 orders of magnitude |
| **R² (log)** | variance explained | comparable to literature, **but naive alone gives 0.967 here** |
| **DirAcc** | sign(Δ) correct? | operationally useful — direction matters in capacity planning |
| **MASE** | test MAE / in-sample naive MAE | **the metric**: <1 beats naive, >1 doesn't |

MASE is the single most informative number in this project. R² is reported for literature comparability but is essentially useless on its own at this resolution.

---

## Comparison with prior work

[Wirawan & Kusuma (2024), IJACSA](https://thesai.org/Publications/ViewPaper?Volume=15&Issue=12&Code=IJACSA&SerialNo=37) addresses the closest published problem (daily player-count prediction on top-100 Steam games) and reports R² = 0.9943, MAPE = 5.49%. On the surface those numbers are far better than this project's monthly MAPE of 13.7%.

Four methodological differences make a like-for-like comparison impossible:

1. **Horizon.** Daily prediction has far stronger one-step autocorrelation than monthly; a daily naive baseline alone should reach R² ≈ 0.99. No naive is reported.
2. **Split.** The 60/20/20 split is not explicitly stated as temporal — random splits cause data leakage in time series.
3. **Target scaling.** Min-Max scaling the target to [0, 1] compresses the MAPE denominator and underreports the real error.
4. **No naive baseline or MASE.** Whether the model adds value over trivial autocorrelation is unverifiable from the paper alone.

This project's mean MASE of 0.95 across 4 CV folds is a stronger statement than a single high R² in isolation: under strict temporal evaluation with an explicit baseline, the model *genuinely* beats naive.

---

## Reproducing the headline number

Total time on a modern CPU: ~35 min if you fetch news, ~10 min if you skip it.

```bash
pip install -r requirements.txt
python scripts/build_features.py        # ~30 s
python scripts/fetch_steam_news.py      # ~25 min (optional, V3 only)
python scripts/build_features_v3.py     # ~5 s
python scripts/cv_evaluation.py         # ~3 min
```

Expected output (last lines):

```text
[xgboost_v3]
  MAE       1101.801  ± 116.452
  MAPE        13.677  ± 0.153
  MASE         0.950  ± 0.084
  DirAcc      65.606  ± 0.882
```

---

## Limitations

- **Monthly granularity** smooths over patch-day spikes. Daily resolution would expose more dynamics — but at daily horizons the naive baseline becomes nearly unbeatable.
- **Coverage.** 362 popular multiplayer titles; not necessarily representative of single-player or long-tail games.
- **Missing external signals.** Game-update calendars, esports tournament dates, Twitch streamer attention, and competitor launches are absent. They almost certainly explain a meaningful chunk of remaining variance.
- **Classical models** (SARIMA, ETS) are weak here because they fit each game in isolation; the pooled ML / DL models that share information across games dominate.

## Future work

- **Quantile regression** for prediction intervals (XGBoost `reg:quantileerror`) + coverage as an additional metric.
- **Per-game embeddings** inside the LSTM to learn game-specific representations.
- **Hybrid models**: SARIMA / ETS for trend & seasonality, ML on residuals.
- **Richer external signals**: Twitch viewership, esports calendars, dated Steam Sale windows.
- **Multi-horizon forecasting**: extend target to t+3, t+6 and chart error decay.

---

## Citation

If you use this work, please cite via [CITATION.cff](CITATION.cff), or:

```bibtex
@software{gunes2026steam_forecasting,
  author       = {Mehmet Ali Güneş},
  title        = {Forecasting Monthly Player Counts of Steam Multiplayer Games
                  Using Machine Learning and Time Series Methods},
  year         = {2026},
  url          = {https://github.com/aanomali/steam-multiplayer-forecasting},
  license      = {MIT}
}
```

## License

[MIT](LICENSE) — free to use, modify, and redistribute.

## Acknowledgements

- **SteamCharts** for the monthly history data.
- **Valve Corporation** for the Steam Web API.
- The **statsmodels**, **XGBoost**, **PyTorch**, and **scikit-learn** maintainers.
