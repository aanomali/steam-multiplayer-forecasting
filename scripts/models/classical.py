"""Classical time-series models per game.

SARIMA: walk-forward 1-step with parameter-frozen append (statsmodels
        SARIMAX append API). Each test month uses true past observations.

ETS:    Holt-Winters additive (trend + seasonal). Fit-once-forecast-all
        because statsmodels ExponentialSmoothing has no efficient append.
        Errors can compound over the 11-step horizon — this is a known
        disadvantage vs the walk-forward SARIMA.

Both fit on log1p(avg_players) up to the last train+val month, then
forecast test months. Fits that fail or series too short fall back to
naive (last value) so every game is represented in the output.
"""

import sys
import time
import warnings
import numpy as np
import pandas as pd

import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from common import (
    load_features, load_history, split_features,
    make_pred_frame, save_predictions, compute_metrics, TEST_START,
)

warnings.filterwarnings("ignore")


def per_game_series(history: pd.DataFrame, appid: int) -> pd.Series:
    g = history[history["appid"] == appid].sort_values("date")
    s = pd.Series(
        np.log1p(g["avg_players"].to_numpy()),
        index=pd.DatetimeIndex(g["date"]).to_period("M").to_timestamp(how="S"),
        name=appid,
    )
    s = s.asfreq("MS")
    if s.isna().any():
        s = s.interpolate(method="time").ffill().bfill()
    return s


def fit_sarimax_walkforward(train: pd.Series, test_actuals: pd.Series) -> np.ndarray:
    model = sm.tsa.SARIMAX(
        train, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
        enforce_stationarity=False, enforce_invertibility=False,
    )
    fit = model.fit(disp=False, maxiter=100)
    preds = []
    current_fit = fit
    for actual in test_actuals:
        fc = float(current_fit.forecast(steps=1).iloc[0])
        preds.append(fc)
        current_fit = current_fit.append([actual], refit=False)
    return np.array(preds, dtype=float)


def fit_ets_oneshot(train: pd.Series, n_test: int) -> np.ndarray:
    model = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=12,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True, use_brute=False)
    fc = fit.forecast(n_test)
    return np.asarray(fc.values, dtype=float)


def run_classical(model_name: str, fit_fn, feats: pd.DataFrame, history: pd.DataFrame,
                  min_train_obs: int = 30, verbose_every: int = 50) -> pd.DataFrame:
    _, _, test = split_features(feats)
    appids = test["appid"].unique().tolist()
    test = test.sort_values(["appid", "date"]).reset_index(drop=True)

    preds_log = np.full(len(test), np.nan, dtype=float)
    fail_naive = 0
    t0 = time.time()

    for i, appid in enumerate(appids, 1):
        series = per_game_series(history, appid)
        test_rows = test[test["appid"] == appid]
        test_dates = pd.DatetimeIndex(test_rows["date"])

        train = series[series.index < TEST_START]
        if len(train) < min_train_obs:
            test_idx = test_rows.index.to_numpy()
            preds_log[test_idx] = float(train.iloc[-1]) if len(train) else 0.0
            fail_naive += 1
            continue

        test_actuals = series.reindex(test_dates).to_numpy()

        try:
            if model_name == "sarima":
                yhat = fit_fn(train, test_actuals)
            else:
                yhat = fit_fn(train, len(test_actuals))
        except Exception:
            yhat = np.full(len(test_actuals), float(train.iloc[-1]))
            fail_naive += 1

        lo = float(train.min()) - 2.0
        hi = float(train.max()) + 2.0
        bad = ~np.isfinite(yhat) | (yhat < lo) | (yhat > hi)
        if bad.any():
            yhat = yhat.copy()
            yhat[bad] = float(train.iloc[-1])

        test_idx = test_rows.index.to_numpy()
        preds_log[test_idx] = yhat

        if i % verbose_every == 0 or i == len(appids):
            elapsed = time.time() - t0
            eta = elapsed / i * (len(appids) - i)
            print(f"  [{model_name}] {i}/{len(appids)} games  elapsed={elapsed:.0f}s  eta={eta:.0f}s  fallback={fail_naive}")

    pf = make_pred_frame(test, preds_log, model_name)
    return pf


def main():
    feats = load_features()
    history = load_history()

    pf_sarima = run_classical("sarima", fit_sarimax_walkforward, feats, history)
    p = save_predictions("sarima", pf_sarima)
    m = compute_metrics(pf_sarima, history=history, cutoff=TEST_START)
    print(f"\n[sarima] -> {p}")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")

    pf_ets = run_classical("ets", fit_ets_oneshot, feats, history)
    p = save_predictions("ets", pf_ets)
    m = compute_metrics(pf_ets, history=history, cutoff=TEST_START)
    print(f"\n[ets] -> {p}")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()
