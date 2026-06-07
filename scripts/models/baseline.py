"""Baseline forecasts: naive, seasonal-naive, drift.

These set the floor that more sophisticated models must beat to justify
their complexity (see MASE — MASE < 1 means we beat the naive baseline).
"""

import sys
import numpy as np
import pandas as pd

from common import (
    load_features, load_history, split_features,
    make_pred_frame, save_predictions, compute_metrics, TEST_START,
)


def add_seasonal_lookup(rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """For each row (appid, date=t), attach log_avg at (t+1) - 12 = t - 11.

    The target is y(t+1), so seasonal-naive predicts y(t+1-12).
    """
    hist = history[["appid", "date", "avg_players"]].copy()
    hist["log_avg_hist"] = np.log1p(hist["avg_players"])
    rows = rows.copy()
    rows["seasonal_lookup_date"] = rows["date"] - pd.DateOffset(months=11)
    merged = rows.merge(
        hist.rename(columns={"date": "seasonal_lookup_date", "log_avg_hist": "y_seasonal_log"}),
        on=["appid", "seasonal_lookup_date"], how="left",
    )
    return merged


def main():
    feats = load_features()
    history = load_history()
    _, _, test = split_features(feats)
    print(f"Baseline test rows: {len(test)}, games: {test['appid'].nunique()}")

    # 1) Naive — last observed value
    y_pred_naive = test["log_avg"].to_numpy()
    pf_naive = make_pred_frame(test, y_pred_naive, "naive")

    # 2) Seasonal naive — same month previous year
    test_seas = add_seasonal_lookup(test, history)
    missing = test_seas["y_seasonal_log"].isna().sum()
    fallback = test_seas["log_avg"]  # if no value 11 months back, fall back to naive
    y_pred_seasonal = test_seas["y_seasonal_log"].fillna(fallback).to_numpy()
    pf_seasonal = make_pred_frame(test, y_pred_seasonal, "seasonal_naive")
    print(f"  seasonal-naive: {missing} rows fell back to naive (no observation 11 months back)")

    # 3) Drift — extrapolate average per-month change over last 6 months
    last_drift = (test["log_avg"] - test["log_avg_lag_6"]) / 6.0
    last_drift = last_drift.fillna(0.0)
    y_pred_drift = (test["log_avg"] + last_drift).to_numpy()
    pf_drift = make_pred_frame(test, y_pred_drift, "drift")

    for pf in (pf_naive, pf_seasonal, pf_drift):
        name = pf["model"].iloc[0]
        path = save_predictions(name, pf)
        m = compute_metrics(pf, history=history, cutoff=TEST_START)
        print(f"\n[{name}] -> {path}")
        print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  "
              f"MAPE={m['MAPE']:>6.1f}%  sMAPE={m['sMAPE']:>5.1f}%")
        print(f"  MAE_log={m['MAE_log']:.4f}  RMSE_log={m['RMSE_log']:.4f}  "
              f"R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()
