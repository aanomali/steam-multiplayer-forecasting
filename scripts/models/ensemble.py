"""Ensemble of V2 models — simple and weighted blends.

Both XGBoost_v2 and LSTM_v2 predict the DIFF target (deviation from naive),
so their final log-predictions are naive + each model's diff. We try:
  ensemble_v2        = average of xgboost_v2 and lstm_v2
  ensemble_v2_shrink = (xgboost_v2 + lstm_v2 + naive) / 3   (shrink toward naive)

The second variant is useful when individual models overshoot; the
naive component provides an explicit regularizer toward "no change".
"""

import sys
import numpy as np
import pandas as pd

from common import (
    load_history, save_predictions, compute_metrics, TEST_START, PRED_DIR,
)


def load(name):
    return pd.read_csv(f"{PRED_DIR}/{name}.csv", parse_dates=["date"])


def blend(*pred_dfs, weights=None, model_name="ensemble"):
    if weights is None:
        weights = [1.0 / len(pred_dfs)] * len(pred_dfs)
    assert abs(sum(weights) - 1.0) < 1e-6

    base = pred_dfs[0][["appid", "game_name", "date", "split", "log_avg_t",
                        "y_true_log", "y_true"]].copy()
    key = ["appid", "date"]
    y_pred_log = np.zeros(len(base))
    for df, w in zip(pred_dfs, weights):
        merged = base.merge(df[key + ["y_pred_log"]], on=key, how="left")
        y_pred_log += w * merged["y_pred_log"].to_numpy()
    base["model"]     = model_name
    base["y_pred_log"] = y_pred_log
    base["y_pred"]    = np.expm1(np.clip(y_pred_log, a_min=-1, a_max=None))
    return base[["appid", "game_name", "date", "split", "model",
                 "log_avg_t", "y_true_log", "y_pred_log", "y_true", "y_pred"]]


def main():
    history = load_history()

    xgb_v2  = load("xgboost_v2")
    lstm_v2 = load("lstm_v2")
    naive   = load("naive")

    ens = blend(xgb_v2, lstm_v2, model_name="ensemble_v2")
    save_predictions("ensemble_v2", ens)
    m = compute_metrics(ens, history=history, cutoff=TEST_START)
    print(f"[ensemble_v2] (xgb_v2 + lstm_v2 / 2)")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")

    ens_shrink = blend(xgb_v2, lstm_v2, naive, model_name="ensemble_v2_shrink")
    save_predictions("ensemble_v2_shrink", ens_shrink)
    m = compute_metrics(ens_shrink, history=history, cutoff=TEST_START)
    print(f"\n[ensemble_v2_shrink] (xgb_v2 + lstm_v2 + naive / 3)")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")

    ens_xheavy = blend(xgb_v2, lstm_v2, naive, weights=[0.55, 0.25, 0.20],
                       model_name="ensemble_v2_xgb_heavy")
    save_predictions("ensemble_v2_xgb_heavy", ens_xheavy)
    m = compute_metrics(ens_xheavy, history=history, cutoff=TEST_START)
    print(f"\n[ensemble_v2_xgb_heavy] (0.55 xgb + 0.25 lstm + 0.20 naive)")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()
