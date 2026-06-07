"""V2 ML models: predict the DIFF target on top of naive baseline.

Key reformulation: target = log_avg(t+1) - log_avg(t) instead of log_avg(t+1).
The model only has to learn the deviation from naive — naive's signal is
free. Final log prediction reconstructed as y_pred_log = log_avg + diff_pred.

Also: XGBoost switched to Pseudo-Huber loss (robust to outliers).
"""

import sys
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

from common import (
    load_features, load_history, split_features, FEATURE_COLS,
    make_pred_frame, save_predictions, compute_metrics, TEST_START,
)


def _report(name, pred_df, history, fit_time):
    m = compute_metrics(pred_df, history=history, cutoff=TEST_START)
    print(f"\n[{name}] (fit {fit_time:.1f}s)")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


def main():
    feats = load_features()
    history = load_history()
    train, val, test = split_features(feats)
    train_val = pd.concat([train, val], ignore_index=True)

    X_train = train_val[FEATURE_COLS].to_numpy(dtype=float)
    y_train_diff = train_val["target_diff_next"].to_numpy(dtype=float)
    X_test  = test[FEATURE_COLS].to_numpy(dtype=float)
    log_avg_test = test["log_avg"].to_numpy(dtype=float)

    print(f"X_train: {X_train.shape}, target=target_diff_next (diff over naive)")
    print(f"diff target mean={y_train_diff.mean():.4f}, std={y_train_diff.std():.4f}")

    t0 = time.time()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_train, y_train_diff)
    diff_pred = ridge.predict(X_test)
    y_pred_log = log_avg_test + diff_pred
    pf = make_pred_frame(test, y_pred_log, "ridge_v2")
    save_predictions("ridge_v2", pf)
    _report("ridge_v2", pf, history, time.time() - t0)

    t0 = time.time()
    rf = RandomForestRegressor(
        n_estimators=400, max_depth=18, min_samples_leaf=4,
        n_jobs=-1, random_state=42,
    )
    rf.fit(X_train, y_train_diff)
    diff_pred = rf.predict(X_test)
    y_pred_log = log_avg_test + diff_pred
    pf = make_pred_frame(test, y_pred_log, "random_forest_v2")
    save_predictions("random_forest_v2", pf)
    _report("random_forest_v2", pf, history, time.time() - t0)

    t0 = time.time()
    X_tr_only = train[FEATURE_COLS].to_numpy(dtype=float)
    y_tr_diff = train["target_diff_next"].to_numpy(dtype=float)
    X_val     = val[FEATURE_COLS].to_numpy(dtype=float)
    y_val_diff = val["target_diff_next"].to_numpy(dtype=float)

    es = xgb.XGBRegressor(
        n_estimators=2000, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, n_jobs=-1, random_state=42,
        objective="reg:pseudohubererror", huber_slope=0.1,
        early_stopping_rounds=40, eval_metric="mae",
    )
    es.fit(X_tr_only, y_tr_diff, eval_set=[(X_val, y_val_diff)], verbose=False)
    best_n = es.best_iteration + 1 if es.best_iteration is not None else 500
    print(f"  XGB_v2 best_iteration: {best_n}")

    final = xgb.XGBRegressor(
        n_estimators=best_n, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, n_jobs=-1, random_state=42,
        objective="reg:pseudohubererror", huber_slope=0.1,
    )
    final.fit(X_train, y_train_diff, verbose=False)
    diff_pred = final.predict(X_test)
    y_pred_log = log_avg_test + diff_pred
    pf = make_pred_frame(test, y_pred_log, "xgboost_v2")
    save_predictions("xgboost_v2", pf)
    _report("xgboost_v2", pf, history, time.time() - t0)

    fi = pd.Series(final.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print(f"\nTop 12 XGB_v2 feature importances (target=diff):")
    for name, score in fi.head(12).items():
        print(f"  {name:30} {score:.4f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()
