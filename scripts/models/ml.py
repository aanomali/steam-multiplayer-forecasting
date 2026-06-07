"""Cross-sectional ML models on the engineered feature matrix.

A single global model is trained across all (game, month) rows using
the 47 features built in scripts/build_features.py. Target is
log1p(avg_players) at month t+1.

Three models — increasing capacity:
  ridge:        linear, L2 regularised, baseline ML control
  random_forest: nonlinear, bagged trees, robust to noise
  xgboost:      gradient-boosted trees, usually the strongest pooled
                model for tabular features.

All fit on train+val (date < 2025-03-01), predict on test.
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


def _report(name, pred_df, history, train_time):
    m = compute_metrics(pred_df, history=history, cutoff=TEST_START)
    print(f"\n[{name}] (fit {train_time:.1f}s)")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


def main():
    feats = load_features()
    history = load_history()

    train, val, test = split_features(feats)
    train_val = pd.concat([train, val], ignore_index=True)

    X_train = train_val[FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_val["target_log_avg_next"].to_numpy(dtype=float)
    X_test  = test[FEATURE_COLS].to_numpy(dtype=float)

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"feature count: {len(FEATURE_COLS)}")

    # 1) Ridge regression (scaled)
    t0 = time.time()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    pf = make_pred_frame(test, ridge_pred, "ridge")
    save_predictions("ridge", pf)
    _report("ridge", pf, history, time.time() - t0)

    # 2) Random Forest
    t0 = time.time()
    rf = RandomForestRegressor(
        n_estimators=400, max_depth=18, min_samples_leaf=4,
        n_jobs=-1, random_state=42,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    pf = make_pred_frame(test, rf_pred, "random_forest")
    save_predictions("random_forest", pf)
    _report("random_forest", pf, history, time.time() - t0)

    # 3) XGBoost (use val for early stopping → refit on train+val with chosen n_estimators)
    t0 = time.time()
    X_tr_only = train[FEATURE_COLS].to_numpy(dtype=float)
    y_tr_only = train["target_log_avg_next"].to_numpy(dtype=float)
    X_val     = val[FEATURE_COLS].to_numpy(dtype=float)
    y_val     = val["target_log_avg_next"].to_numpy(dtype=float)

    es = xgb.XGBRegressor(
        n_estimators=2000, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, n_jobs=-1, random_state=42,
        early_stopping_rounds=40, eval_metric="rmse",
    )
    es.fit(X_tr_only, y_tr_only, eval_set=[(X_val, y_val)], verbose=False)
    best_n = es.best_iteration + 1 if es.best_iteration is not None else 500
    print(f"  XGB best_iteration (early stop on val): {best_n}")

    final = xgb.XGBRegressor(
        n_estimators=best_n, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, n_jobs=-1, random_state=42,
    )
    final.fit(X_train, y_train, verbose=False)
    xgb_pred = final.predict(X_test)
    pf = make_pred_frame(test, xgb_pred, "xgboost")
    save_predictions("xgboost", pf)
    _report("xgboost", pf, history, time.time() - t0)

    fi = pd.Series(final.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print(f"\nTop 12 XGB feature importances:")
    for name, score in fi.head(12).items():
        print(f"  {name:30} {score:.4f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()
