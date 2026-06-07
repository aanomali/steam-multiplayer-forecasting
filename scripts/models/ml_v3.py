"""V3 ML models: V2 (diff target + Huber) plus Steam News features."""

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
    load_history, split_features, FEATURE_COLS,
    make_pred_frame, save_predictions, compute_metrics, TEST_START,
)

V3_FEATURES = "data/processed/features_v3.csv"
NEWS_FEATURES = [
    "news_count", "news_count_lag_1", "news_count_lag_2",
    "news_count_lag_3", "news_count_lag_6",
    "news_roll_mean_3", "news_roll_mean_6", "news_roll_mean_12",
    "log_news_cumulative", "has_news",
]


def _report(name, pred_df, history, fit_time):
    m = compute_metrics(pred_df, history=history, cutoff=TEST_START)
    print(f"\n[{name}] (fit {fit_time:.1f}s)")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


def main():
    feats = pd.read_csv(V3_FEATURES, parse_dates=["date"])
    history = load_history()

    all_features = FEATURE_COLS + NEWS_FEATURES
    print(f"feature count: {len(all_features)} (base {len(FEATURE_COLS)} + news {len(NEWS_FEATURES)})")

    train, val, test = split_features(feats)
    train_val = pd.concat([train, val], ignore_index=True)

    X_train = train_val[all_features].to_numpy(dtype=float)
    y_train = train_val["target_diff_next"].to_numpy(dtype=float)
    X_test  = test[all_features].to_numpy(dtype=float)
    log_avg_test = test["log_avg"].to_numpy(dtype=float)

    t0 = time.time()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_train, y_train)
    y_pred_log = log_avg_test + ridge.predict(X_test)
    pf = make_pred_frame(test, y_pred_log, "ridge_v3")
    save_predictions("ridge_v3", pf)
    _report("ridge_v3", pf, history, time.time() - t0)

    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=400, max_depth=18, min_samples_leaf=4,
                               n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_log = log_avg_test + rf.predict(X_test)
    pf = make_pred_frame(test, y_pred_log, "random_forest_v3")
    save_predictions("random_forest_v3", pf)
    _report("random_forest_v3", pf, history, time.time() - t0)

    t0 = time.time()
    X_tr = train[all_features].to_numpy(dtype=float)
    y_tr = train["target_diff_next"].to_numpy(dtype=float)
    X_val = val[all_features].to_numpy(dtype=float)
    y_val = val["target_diff_next"].to_numpy(dtype=float)

    es = xgb.XGBRegressor(
        n_estimators=2000, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
        n_jobs=-1, random_state=42,
        objective="reg:pseudohubererror", huber_slope=0.1,
        early_stopping_rounds=40, eval_metric="mae",
    )
    es.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    best_n = (es.best_iteration + 1) if es.best_iteration is not None else 500
    print(f"  XGB_v3 best_iteration: {best_n}")

    final = xgb.XGBRegressor(
        n_estimators=best_n, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
        n_jobs=-1, random_state=42,
        objective="reg:pseudohubererror", huber_slope=0.1,
    )
    final.fit(X_train, y_train, verbose=False)
    diff_pred = final.predict(X_test)
    y_pred_log = log_avg_test + diff_pred
    pf = make_pred_frame(test, y_pred_log, "xgboost_v3")
    save_predictions("xgboost_v3", pf)
    _report("xgboost_v3", pf, history, time.time() - t0)

    fi = pd.Series(final.feature_importances_, index=all_features).sort_values(ascending=False)
    print(f"\nTop 15 XGB_v3 feature importances:")
    for name, score in fi.head(15).items():
        flag = " *NEWS" if name in NEWS_FEATURES else ""
        print(f"  {name:30} {score:.4f}{flag}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()
