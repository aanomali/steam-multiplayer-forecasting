"""Rolling-origin time series CV across 4 folds.

For each fold we have a different test window (stepping back 5 months).
Re-trains naive / XGBoost_v3 / LSTM_v3 / ensemble_v3 from scratch on
each fold's train+val data, then reports per-fold metrics + mean ± std.

This proves results aren't a fluke of one lucky test window.

Outputs:
  reports/cv_results.csv     one row per (fold, model) with all metrics
  reports/cv_summary.csv     mean ± std per model across folds
  reports/cv_plot.png        bar chart with error bars
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import xgboost as xgb

sys.path.insert(0, "scripts/models")
from common import (
    load_history, FEATURE_COLS,
    make_pred_frame, compute_metrics,
)
from deep import (
    SEQ_LEN, DYNAMIC_COLS,
    build_history_dynamic, SeqDataset, LSTMForecaster, train as lstm_train, predict as lstm_predict,
)
from deep_v3 import STATIC_COLS_V3, build_arrays_v3
from ml_v3 import NEWS_FEATURES

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

V3_FEATURES = "data/processed/features_v3.csv"

# 4 folds. Each test window is 11 months, step back 5 months per fold.
FOLDS = [
    {"name": "fold_0_2025-03", "test_start": "2025-03-01", "test_end": "2026-02-01"},
    {"name": "fold_1_2024-10", "test_start": "2024-10-01", "test_end": "2025-09-01"},
    {"name": "fold_2_2024-05", "test_start": "2024-05-01", "test_end": "2025-04-01"},
    {"name": "fold_3_2023-12", "test_start": "2023-12-01", "test_end": "2024-11-01"},
]
VAL_MONTHS = 6


def relabel_split(feats: pd.DataFrame, test_start: str, test_end: str,
                  val_months: int = VAL_MONTHS) -> pd.DataFrame:
    ts = pd.Timestamp(test_start)
    te = pd.Timestamp(test_end)
    vs = ts - pd.DateOffset(months=val_months)

    out = feats.copy()
    out["split"] = "unused"
    out.loc[out["date"] < vs, "split"] = "train"
    out.loc[(out["date"] >= vs) & (out["date"] < ts), "split"] = "val"
    out.loc[(out["date"] >= ts) & (out["date"] < te), "split"] = "test"
    return out


def naive_pred(test: pd.DataFrame) -> pd.DataFrame:
    return make_pred_frame(test, test["log_avg"].to_numpy(), "naive")


def xgb_v3_pred(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    cols = FEATURE_COLS + NEWS_FEATURES
    train_val = pd.concat([train, val], ignore_index=True)
    X_tr_only = train[cols].to_numpy(dtype=float)
    y_tr_only = train["target_diff_next"].to_numpy(dtype=float)
    X_val = val[cols].to_numpy(dtype=float)
    y_val = val["target_diff_next"].to_numpy(dtype=float)

    es = xgb.XGBRegressor(
        n_estimators=2000, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
        n_jobs=-1, random_state=seed,
        objective="reg:pseudohubererror", huber_slope=0.1,
        early_stopping_rounds=40, eval_metric="mae",
    )
    es.fit(X_tr_only, y_tr_only, eval_set=[(X_val, y_val)], verbose=False)
    best_n = (es.best_iteration + 1) if es.best_iteration is not None else 500

    final = xgb.XGBRegressor(
        n_estimators=best_n, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
        n_jobs=-1, random_state=seed,
        objective="reg:pseudohubererror", huber_slope=0.1,
    )
    X_train = train_val[cols].to_numpy(dtype=float)
    y_train = train_val["target_diff_next"].to_numpy(dtype=float)
    final.fit(X_train, y_train, verbose=False)

    X_test = test[cols].to_numpy(dtype=float)
    log_avg_test = test["log_avg"].to_numpy(dtype=float)
    y_pred_log = log_avg_test + final.predict(X_test)
    return make_pred_frame(test, y_pred_log, "xgboost_v3"), best_n


def lstm_v3_pred(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                 hist_dyn: dict, device: str = "cpu", seed: int = 42) -> pd.DataFrame:
    torch.manual_seed(seed); np.random.seed(seed)

    Xs_tr, Xst_tr, y_tr, _ = build_arrays_v3(train, hist_dyn)
    Xs_va, Xst_va, y_va, _ = build_arrays_v3(val, hist_dyn)
    Xs_te, Xst_te, y_te, test_idx_kept = build_arrays_v3(test, hist_dyn)

    st_mean = Xst_tr.mean(axis=0, keepdims=True)
    st_std  = Xst_tr.std(axis=0, keepdims=True) + 1e-6
    for arr in (Xst_tr, Xst_va, Xst_te):
        arr[:] = (arr - st_mean) / st_std
    seq_mean = Xs_tr[:, :, :3].mean(axis=(0, 1), keepdims=True)
    seq_std  = Xs_tr[:, :, :3].std(axis=(0, 1), keepdims=True) + 1e-6
    for arr in (Xs_tr, Xs_va, Xs_te):
        arr[:, :, :3] = (arr[:, :, :3] - seq_mean) / seq_std

    train_loader = DataLoader(SeqDataset(Xs_tr, Xst_tr, y_tr), batch_size=128, shuffle=True)
    val_loader   = DataLoader(SeqDataset(Xs_va, Xst_va, y_va), batch_size=256)
    test_loader  = DataLoader(SeqDataset(Xs_te, Xst_te, y_te), batch_size=256)

    model = LSTMForecaster(dyn_dim=len(DYNAMIC_COLS), static_dim=len(STATIC_COLS_V3),
                           hidden=64, dropout=0.15).to(device)
    model = lstm_train(model, train_loader, val_loader, epochs=40, patience=6, device=device)
    diff_pred = lstm_predict(model, test_loader, device=device)

    test_kept = test.loc[test_idx_kept].copy()
    log_avg_t = test_kept["log_avg"].to_numpy(dtype=float)
    y_pred_log = log_avg_t + diff_pred
    return make_pred_frame(test_kept, y_pred_log, "lstm_v3")


def avg_blend(*pred_dfs, model_name: str) -> pd.DataFrame:
    base = pred_dfs[0][["appid", "game_name", "date", "split", "log_avg_t",
                        "y_true_log", "y_true"]].copy()
    key = ["appid", "date"]
    yp = np.zeros(len(base))
    w = 1.0 / len(pred_dfs)
    for df in pred_dfs:
        merged = base.merge(df[key + ["y_pred_log"]], on=key, how="left")
        yp += w * merged["y_pred_log"].to_numpy()
    base["model"]      = model_name
    base["y_pred_log"] = yp
    base["y_pred"]     = np.expm1(np.clip(yp, a_min=-1, a_max=None))
    return base[["appid", "game_name", "date", "split", "model",
                 "log_avg_t", "y_true_log", "y_pred_log", "y_true", "y_pred"]]


def main():
    feats_full = pd.read_csv(V3_FEATURES, parse_dates=["date"])
    history = load_history()
    hist_dyn = build_history_dynamic(history)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = []
    t_global = time.time()

    for fold in FOLDS:
        t0 = time.time()
        feats = relabel_split(feats_full, fold["test_start"], fold["test_end"])
        train = feats[feats["split"] == "train"]
        val   = feats[feats["split"] == "val"]
        test  = feats[feats["split"] == "test"]
        print(f"\n{'='*68}")
        print(f"{fold['name']}  test={fold['test_start']}→{fold['test_end']}  "
              f"train={len(train)}, val={len(val)}, test={len(test)}, games={test['appid'].nunique()}")

        history_for_mase = history[history["date"] < pd.Timestamp(fold["test_start"])]

        pf_n = naive_pred(test)
        m = compute_metrics(pf_n, history=history_for_mase, cutoff=pd.Timestamp(fold["test_start"]))
        m.update({"fold": fold["name"], "model": "naive"})
        rows.append(m)
        print(f"  [naive]      MAE={m['MAE']:>9,.0f}  MAPE={m['MAPE']:.1f}%  MASE={m['MASE']:.3f}  DirAcc={m['DirAcc']:.1f}%")

        pf_x, best_n = xgb_v3_pred(train, val, test)
        m = compute_metrics(pf_x, history=history_for_mase, cutoff=pd.Timestamp(fold["test_start"]))
        m.update({"fold": fold["name"], "model": "xgboost_v3"})
        rows.append(m)
        print(f"  [xgb_v3]     MAE={m['MAE']:>9,.0f}  MAPE={m['MAPE']:.1f}%  MASE={m['MASE']:.3f}  DirAcc={m['DirAcc']:.1f}%  (best_n={best_n})")

        pf_l = lstm_v3_pred(train, val, test, hist_dyn, device=device)
        m = compute_metrics(pf_l, history=history_for_mase, cutoff=pd.Timestamp(fold["test_start"]))
        m.update({"fold": fold["name"], "model": "lstm_v3"})
        rows.append(m)
        print(f"  [lstm_v3]    MAE={m['MAE']:>9,.0f}  MAPE={m['MAPE']:.1f}%  MASE={m['MASE']:.3f}  DirAcc={m['DirAcc']:.1f}%")

        pf_e = avg_blend(pf_x, pf_l, model_name="ensemble_v3")
        m = compute_metrics(pf_e, history=history_for_mase, cutoff=pd.Timestamp(fold["test_start"]))
        m.update({"fold": fold["name"], "model": "ensemble_v3"})
        rows.append(m)
        print(f"  [ensemble]   MAE={m['MAE']:>9,.0f}  MAPE={m['MAPE']:.1f}%  MASE={m['MASE']:.3f}  DirAcc={m['DirAcc']:.1f}%")

        print(f"  fold time: {time.time() - t0:.0f}s")

    print(f"\nTotal CV time: {(time.time() - t_global) / 60:.1f} min")

    df = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    df.to_csv("reports/cv_results.csv", index=False)

    metric_cols = ["MAE", "RMSE", "MAPE", "sMAPE", "MAE_log", "R2_log", "DirAcc", "MASE"]
    summary = df.groupby("model")[metric_cols].agg(["mean", "std"]).round(4)
    summary.to_csv("reports/cv_summary.csv")

    print(f"\n{'='*68}\nCV SUMMARY (mean ± std across {len(FOLDS)} folds):\n")
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        print(f"\n[{model}]")
        for m in ["MAE", "MAPE", "MASE", "DirAcc"]:
            mu, sd = sub[m].mean(), sub[m].std()
            print(f"  {m:8} {mu:>9.3f}  ± {sd:.3f}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, m, title in zip(axes,
                            ["MAE", "MAPE", "MASE", "DirAcc"],
                            ["MAE (lower better)", "MAPE % (lower)", "MASE (<1 beats naive)", "Directional acc %"]):
        agg = df.groupby("model")[m].agg(["mean", "std"]).loc[
            ["naive", "xgboost_v3", "lstm_v3", "ensemble_v3"]
        ]
        ax.bar(range(len(agg)), agg["mean"], yerr=agg["std"], capsize=6,
               color=["#999", "#d97757", "#5c9cd6", "#3aa755"])
        ax.set_xticks(range(len(agg)))
        ax.set_xticklabels(agg.index, rotation=20)
        ax.set_title(title)
        for i, (mu, sd) in enumerate(zip(agg["mean"], agg["std"])):
            ax.text(i, mu, f"{mu:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig("reports/cv_plot.png", dpi=110)
    plt.close()
    print(f"\nSaved -> reports/cv_results.csv, reports/cv_summary.csv, reports/cv_plot.png")


if __name__ == "__main__":
    main()
