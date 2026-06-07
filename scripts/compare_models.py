"""Aggregate predictions from all models and produce comparison output.

Reads every CSV under reports/predictions/, computes metrics on the
common test set, writes a comparison table to reports/model_comparison.csv
and a bar plot to reports/model_comparison.png.

Also writes a per-game breakdown showing which model wins on each game
(by MAE), useful for spotting where pooled ML beats per-game classical
or vice-versa.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, "scripts/models")
from common import load_history, compute_metrics, TEST_START, PRED_DIR

MODEL_ORDER = [
    "naive", "seasonal_naive", "drift",
    "ets", "sarima",
    "ridge", "random_forest", "xgboost", "lstm",
    "ridge_v2", "random_forest_v2", "xgboost_v2", "lstm_v2",
    "ensemble_v2", "ensemble_v2_shrink", "ensemble_v2_xgb_heavy",
    "ridge_v3", "random_forest_v3", "xgboost_v3", "lstm_v3",
    "ensemble_v3", "ensemble_v3_shrink", "ensemble_v3_xgb_heavy",
]

REPORT_COLS = ["MAE", "RMSE", "MAE_log", "RMSE_log",
               "MAPE", "sMAPE", "R2_log", "DirAcc", "MASE", "n"]


def load_all_predictions(pred_dir: str = PRED_DIR) -> dict:
    out = {}
    for path in sorted(glob.glob(os.path.join(pred_dir, "*.csv"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name.endswith("_log"):
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        out[name] = df
    return out


def main():
    history = load_history()
    preds = load_all_predictions()
    if not preds:
        raise SystemExit("No prediction CSVs in reports/predictions/")
    print(f"Found {len(preds)} models: {list(preds.keys())}")

    rows = []
    for name, df in preds.items():
        m = compute_metrics(df, history=history, cutoff=TEST_START)
        rows.append({"model": name, **m})

    table = pd.DataFrame(rows).set_index("model")
    table = table.reindex([m for m in MODEL_ORDER if m in table.index] +
                          [m for m in table.index if m not in MODEL_ORDER])
    table = table[REPORT_COLS]

    out_csv = "reports/model_comparison.csv"
    table.to_csv(out_csv)
    print(f"\nSaved comparison table -> {out_csv}\n")

    fmt = table.copy()
    fmt["MAE"]      = fmt["MAE"].map(lambda x: f"{x:>10,.0f}")
    fmt["RMSE"]     = fmt["RMSE"].map(lambda x: f"{x:>10,.0f}")
    fmt["MAE_log"]  = fmt["MAE_log"].map(lambda x: f"{x:.4f}")
    fmt["RMSE_log"] = fmt["RMSE_log"].map(lambda x: f"{x:.4f}")
    fmt["MAPE"]     = fmt["MAPE"].map(lambda x: f"{x:5.1f}%")
    fmt["sMAPE"]    = fmt["sMAPE"].map(lambda x: f"{x:5.1f}%")
    fmt["R2_log"]   = fmt["R2_log"].map(lambda x: f"{x:.4f}")
    fmt["DirAcc"]   = fmt["DirAcc"].map(lambda x: f"{x:5.1f}%")
    fmt["MASE"]     = fmt["MASE"].map(lambda x: f"{x:.3f}")
    print(fmt.to_string())

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    metric_specs = [
        ("MAE",      "MAE (lower better)",      False),
        ("RMSE",     "RMSE (lower better)",     False),
        ("MAPE",     "MAPE % (lower better)",   False),
        ("sMAPE",    "sMAPE % (lower better)",  False),
        ("MASE",     "MASE — <1 beats naive",   False),
        ("DirAcc",   "Directional accuracy %",  True),
    ]
    for ax, (col, title, higher_is_better) in zip(axes.flat, metric_specs):
        vals = table[col].astype(float)
        colors = ["#5c9cd6" if higher_is_better else "#d97757"] * len(vals)
        if higher_is_better:
            best = vals.idxmax()
        else:
            best = vals.idxmin()
        for i, m in enumerate(vals.index):
            if m == best:
                colors[i] = "#3aa755"
        ax.barh(range(len(vals)), vals.values, color=colors)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(vals.index)
        ax.set_title(title)
        ax.invert_yaxis()
        for i, v in enumerate(vals.values):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig("reports/model_comparison.png", dpi=110)
    plt.close()
    print(f"\nSaved comparison plot -> reports/model_comparison.png")

    # Per-game winner (by MAE)
    all_long = []
    for name, df in preds.items():
        per_game = df.groupby("appid").apply(lambda g: float(np.abs(g["y_true"] - g["y_pred"]).mean()))
        all_long.append(pd.DataFrame({"appid": per_game.index, "model": name, "mae": per_game.values}))
    long = pd.concat(all_long, ignore_index=True)
    winners = long.loc[long.groupby("appid")["mae"].idxmin()]
    win_counts = winners["model"].value_counts()
    print(f"\nPer-game winner counts (by MAE on test):")
    for m, c in win_counts.items():
        print(f"  {m:18} {c:>4}  ({c / win_counts.sum() * 100:.1f}%)")
    win_counts.to_csv("reports/per_game_winners.csv")


if __name__ == "__main__":
    main()
