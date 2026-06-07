"""Shared utilities for all forecasting models.

All model scripts produce a uniform prediction frame which is then
evaluated with the same metric definitions, so cross-model
comparisons are apples-to-apples.

Prediction frame columns:
    appid, game_name, date, model, split,
    y_true_log, y_pred_log, y_true, y_pred,
    log_avg_t  (current month's log_avg, for directional accuracy)
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

FEATURES_PATH = "data/processed/features.csv"
HISTORY_PATH  = "data/processed/multiplayer_history.csv"
META_PATH     = "data/processed/game_metadata.csv"
PRED_DIR      = "reports/predictions"

VAL_START  = pd.Timestamp("2024-08-01")
TEST_START = pd.Timestamp("2025-03-01")

FEATURE_COLS = [
    "log_avg", "log_peak", "log_peak_avg_ratio", "peak_avg_ratio",
    "log_avg_lag_1", "log_avg_lag_2", "log_avg_lag_3", "log_avg_lag_6", "log_avg_lag_12",
    "log_peak_lag_1", "peak_avg_ratio_lag_1",
    "diff_1", "diff_12", "diff_1_lag_1", "diff_12_lag_1",
    "roll_mean_3", "roll_mean_6", "roll_mean_12",
    "roll_std_3",  "roll_std_6",  "roll_std_12",
    "roll_min_12", "roll_max_12",
    "month_sin", "month_cos", "quarter",
    "is_summer_sale", "is_winter_sale", "is_autumn_sale", "is_spring_sale",
    "any_major_sale", "is_covid_era",
    "age_months", "log_age",
    "is_free", "price_initial_usd",
    "is_coop", "is_pvp", "is_online_pvp", "is_online_coop",
    "has_mmo", "has_in_app_purchases", "is_cross_platform_mp",
    "genre_action", "genre_indie", "genre_adventure", "genre_strategy",
    "genre_simulation", "genre_rpg", "genre_massively_multiplayer", "genre_casual",
]


def load_features(path: str = FEATURES_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def load_history(path: str = HISTORY_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["appid", "date"]).reset_index(drop=True)


def split_features(df: pd.DataFrame):
    return (
        df[df["split"] == "train"].copy(),
        df[df["split"] == "val"].copy(),
        df[df["split"] == "test"].copy(),
    )


def make_pred_frame(rows: pd.DataFrame, y_pred_log: np.ndarray, model_name: str) -> pd.DataFrame:
    """Build a uniform prediction frame from rows of features.csv."""
    out = rows[["appid", "game_name", "date", "split", "log_avg"]].copy()
    out = out.rename(columns={"log_avg": "log_avg_t"})
    out["model"] = model_name
    out["y_true_log"] = rows["target_log_avg_next"].to_numpy()
    out["y_pred_log"] = np.asarray(y_pred_log, dtype=float)
    out["y_true"] = rows["target_avg_next"].to_numpy()
    out["y_pred"] = np.expm1(np.clip(out["y_pred_log"], a_min=-1, a_max=None))
    return out[["appid", "game_name", "date", "split", "model",
                "log_avg_t", "y_true_log", "y_pred_log", "y_true", "y_pred"]]


def save_predictions(model_name: str, pred_df: pd.DataFrame, out_dir: str = PRED_DIR) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{model_name}.csv")
    pred_df.to_csv(path, index=False)
    return path


def _safe_mape(y_true, y_pred, eps=1.0):
    return float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps)) * 100)


def _smape(y_true, y_pred, eps=1.0):
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return float(np.mean(2 * np.abs(y_true - y_pred) / denom) * 100)


def _directional_accuracy(y_true, y_pred, y_prev):
    actual_dir = np.sign(y_true - y_prev)
    pred_dir   = np.sign(y_pred - y_prev)
    mask = actual_dir != 0
    if mask.sum() == 0:
        return float("nan")
    return float((actual_dir[mask] == pred_dir[mask]).mean() * 100)


def _mase_per_game(pred_df: pd.DataFrame, history: pd.DataFrame, cutoff: pd.Timestamp) -> float:
    """Mean of per-game MASE values.

    MASE_g = MAE_test(g) / mean(|y(t)-y(t-1)|) on in-sample (date < cutoff).
    """
    in_sample = history[history["date"] < cutoff].sort_values(["appid", "date"])
    naive_mae = (
        in_sample.groupby("appid")["avg_players"]
        .apply(lambda s: np.mean(np.abs(np.diff(s.values))) if len(s) >= 2 else np.nan)
    )
    test_mae = pred_df.groupby("appid").apply(
        lambda g: float(np.mean(np.abs(g["y_true"].values - g["y_pred"].values)))
    )
    joined = pd.DataFrame({"test_mae": test_mae, "naive_mae": naive_mae}).dropna()
    joined = joined[joined["naive_mae"] > 0]
    if len(joined) == 0:
        return float("nan")
    return float((joined["test_mae"] / joined["naive_mae"]).mean())


def compute_metrics(pred_df: pd.DataFrame, history: pd.DataFrame | None = None,
                    cutoff: pd.Timestamp = TEST_START) -> dict:
    """Compute standard metrics from a prediction frame (raw scale + log scale)."""
    y_true     = pred_df["y_true"].to_numpy()
    y_pred     = pred_df["y_pred"].to_numpy()
    y_true_log = pred_df["y_true_log"].to_numpy()
    y_pred_log = pred_df["y_pred_log"].to_numpy()
    prev_log   = pred_df["log_avg_t"].to_numpy()

    out = {
        "n":         int(len(pred_df)),
        "MAE":       float(np.abs(y_true - y_pred).mean()),
        "RMSE":      float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "MAE_log":   float(np.abs(y_true_log - y_pred_log).mean()),
        "RMSE_log":  float(np.sqrt(np.mean((y_true_log - y_pred_log) ** 2))),
        "MAPE":      _safe_mape(y_true, y_pred),
        "sMAPE":     _smape(y_true, y_pred),
        "R2_log":    float(r2_score(y_true_log, y_pred_log)) if len(y_true_log) > 1 else float("nan"),
        "DirAcc":    _directional_accuracy(y_true_log, y_pred_log, prev_log),
    }
    if history is not None:
        out["MASE"] = _mase_per_game(pred_df, history, cutoff)
    return out
