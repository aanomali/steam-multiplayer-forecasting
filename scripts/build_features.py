"""Feature engineering for Steam multiplayer player-count forecasting.

Builds a wide feature matrix (one row per game-month) from the cleaned
history + metadata files. Target is the NEXT month's log1p(avg_players),
i.e. 1-step horizon. All lag/rolling features use only past values
(shift before rolling) to avoid leakage.

Output:
  data/processed/features.csv

Reasoning behind feature choices is documented in scripts/eda.py /
reports/eda/ — strong lag-1 autocorr, mostly non-stationary, peak/avg
nearly collinear, skewed distributions.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

HIST_PATH = "data/processed/multiplayer_history.csv"
META_PATH = "data/processed/game_metadata.csv"
OUT_PATH  = "data/processed/features.csv"

TOP_GENRES = [
    "Action", "Indie", "Adventure", "Strategy", "Simulation",
    "RPG", "Massively Multiplayer", "Casual",
]


def months_since(end, start):
    s = pd.to_datetime(start)
    e = pd.to_datetime(end)
    return (e.dt.year - s.dt.year) * 12 + (e.dt.month - s.dt.month)


def add_features_per_game(g):
    g = g.sort_values("date").copy()
    log_avg  = np.log1p(g["avg_players"])
    log_peak = np.log1p(g["peak_players"])

    g["log_avg"]  = log_avg
    g["log_peak"] = log_peak
    g["peak_avg_ratio"] = g["peak_players"] / g["avg_players"].clip(lower=1)
    g["log_peak_avg_ratio"] = np.log(g["peak_avg_ratio"].clip(lower=1e-6))

    for k in (1, 2, 3, 6, 12):
        g[f"log_avg_lag_{k}"]  = log_avg.shift(k)
    g["log_peak_lag_1"]        = log_peak.shift(1)
    g["peak_avg_ratio_lag_1"]  = g["peak_avg_ratio"].shift(1)

    g["diff_1"]  = log_avg.diff(1)
    g["diff_12"] = log_avg.diff(12)
    g["diff_1_lag_1"]  = g["diff_1"].shift(1)
    g["diff_12_lag_1"] = g["diff_12"].shift(1)

    past = log_avg.shift(1)
    for w in (3, 6, 12):
        g[f"roll_mean_{w}"] = past.rolling(w, min_periods=max(2, w // 2)).mean()
        g[f"roll_std_{w}"]  = past.rolling(w, min_periods=max(2, w // 2)).std()
    g["roll_min_12"] = past.rolling(12, min_periods=4).min()
    g["roll_max_12"] = past.rolling(12, min_periods=4).max()

    g["target_log_avg_next"] = log_avg.shift(-1)
    g["target_avg_next"]     = g["avg_players"].shift(-1)
    g["target_diff_next"]    = log_avg.diff().shift(-1)

    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hist", default=HIST_PATH)
    p.add_argument("--meta", default=META_PATH)
    p.add_argument("--out",  default=OUT_PATH)
    p.add_argument("--val_start",  default="2024-08-01")
    p.add_argument("--test_start", default="2025-03-01")
    p.add_argument("--min_history", type=int, default=13,
                   help="drop early rows where lag_12 / roll_12 are still warming up")
    args = p.parse_args()

    hist = pd.read_csv(args.hist, parse_dates=["date"])
    meta = pd.read_csv(args.meta)
    meta["release_date"] = pd.to_datetime(meta["release_date"], errors="coerce")

    hist = hist.sort_values(["appid", "date"]).reset_index(drop=True)
    feats = hist.groupby("appid", group_keys=False).apply(add_features_per_game)

    feats["month"]     = feats["date"].dt.month
    feats["quarter"]   = feats["date"].dt.quarter
    feats["month_sin"] = np.sin(2 * np.pi * feats["month"] / 12)
    feats["month_cos"] = np.cos(2 * np.pi * feats["month"] / 12)

    feats["is_summer_sale"] = ((feats["month"] == 6) | (feats["month"] == 7)).astype(int)
    feats["is_winter_sale"] = (feats["month"] == 12).astype(int)
    feats["is_autumn_sale"] = (feats["month"] == 11).astype(int)
    feats["is_spring_sale"] = (feats["month"] == 3).astype(int)
    feats["any_major_sale"] = (
        feats["is_summer_sale"] | feats["is_winter_sale"] |
        feats["is_autumn_sale"] | feats["is_spring_sale"]
    ).astype(int)

    feats["is_covid_era"] = (
        (feats["date"] >= pd.Timestamp("2020-03-01")) &
        (feats["date"] <  pd.Timestamp("2022-04-01"))
    ).astype(int)

    feats = feats.merge(
        meta[[
            "appid", "release_date", "is_free", "price_initial_usd",
            "is_coop", "is_pvp", "is_online_pvp", "is_online_coop",
            "has_mmo", "has_in_app_purchases", "is_cross_platform_mp",
            "genres",
        ]],
        on="appid", how="left",
    )

    first_obs = feats.groupby("appid")["date"].transform("min")
    release_filled = feats["release_date"].fillna(first_obs)
    feats["age_months"] = months_since(feats["date"], release_filled).clip(lower=0)
    feats["log_age"]    = np.log1p(feats["age_months"])

    genres_split = feats["genres"].fillna("").str.split("|")
    for genre in TOP_GENRES:
        col = "genre_" + genre.lower().replace(" ", "_")
        feats[col] = genres_split.apply(lambda lst: genre in lst).astype(int)
    feats = feats.drop(columns=["genres"])

    for col in ["is_free", "is_coop", "is_pvp", "is_online_pvp", "is_online_coop",
                "has_mmo", "has_in_app_purchases", "is_cross_platform_mp"]:
        feats[col] = feats[col].fillna(False).astype(int)
    feats["price_initial_usd"] = feats["price_initial_usd"].fillna(0)

    g_idx = feats.groupby("appid").cumcount()
    feats = feats[g_idx >= args.min_history].copy()
    feats = feats.dropna(subset=["target_log_avg_next"]).copy()

    feats["split"] = "train"
    feats.loc[feats["date"] >= pd.Timestamp(args.val_start),  "split"] = "val"
    feats.loc[feats["date"] >= pd.Timestamp(args.test_start), "split"] = "test"

    cols = [
        "appid", "game_name", "date", "split",
        "target_log_avg_next", "target_avg_next", "target_diff_next",
        "log_avg", "log_peak", "log_peak_avg_ratio", "peak_avg_ratio",
        "log_avg_lag_1", "log_avg_lag_2", "log_avg_lag_3", "log_avg_lag_6", "log_avg_lag_12",
        "log_peak_lag_1", "peak_avg_ratio_lag_1",
        "diff_1", "diff_12", "diff_1_lag_1", "diff_12_lag_1",
        "roll_mean_3", "roll_mean_6", "roll_mean_12",
        "roll_std_3",  "roll_std_6",  "roll_std_12",
        "roll_min_12", "roll_max_12",
        "month", "quarter", "month_sin", "month_cos",
        "is_summer_sale", "is_winter_sale", "is_autumn_sale", "is_spring_sale",
        "any_major_sale", "is_covid_era",
        "age_months", "log_age",
        "is_free", "price_initial_usd",
        "is_coop", "is_pvp", "is_online_pvp", "is_online_coop",
        "has_mmo", "has_in_app_purchases", "is_cross_platform_mp",
    ] + [f"genre_{g.lower().replace(' ', '_')}" for g in TOP_GENRES]
    cols = [c for c in cols if c in feats.columns]
    feats = feats[cols]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    feats.to_csv(args.out, index=False)

    print(f"Saved {args.out}")
    print(f"  rows:           {len(feats):>7}")
    print(f"  games:          {feats['appid'].nunique():>7}")
    print(f"  feature cols:   {len(cols) - 5}")
    print(f"  date range:     {feats['date'].min().date()} -> {feats['date'].max().date()}")
    counts = feats["split"].value_counts().reindex(["train", "val", "test"])
    print(f"\nSplit sizes:")
    for s, n in counts.items():
        d = feats[feats["split"] == s]
        rng = f"{d['date'].min().date()} -> {d['date'].max().date()}" if len(d) else "—"
        print(f"  {s:5} : {n:>6} rows   ({rng})")

    na_per_col = feats.isna().sum()
    leftover = na_per_col[na_per_col > 0]
    if len(leftover):
        print(f"\nRemaining NaNs (after warm-up drop):")
        for col, n in leftover.items():
            print(f"  {col:30} {n}")


if __name__ == "__main__":
    main()
