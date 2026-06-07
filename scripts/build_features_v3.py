"""Build V3 feature matrix: V2 features + Steam News-based signals.

Adds:
  news_count            news items at month t (current state)
  news_count_lag_{1..6} recent news history
  news_roll_mean_{3,6,12}  rolling average activity
  news_cumulative       total news up to month t (proxy for activity-age)
  has_news              binary, news_count > 0 (catches sparse signal)
"""

import os
import sys
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

FEATURES_IN  = "data/processed/features.csv"
NEWS_PATH    = "data/processed/steam_news_monthly.csv"
FEATURES_OUT = "data/processed/features_v3.csv"


def main():
    feats = pd.read_csv(FEATURES_IN, parse_dates=["date"])
    news = pd.read_csv(NEWS_PATH, parse_dates=["date"])

    news["date"] = news["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        news.groupby(["appid", "date"], as_index=False)["news_count"].sum()
    )

    feats = feats.merge(monthly, on=["appid", "date"], how="left")
    feats["news_count"] = feats["news_count"].fillna(0).astype(float)

    feats = feats.sort_values(["appid", "date"]).reset_index(drop=True)
    g = feats.groupby("appid")["news_count"]

    for k in (1, 2, 3, 6):
        feats[f"news_count_lag_{k}"] = g.shift(k).fillna(0)

    past = g.shift(1).fillna(0)
    feats["news_roll_mean_3"]  = past.groupby(feats["appid"]).rolling(3,  min_periods=1).mean().reset_index(level=0, drop=True)
    feats["news_roll_mean_6"]  = past.groupby(feats["appid"]).rolling(6,  min_periods=1).mean().reset_index(level=0, drop=True)
    feats["news_roll_mean_12"] = past.groupby(feats["appid"]).rolling(12, min_periods=1).mean().reset_index(level=0, drop=True)

    feats["news_cumulative"] = g.cumsum() - feats["news_count"]
    feats["log_news_cumulative"] = np.log1p(feats["news_cumulative"])
    feats["has_news"] = (feats["news_count"] > 0).astype(int)

    feats.to_csv(FEATURES_OUT, index=False)

    print(f"Saved -> {FEATURES_OUT}")
    print(f"  rows: {len(feats)}")
    print(f"  games with any news coverage: {(feats.groupby('appid')['news_count'].sum() > 0).sum()}/{feats['appid'].nunique()}")
    print(f"\nNews count stats (test split):")
    test = feats[feats["split"] == "test"]
    print(test["news_count"].describe().to_string())

    corr = feats[feats["split"] == "train"][[
        "news_count", "news_count_lag_1", "news_roll_mean_3",
        "log_news_cumulative",
        "target_log_avg_next", "target_diff_next",
    ]].corr()
    print(f"\nFeature → target correlations (train):")
    print(corr[["target_log_avg_next", "target_diff_next"]].round(3).to_string())


if __name__ == "__main__":
    main()
