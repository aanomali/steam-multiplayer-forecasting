"""Exploratory data analysis for the Steam multiplayer dataset.

Reads data/processed/{multiplayer_history,game_metadata}.csv and writes
diagnostic plots to reports/eda/ plus a console summary covering
distributions, per-game series, seasonality, stationarity (ADF/KPSS),
autocorrelation, STL decomposition, and game-age effect.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import STL
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass
warnings.filterwarnings("ignore")

OUT_DIR   = "reports/eda"
HIST_PATH = "data/processed/multiplayer_history.csv"
META_PATH = "data/processed/game_metadata.csv"


def months_since(end, start):
    s = pd.to_datetime(start)
    e = pd.to_datetime(end)
    return (e.dt.year - s.dt.year) * 12 + (e.dt.month - s.dt.month)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    hist = pd.read_csv(HIST_PATH, parse_dates=["date"])
    meta = pd.read_csv(META_PATH)
    meta["release_date"] = pd.to_datetime(meta["release_date"], errors="coerce")

    print("=" * 64)
    print("DATASET OVERVIEW")
    print("=" * 64)
    print(f"Games:           {hist['appid'].nunique()}")
    print(f"Rows:            {len(hist)}")
    print(f"Date range:      {hist['date'].min().date()} -> {hist['date'].max().date()}")
    print(f"Distinct months: {hist['date'].nunique()}")
    rpg = hist.groupby("appid").size()
    print(f"Rows/game:       min={rpg.min()}, median={int(rpg.median())}, max={rpg.max()}")
    print(f"Missing values:  avg={hist['avg_players'].isna().sum()}, peak={hist['peak_players'].isna().sum()}, gain={hist['gain'].isna().sum()}")

    # 1. Distributions
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.histplot(np.log1p(hist["avg_players"]), bins=60, ax=axes[0, 0])
    axes[0, 0].set_title("log1p(avg_players)")
    sns.histplot(np.log1p(hist["peak_players"]), bins=60, ax=axes[0, 1])
    axes[0, 1].set_title("log1p(peak_players)")
    g = hist["gain"].dropna()
    sns.histplot(g.clip(g.quantile(0.01), g.quantile(0.99)), bins=60, ax=axes[1, 0])
    axes[1, 0].set_title("gain (clipped 1-99%)")
    sns.histplot(np.log1p(g.abs()), bins=60, ax=axes[1, 1])
    axes[1, 1].set_title("log1p(|gain|)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_distributions.png", dpi=110)
    plt.close()

    # 2. Top-12 games time-series gallery (log y)
    top = hist.groupby(["appid", "game_name"])["avg_players"].mean().nlargest(12).reset_index()
    fig, axes = plt.subplots(4, 3, figsize=(16, 13))
    for ax, (_, row) in zip(axes.flat, top.iterrows()):
        g = hist[hist["appid"] == row["appid"]].sort_values("date")
        ax.plot(g["date"], g["avg_players"], lw=1)
        ax.set_yscale("log")
        ax.set_title(row["game_name"][:32], fontsize=10)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.suptitle("Top 12 games by mean avg_players (log y)", y=1.0)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_top_games_ts.png", dpi=110)
    plt.close()

    # 3. Genre + F2P/paid + flags
    meta_g = meta.assign(genre=meta["genres"].fillna("").str.split("|")).explode("genre")
    top_genres = meta_g["genre"].value_counts().head(10).index
    meta_g = meta_g[meta_g["genre"].isin(top_genres)]
    merged = hist.merge(meta_g[["appid", "genre"]], on="appid")
    by_genre = merged.groupby("genre")["avg_players"].apply(lambda x: np.log1p(x).median()).sort_values()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    by_genre.plot(kind="barh", ax=axes[0], color="steelblue")
    axes[0].set_title("Median log1p(avg_players) by genre")
    free_m = hist.merge(meta[["appid", "is_free"]], on="appid")
    sns.boxplot(data=free_m, x="is_free", y="avg_players", ax=axes[1], showfliers=False)
    axes[1].set_yscale("log")
    axes[1].set_title("avg_players: F2P vs paid (log y)")
    mmo_m = hist.merge(meta[["appid", "has_mmo", "is_online_pvp", "is_coop"]], on="appid")
    flag_long = pd.melt(mmo_m, id_vars=["avg_players"], value_vars=["has_mmo", "is_online_pvp", "is_coop"], var_name="flag")
    flag_long = flag_long[flag_long["value"] == True]
    sns.boxplot(data=flag_long, x="flag", y="avg_players", ax=axes[2], showfliers=False)
    axes[2].set_yscale("log")
    axes[2].set_title("avg_players by category flag (True only, log y)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_category_breakdown.png", dpi=110)
    plt.close()

    # 4. Seasonality (month-of-year on per-game z-score of log)
    hh = hist.copy()
    hh["log_avg"] = np.log1p(hh["avg_players"])
    hh["z_log_avg"] = hh.groupby("appid")["log_avg"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    hh["month"] = hh["date"].dt.month
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=hh, x="month", y="z_log_avg", showfliers=False, ax=ax)
    ax.axhline(0, color="red", lw=0.8, ls="--")
    ax.set_title("Per-game z-score of log(avg_players) by month — seasonality check")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_seasonality.png", dpi=110)
    plt.close()

    # 5. Stationarity (ADF + KPSS per game)
    print("\n" + "=" * 64)
    print("STATIONARITY (log1p(avg_players) per game, alpha=0.05)")
    print("=" * 64)
    adf_p, kpss_p, tested = [], [], 0
    for appid, g in hist.groupby("appid"):
        x = np.log1p(g.sort_values("date")["avg_players"].values)
        if len(x) < 24:
            continue
        tested += 1
        try:
            adf_p.append(adfuller(x, autolag="AIC")[1])
        except Exception:
            pass
        try:
            kpss_p.append(kpss(x, regression="c", nlags="auto")[1])
        except Exception:
            pass
    adf_p = np.array(adf_p); kpss_p = np.array(kpss_p)
    print(f"Series tested:           {tested}")
    print(f"ADF rejects H0 (stat.):  {(adf_p < 0.05).sum():>4} / {len(adf_p)}  ({(adf_p < 0.05).mean()*100:.1f}%)")
    print(f"KPSS rejects H0 (non-s): {(kpss_p < 0.05).sum():>4} / {len(kpss_p)}  ({(kpss_p < 0.05).mean()*100:.1f}%)")
    print("Interpretation: if most ADF p>0.05 AND most KPSS p<0.05 -> series tend to be non-stationary; differencing recommended.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(adf_p, bins=30, edgecolor="black"); axes[0].axvline(0.05, color="red", ls="--"); axes[0].set_title("ADF p-values (low = stationary)"); axes[0].set_xlabel("p")
    axes[1].hist(kpss_p, bins=30, edgecolor="black"); axes[1].axvline(0.05, color="red", ls="--"); axes[1].set_title("KPSS p-values (low = non-stationary)"); axes[1].set_xlabel("p")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/05_stationarity.png", dpi=110)
    plt.close()

    # 6. ACF/PACF for representative games
    reps = [(730, "Counter-Strike 2"), (570, "Dota 2"), (105600, "Terraria")]
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    for i, (appid, _) in enumerate(reps):
        sub = hist[hist["appid"] == appid].sort_values("date")
        if len(sub) < 30:
            continue
        x = np.log1p(sub["avg_players"].values)
        name = sub["game_name"].iloc[0]
        plot_acf(x, lags=24, ax=axes[i, 0]); axes[i, 0].set_title(f"ACF: {name}")
        plot_pacf(x, lags=24, ax=axes[i, 1], method="ywm"); axes[i, 1].set_title(f"PACF: {name}")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/06_acf_pacf.png", dpi=110)
    plt.close()

    # 7. STL decomposition for CS2 (long history, clear patterns)
    cs2 = hist[hist["appid"] == 730].sort_values("date").set_index("date")["avg_players"]
    if len(cs2) >= 36:
        s = np.log1p(cs2.asfreq("MS")).interpolate()
        stl = STL(s, period=12, robust=True).fit()
        fig = stl.plot()
        fig.set_size_inches(12, 8)
        fig.suptitle("STL decomposition: Counter-Strike 2 (log scale)", y=1.01)
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/07_stl_cs2.png", dpi=110)
        plt.close()

    # 8. Cross-feature correlation + lag-1 autocorr distribution
    print("\n" + "=" * 64)
    print("FEATURE CORRELATIONS")
    print("=" * 64)
    print(hist[["avg_players", "peak_players", "gain"]].corr().round(3).to_string())
    print(f"\nlog corr: avg vs peak = {np.log1p(hist[['avg_players','peak_players']]).corr().iloc[0,1]:.3f}")

    lag1 = []
    for appid, g in hist.groupby("appid"):
        x = np.log1p(g.sort_values("date")["avg_players"])
        if len(x) > 24:
            lag1.append(x.autocorr(lag=1))
    lag1 = np.array(lag1)
    print(f"\nLag-1 autocorr of log(avg_players): mean={lag1.mean():.3f}, median={np.median(lag1):.3f}, min={lag1.min():.3f}, max={lag1.max():.3f}")
    print(f"  fraction with lag-1 > 0.7: {(lag1 > 0.7).mean()*100:.1f}%")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(lag1, bins=30, edgecolor="black")
    ax.set_title("Lag-1 autocorrelation across games — log(avg_players)")
    ax.set_xlabel("autocorr(1)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/08_lag1_autocorr.png", dpi=110)
    plt.close()

    # 9. Game-age effect
    age_df = hist.merge(meta[["appid", "release_date"]], on="appid")
    age_df = age_df.dropna(subset=["release_date"])
    age_df["age_months"] = months_since(age_df["date"], age_df["release_date"])
    age_df = age_df[(age_df["age_months"] >= 0) & (age_df["age_months"] <= 180)]
    age_df["age_bin"] = pd.cut(age_df["age_months"], bins=range(0, 181, 6))
    summary = age_df.groupby("age_bin")["avg_players"].agg(["median", "mean", "count"]).reset_index()
    summary["age_mid"] = summary["age_bin"].apply(lambda x: x.mid if pd.notna(x) else np.nan)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(summary["age_mid"], summary["median"], marker="o", label="median", lw=2)
    ax.plot(summary["age_mid"], summary["mean"], marker="s", label="mean", alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("months since release")
    ax.set_ylabel("avg_players (log)")
    ax.set_title("Player count vs game age (pooled across games)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/09_age_effect.png", dpi=110)
    plt.close()

    print(f"\nPlots saved to {OUT_DIR}/")
    for f in sorted(os.listdir(OUT_DIR)):
        print(f"  {f}")


if __name__ == "__main__":
    main()
