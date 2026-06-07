"""Fetch Steam news / announcements per game via the public ISteamNews API.

Used as a proxy for "update activity" — months with more news items
tend to coincide with patches, events, sales pushes, marketing pushes.
The hypothesis is that these explain a chunk of the player-count
variance our features currently miss.

Output:
  data/processed/steam_news_raw.csv    one row per news item
  data/processed/steam_news_monthly.csv  (appid, year_month, news_count)
"""

import os
import sys
import time
import json
import argparse
import requests
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

API = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"
HEADERS = {"User-Agent": "research-bot"}


def fetch_news_for_game(appid, sleep=0.4, max_pages=20):
    items = []
    enddate = None
    for _ in range(max_pages):
        params = {
            "appid": appid,
            "count": 100,
            "maxlength": 1,
            "format": "json",
        }
        if enddate is not None:
            params["enddate"] = enddate
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                time.sleep(5)
                continue
            if r.status_code != 200:
                break
            data = r.json().get("appnews", {})
            news = data.get("newsitems", [])
        except Exception:
            break

        if not news:
            break
        new_items = [n for n in news if n.get("gid") not in {it.get("gid") for it in items}]
        items.extend(new_items)
        oldest = min(n.get("date", 0) for n in news)
        if enddate is not None and oldest >= enddate:
            break
        enddate = oldest - 1
        time.sleep(sleep)
        if not new_items:
            break
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta", default="data/processed/game_metadata.csv")
    p.add_argument("--out_raw",     default="data/processed/steam_news_raw.csv")
    p.add_argument("--out_monthly", default="data/processed/steam_news_monthly.csv")
    p.add_argument("--sleep",   type=float, default=0.4)
    p.add_argument("--verbose", type=int, default=10)
    args = p.parse_args()

    meta = pd.read_csv(args.meta)
    appids = meta["appid"].tolist()
    print(f"Fetching news for {len(appids)} games...")

    rows = []
    t0 = time.time()
    for i, appid in enumerate(appids, 1):
        items = fetch_news_for_game(appid, sleep=args.sleep)
        for it in items:
            rows.append({
                "appid":  appid,
                "gid":    it.get("gid"),
                "ts":     it.get("date", 0),
                "feedname": it.get("feedname", ""),
                "feedlabel": it.get("feedlabel", ""),
            })
        if i % args.verbose == 0 or i == len(appids):
            elapsed = time.time() - t0
            eta = elapsed / i * (len(appids) - i)
            print(f"  [{i:>3}/{len(appids)}] {appid:>8}  total_news={len(rows)}  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    df = pd.DataFrame(rows)
    if df.empty:
        print("No news fetched!")
        return

    df = df.drop_duplicates(subset=["appid", "gid"])
    df["datetime"]   = pd.to_datetime(df["ts"], unit="s")
    df["year_month"] = df["datetime"].dt.to_period("M").dt.to_timestamp()

    os.makedirs(os.path.dirname(args.out_raw), exist_ok=True)
    df.to_csv(args.out_raw, index=False)

    monthly = (
        df.groupby(["appid", "year_month"]).size()
        .reset_index(name="news_count")
        .rename(columns={"year_month": "date"})
    )
    monthly.to_csv(args.out_monthly, index=False)

    print(f"\nRaw items:    {len(df)}  -> {args.out_raw}")
    print(f"Monthly rows: {len(monthly)}  -> {args.out_monthly}")
    s = monthly.groupby("appid")["news_count"].sum()
    print(f"\nPer-game news total stats: mean={s.mean():.1f}, median={s.median():.0f}, "
          f"min={s.min()}, max={s.max()}")


if __name__ == "__main__":
    main()
