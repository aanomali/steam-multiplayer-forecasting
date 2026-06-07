"""Multiplayer dataset builder.

Auto-discovers appids from local history files, fetches Steam Store
metadata (with on-disk cache), keeps games whose categories include
"Multi-player", and writes clean outputs:

  data/processed/game_metadata.csv         one row per game
  data/processed/multiplayer_history.csv   one row per (appid, month)
  data/processed/metadata_cache.csv        full Steam metadata cache
"""

import os
import re
import sys
import time
import glob
import argparse
from datetime import datetime

import requests
import pandas as pd
from bs4 import BeautifulSoup

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

STEAM_API   = "https://store.steampowered.com/api/appdetails"
STEAMCHARTS = "https://steamcharts.com/app/{appid}"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-bot)"}


def fetch(url, params=None, retries=3, sleep_sec=1.5, timeout=30):
    last_err = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code == 429:
                time.sleep(5 * (i + 1))
                continue
            r.raise_for_status()
            return r
        except Exception as e:
            last_err = e
            time.sleep(sleep_sec * (i + 1))
    raise RuntimeError(f"fetch failed for {url}: {last_err}")


def fetch_metadata(appid):
    r = fetch(STEAM_API, params={"appids": appid, "cc": "us", "l": "en"})
    data = r.json() or {}
    node = data.get(str(appid)) or {}
    if not node.get("success"):
        return None
    d = node.get("data") or {}

    categories = [c.get("description", "") for c in d.get("categories") or []]
    genres = [g.get("description", "") for g in d.get("genres") or []]
    is_free = bool(d.get("is_free", False))
    price_initial = 0
    if not is_free:
        po = d.get("price_overview") or {}
        price_initial = (po.get("initial") or 0) / 100.0

    rd = d.get("release_date") or {}

    return {
        "appid": appid,
        "name": d.get("name"),
        "type": d.get("type"),
        "is_free": is_free,
        "price_initial_usd": price_initial,
        "release_date_raw": rd.get("date"),
        "coming_soon": bool(rd.get("coming_soon", False)),
        "developers": "|".join(d.get("developers") or []),
        "publishers": "|".join(d.get("publishers") or []),
        "genres": "|".join(genres),
        "categories": "|".join(categories),
        "is_multiplayer":  "Multi-player" in categories,
        "is_coop":         "Co-op" in categories,
        "is_pvp":          "PvP" in categories,
        "is_online_pvp":   "Online PvP" in categories,
        "is_online_coop":  "Online Co-op" in categories,
        "is_cross_platform_mp": "Cross-Platform Multiplayer" in categories,
        "has_mmo":         "MMO" in categories,
        "has_in_app_purchases": "In-App Purchases" in categories,
    }


def parse_steamcharts(html, appid, name):
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", class_="common-table")
    if table is None:
        return []
    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = tr.find_all("td")
        if len(cells) < 5:
            continue
        date_raw = cells[0].get_text(strip=True)
        try:
            avg = float(cells[1].get_text(strip=True).replace(",", ""))
            gain_text = cells[2].get_text(strip=True).replace(",", "").replace("−", "-")
            gain = float(gain_text) if gain_text not in ("", "-") else None
            peak = float(cells[4].get_text(strip=True).replace(",", ""))
        except ValueError:
            continue
        rows.append({
            "appid": appid,
            "game_name": name,
            "date_raw": date_raw,
            "avg_players": avg,
            "gain": gain,
            "peak_players": peak,
            "url": STEAMCHARTS.format(appid=appid),
        })
    return rows


def load_history(appid, name, hist_dir):
    """Return list of dict rows for a game, reusing local CSV if present."""
    local = os.path.join(hist_dir, f"{appid}.csv")
    if os.path.exists(local):
        df = pd.read_csv(local)
        return df.to_dict(orient="records"), "local"
    r = fetch(STEAMCHARTS.format(appid=appid))
    return parse_steamcharts(r.text, appid, name), "scraped"


MONTH_RE = re.compile(r"^([A-Za-z]+)\s+(\d{4})$")


def parse_month(s):
    if not isinstance(s, str):
        return None
    s = s.strip()
    if s == "" or s.lower().startswith("last 30"):
        return None
    m = MONTH_RE.match(s)
    if not m:
        return None
    try:
        return datetime.strptime(s, "%B %Y").date().replace(day=1)
    except ValueError:
        return None


def parse_release_date(s):
    if not isinstance(s, str) or not s.strip():
        return None
    for fmt in ("%b %d, %Y", "%d %b, %Y", "%B %d, %Y", "%b %Y", "%B %Y"):
        try:
            return datetime.strptime(s.strip(), fmt).date().replace(day=1)
        except ValueError:
            continue
    return None


def discover_appids(hist_dir):
    """Return appids that have a local history CSV."""
    out = []
    for path in glob.glob(os.path.join(hist_dir, "*.csv")):
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            out.append(int(stem))
        except ValueError:
            continue
    return sorted(out)


BOOL_COLS = [
    "is_free", "coming_soon", "is_multiplayer", "is_coop", "is_pvp",
    "is_online_pvp", "is_online_coop", "is_cross_platform_mp",
    "has_mmo", "has_in_app_purchases", "_steam_success",
]


def load_metadata_cache(path):
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().isin(["true", "1", "yes"])
    return {int(r["appid"]): r.to_dict() for _, r in df.iterrows()}


def save_metadata_cache(path, cache):
    if not cache:
        return
    df = pd.DataFrame(list(cache.values()))
    df.to_csv(path, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hist_dir", default="data/raw/histories")
    p.add_argument("--out_dir",  default="data/processed")
    p.add_argument("--min_months", type=int, default=36)
    p.add_argument("--api_sleep", type=float, default=1.3)
    p.add_argument("--limit", type=int, default=0, help="cap on appids (0 = all)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.out_dir, "metadata_cache.csv")
    cache = load_metadata_cache(cache_path)

    appids = discover_appids(args.hist_dir)
    if args.limit:
        appids = appids[: args.limit]
    print(f"Discovered {len(appids)} appids from {args.hist_dir}")
    print(f"Cache contains {len(cache)} entries — will fetch {len(appids) - sum(1 for a in appids if a in cache)} new")

    meta_rows, skipped = [], []
    for i, appid in enumerate(appids, 1):
        cached = cache.get(appid)
        if cached is None:
            try:
                m = fetch_metadata(appid)
            except Exception as e:
                print(f"  [{i:>3}/{len(appids)}] {appid:>8} META FAIL: {e}")
                skipped.append((appid, "", "meta_fail"))
                time.sleep(args.api_sleep)
                continue
            if m is None:
                m = {"appid": appid, "name": "", "type": "", "is_multiplayer": False,
                     "categories": "", "_steam_success": False}
            else:
                m["_steam_success"] = True
            cache[appid] = m
            if i % 25 == 0:
                save_metadata_cache(cache_path, cache)
            time.sleep(args.api_sleep)
        else:
            m = cached

        if not m.get("_steam_success", True):
            skipped.append((appid, m.get("name", ""), "no_steam_data"))
            continue
        if m.get("type") and m.get("type") != "game":
            skipped.append((appid, m.get("name", ""), f"type={m.get('type')}"))
            continue
        if not m.get("is_multiplayer"):
            skipped.append((appid, m.get("name", ""), "not_multiplayer"))
            continue

        meta_rows.append(m)
        if i % 50 == 0 or i == len(appids):
            print(f"  [{i:>3}/{len(appids)}] kept so far: {len(meta_rows)}, skipped: {len(skipped)}")

    save_metadata_cache(cache_path, cache)
    print(f"\nMultiplayer games found: {len(meta_rows)}")

    if not meta_rows:
        raise SystemExit("No multiplayer games passed metadata check")

    print(f"\nLoading history for {len(meta_rows)} games...")
    all_hist = []
    for m in meta_rows:
        appid, name = m["appid"], m["name"]
        try:
            rows, source = load_history(appid, name, args.hist_dir)
        except Exception as e:
            print(f"  {appid:>8} HISTORY FAIL: {e}")
            skipped.append((appid, name, "history_fail"))
            continue
        all_hist.extend(rows)
        if source == "scraped":
            time.sleep(1.0)

    hist = pd.DataFrame(all_hist)
    if hist.empty:
        raise SystemExit("No history loaded")

    hist["date"] = hist["date_raw"].apply(parse_month)
    hist = hist.dropna(subset=["date", "avg_players", "peak_players"]).copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.drop_duplicates(subset=["appid", "date"])
    hist = hist.sort_values(["appid", "date"]).reset_index(drop=True)

    counts = hist.groupby("appid")["date"].nunique()
    short = counts[counts < args.min_months]
    if len(short):
        print(f"\nDropping {len(short)} games with <{args.min_months} months of history:")
        for appid, n in short.items():
            name = hist[hist["appid"] == appid]["game_name"].iloc[0]
            print(f"  {appid:>8} {name!r} only {n} months")
        hist = hist[~hist["appid"].isin(short.index)]

    kept_ids = set(hist["appid"].unique())
    meta_df = pd.DataFrame(meta_rows)
    meta_df = meta_df[meta_df["appid"].isin(kept_ids)].copy()
    meta_df["release_date"] = meta_df["release_date_raw"].apply(parse_release_date)

    hist_out = os.path.join(args.out_dir, "multiplayer_history.csv")
    meta_out = os.path.join(args.out_dir, "game_metadata.csv")
    hist.to_csv(hist_out, index=False)
    meta_df.to_csv(meta_out, index=False)

    print("\n" + "=" * 60)
    print(f"DONE")
    print(f"  games kept:   {meta_df['appid'].nunique()}")
    print(f"  history rows: {len(hist)}")
    print(f"  date range:   {hist['date'].min().date()} -> {hist['date'].max().date()}")
    print(f"  outputs:")
    print(f"    {meta_out}")
    print(f"    {hist_out}")
    if skipped:
        print(f"\n  skipped ({len(skipped)}):")
        for appid, name, reason in skipped:
            print(f"    {appid} {name!r} -> {reason}")


if __name__ == "__main__":
    main()
