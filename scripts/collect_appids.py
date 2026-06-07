import re
import time
import argparse
import requests
import pandas as pd
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0"}
APP_RE = re.compile(r"/app/(\d+)")

def fetch(url, timeout=30, retries=3, sleep_sec=1.0):
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception:
            if i == retries - 1:
                raise
            time.sleep((i + 1) * sleep_sec)

def parse_appids(html):
    soup = BeautifulSoup(html, "lxml")
    ids = set()
    for a in soup.select("a[href]"):
        m = APP_RE.search(a.get("href", ""))
        if m:
            ids.add(int(m.group(1)))
    return ids

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pages", type=int, default=50)
    p.add_argument("--out", default="data/raw/appids.csv")
    a = p.parse_args()

    all_ids = set()
    for i in range(1, a.pages + 1):
        url = f"https://steamcharts.com/top/p.{i}"
        print(url)
        all_ids.update(parse_appids(fetch(url)))
        time.sleep(1)

    pd.DataFrame({"appid": sorted(all_ids)}).to_csv(a.out, index=False)
    print("saved", len(all_ids), "to", a.out)

if __name__ == "__main__":
    main()
