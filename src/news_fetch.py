"""Download Alpaca (Benzinga) news for the 527-symbol universe, 2016 -> now.

The API filters on `updated_at`, so an article can show up in a later month than it was written in.
We keep every article once (by id) and only ever use `created_at` downstream, so nothing is seen early.
Output: data/raw/alpaca_news/YYYY-MM.parquet (id, created_at, updated_at, headline, summary, symbols, author)

  python src/news_fetch.py                     # full history (~1-1.5 h), resumable by month
  python src/news_fetch.py --since 2026-10-01  # refresh recent months
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.alpaca_fetch import REQ_PER_MIN, RateLimiter, keys

OUT = C.RAW / "alpaca_news"
URL = "https://data.alpaca.markets/v1beta1/news"
ET = "America/New_York"


def get(params, hdr, rl):
    url = URL + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(12):
        rl.wait()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=60) as r:
                return json.loads(r.read(), strict=False)      # headlines can contain control chars
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code == 429:
                time.sleep(int(e.headers.get("Retry-After", 15)))
                continue
            if e.code in (400, 401, 403, 404, 422):
                raise RuntimeError(f"Alpaca news {e.code}: {e.read().decode()[:300]}")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(120, 5 * 2 ** attempt))
    raise RuntimeError(f"news request kept failing ({last})")


def fetch_range(start, end, symbols, hdr, rl):
    """All articles (any of `symbols`) with updated_at in [start, end)."""
    rows = []
    sym = ",".join(s.replace("-", ".") for s in symbols)
    params = dict(symbols=sym, start=start.strftime("%Y-%m-%dT%H:%M:%SZ"), end=end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  limit=50, sort="asc", include_content="false")
    while True:
        d = get(params, hdr, rl)
        for a in d.get("news", []):
            rows.append((a["id"], a["created_at"], a["updated_at"], a.get("headline") or "", a.get("summary") or "",
                         [s.replace(".", "-") for s in a.get("symbols", [])], a.get("author") or ""))
        tok = d.get("next_page_token")
        if not tok:
            return rows
        params["page_token"] = tok


def fetch_month(m, symbols, hdr, rl):
    start = pd.Timestamp(m + "-01", tz="UTC")
    end = min(start + pd.offsets.MonthBegin(1), pd.Timestamp.now(tz="UTC"))
    # split the month into ~weekly windows so pages can be fetched in parallel
    edges = list(pd.date_range(start, end, freq="7D")) + [end]
    edges = sorted(set(edges))
    with ThreadPoolExecutor(4) as ex:
        parts = ex.map(lambda ab: fetch_range(ab[0], ab[1], symbols, hdr, rl), zip(edges[:-1], edges[1:]))
        rows = [r for p in parts for r in p]
    df = pd.DataFrame(rows, columns=["id", "created_at", "updated_at", "headline", "summary", "symbols", "author"])
    df["created_at"] = pd.to_datetime(df.created_at, utc=True)
    df["updated_at"] = pd.to_datetime(df.updated_at, utc=True)
    return df.drop_duplicates("id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2016-01-01")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    hdr, rl = keys(), RateLimiter(REQ_PER_MIN)
    symbols = [str(s) for s in np.load(C.DATA / "panel.npz")["symbols"]]
    months = sorted(set(pd.date_range(args.since, pd.Timestamp.now(), freq="D").strftime("%Y-%m")))
    this = pd.Timestamp.now().strftime("%Y-%m")
    todo = [m for m in months if m == this or not (OUT / f"{m}.parquet").exists() or args.since != "2016-01-01"]
    print(f"{len(todo)} month(s) of news to fetch for {len(symbols)} symbols", flush=True)
    t0, failed = time.time(), []
    with ThreadPoolExecutor(3) as ex:
        futs = {m: ex.submit(fetch_month, m, symbols, hdr, rl) for m in todo}
        for k, m in enumerate(todo, 1):
            try:
                df = futs[m].result()
            except Exception as e:
                failed.append(m); print(f"[{k}/{len(todo)}] {m}: FAILED ({e})", flush=True); continue
            tmp = OUT / f"{m}.tmp"
            df.to_parquet(tmp, index=False)
            os.replace(tmp, OUT / f"{m}.parquet")
            el = time.time() - t0
            print(f"[{k}/{len(todo)}] {m}: {len(df):,} articles | {el / 60:.0f} min, ETA {el / k * (len(todo) - k) / 60:.0f} min",
                  flush=True)
    if failed:
        print(f"{len(failed)} month(s) failed: {' '.join(failed)}. Rerun to fill them in."); sys.exit(1)
    print("all news months complete")


if __name__ == "__main__":
    main()
