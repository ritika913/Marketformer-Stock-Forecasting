"""Download 5-minute bars (regular session) for the 527-symbol universe from Alpaca's market-data API.

Free plan: consolidated SIP feed back to 2016-01-04, except the most recent 15 minutes.
Keys are read from the environment (ALPACA_KEY_ID / ALPACA_SECRET_KEY) or ~/.config/mlsp/alpaca.env.

Requests go day by day for ~100 symbols at a time, restricted to 09:30-16:00 ET, so no pre/post-market
bars are downloaded (pages hold only ~2.5k bars, so this halves the request count).
Output: one parquet per month in data/raw/alpaca_5m/ (resumable: finished months are skipped,
the current month is refetched).

  python src/alpaca_fetch.py                    # 2016 -> now (~4 h on the free plan)
  python src/alpaca_fetch.py --since 2026-09-01 # refresh recent months only
  python src/alpaca_fetch.py --extra            # intraday macro proxies (VIXY, UUP, USO) -> alpaca_5m_extra/
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

OUT = C.RAW / "alpaca_5m"
BASE = "https://data.alpaca.markets/v2/stocks/bars"
FIRST_DAY = "2016-01-04"
REQ_PER_MIN = 190            # free plan allows 200/min
CHUNK = 100                  # symbols per request
ET = "America/New_York"
EXTRA = ["VIXY", "UUP", "USO"]   # volatility, dollar, oil proxies (Alpaca has no futures/VIX intraday)


def keys():
    kid, sec = os.environ.get("ALPACA_KEY_ID"), os.environ.get("ALPACA_SECRET_KEY")
    if not (kid and sec):
        f = Path.home() / ".config" / "mlsp" / "alpaca.env"
        if f.exists():
            env = dict(l.strip().split("=", 1) for l in f.read_text().splitlines() if "=" in l)
            kid, sec = env.get("ALPACA_KEY_ID"), env.get("ALPACA_SECRET_KEY")
    if not (kid and sec):
        sys.exit("Alpaca keys not found: set ALPACA_KEY_ID / ALPACA_SECRET_KEY or create ~/.config/mlsp/alpaca.env")
    return {"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec}


class RateLimiter:
    def __init__(self, per_min):
        self.gap, self.lock, self.next = 60.0 / per_min, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


def get(params, hdr, rl):
    """GET with retries: ~15 min of patience for network blips / 5xx before giving up on this request."""
    url = BASE + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(12):
        rl.wait()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code == 429:
                time.sleep(int(e.headers.get("Retry-After", 15)))
                continue
            if e.code in (400, 401, 403, 404, 422):
                raise RuntimeError(f"Alpaca {e.code}: {e.read().decode()[:300]}")
        except Exception as e:  # network errors, timeouts, bad JSON
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(120, 5 * 2 ** attempt))
    raise RuntimeError(f"Alpaca request kept failing ({last})")


def fetch_day(day, symbols, hdr, rl, end_cap, feed="sip", start_cap=None):
    """All regular-session 5-min bars for one trading day (optionally only after start_cap)."""
    o = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(hours=9, minutes=30)
    start = o.tz_convert("UTC")
    end = min(start + pd.Timedelta(hours=6, minutes=30), end_cap)
    if start_cap is not None:
        start = max(start, start_cap)
    if end <= start:
        return []
    rows = []
    for i in range(0, len(symbols), CHUNK):
        chunk = symbols[i:i + CHUNK]
        params = dict(symbols=",".join(s.replace("-", ".") for s in chunk), timeframe="5Min",
                      start=start.strftime("%Y-%m-%dT%H:%M:%SZ"), end=end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                      adjustment="all", feed=feed, limit=10000)
        while True:
            d = get(params, hdr, rl)
            for sym, bars in (d.get("bars") or {}).items():
                s = sym.replace(".", "-")
                rows += [(s, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"], b.get("vw", np.nan), b.get("n", 0))
                         for b in bars]
            tok = d.get("next_page_token")
            if not tok:
                break
            params["page_token"] = tok
    return rows


def trading_days(since):
    """US trading days from the daily panel, plus weekdays after it (non-trading days just return no bars)."""
    d = pd.DatetimeIndex(pd.to_datetime(np.load(C.DATA / "panel.npz")["dates"]))
    extra = pd.bdate_range(d[-1] + pd.Timedelta(days=1), pd.Timestamp.now(tz=ET).tz_localize(None).normalize())
    days = d.append(extra)
    return days[days >= pd.Timestamp(since)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=FIRST_DAY)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--extra", action="store_true", help="fetch the intraday macro proxy ETFs instead")
    args = ap.parse_args()
    global OUT
    if args.extra:
        OUT = C.RAW / "alpaca_5m_extra"
    OUT.mkdir(parents=True, exist_ok=True)
    hdr, rl = keys(), RateLimiter(REQ_PER_MIN)
    symbols = EXTRA if args.extra else list(np.load(C.DATA / "panel.npz")["symbols"])
    end_cap = pd.Timestamp(datetime.now(timezone.utc) - timedelta(minutes=16))   # SIP: >15 min old on free plan
    days = trading_days(args.since)
    months = sorted(set(days.strftime("%Y-%m")))
    this_month = pd.Timestamp.now(tz=ET).strftime("%Y-%m")
    todo = [m for m in months if m == this_month or not (OUT / f"{m}.parquet").exists()
            or m >= pd.Timestamp(args.since).strftime("%Y-%m") and args.since != FIRST_DAY]
    print(f"{len(todo)} month(s) to fetch, {len(symbols)} symbols, SIP 5-min bars up to {end_cap}", flush=True)
    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        for k, m in enumerate(todo, 1):
            mdays = [d for d in days if d.strftime("%Y-%m") == m]
            try:
                rows = [r for day_rows in ex.map(lambda d: fetch_day(d, symbols, hdr, rl, end_cap), mdays)
                        for r in day_rows]
            except Exception as e:   # leave the month unwritten; the next run fills it in
                failed.append(m)
                print(f"[{k}/{len(todo)}] {m}: FAILED ({e}); will be retried on the next run", flush=True)
                continue
            df = pd.DataFrame(rows, columns=["symbol", "ts", "open", "high", "low", "close", "volume", "vwap",
                                             "trades"])
            df["ts"] = pd.to_datetime(df.ts, utc=True)
            for c in ["open", "high", "low", "close", "vwap"]:
                df[c] = df[c].astype(np.float32)
            df["trades"] = df.trades.astype(np.int32)
            tmp = OUT / f"{m}.tmp"
            df.to_parquet(tmp, index=False)
            os.replace(tmp, OUT / f"{m}.parquet")
            el = time.time() - t0
            print(f"[{k}/{len(todo)}] {m}: {len(df):,} bars, {df.symbol.nunique()} symbols | {el / 60:.0f} min, "
                  f"ETA {el / k * (len(todo) - k) / 60:.0f} min", flush=True)
    if failed:
        print(f"{len(failed)} month(s) failed: {' '.join(failed)}. Rerun to fill them in.", flush=True)
        sys.exit(1)
    print("all months complete", flush=True)

if __name__ == "__main__":
    main()
