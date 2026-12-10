"""Intraday dataset: 1-hour (~3 years) and 5-minute (~60 days) bars for the 527-symbol universe.

Steps
  1. download the HF intraday CSVs (+ macro intraday parquet) and the newest bars from Yahoo,
     merge them (rescaling old bars if a split happened in between, like the fetcher does)
  2. align everything to a regular-session grid  [day, slot, symbol]  in New York time
  3. per-bar features (all scale-free: returns in units of the stock's daily volatility)
  4. targets at every decision time (= end of a bar):
       returns to +15m, +30m, +1h, +2h and to the close (never across the overnight gap)
       highest high / lowest low over the next hour, and in which 5-minute bucket they occur
  5. daily context per stock = the daily model's inputs as of the previous close (leak-free)

Writes data/intraday_1h.npz and data/intraday_5m.npz.
"""
import argparse
import io
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

RAW = C.RAW / "intraday"
HF_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
MACRO_PQ = "https://huggingface.co/datasets/yadavsaurabh/macro-markets/resolve/refs%2Fconvert%2Fparquet/{iv}/train/0000.parquet"
MACRO_INTRA = ["ES=F", "NQ=F", "^VIX", "^TNX", "DX-Y.NYB", "CL=F", "GC=F", "BTC-USD"]

HORIZON_NAMES = ["15m", "30m", "1h", "2h", "close"]
HORIZON_MIN = [15, 30, 60, 120, None]
RES = {
    #        bar minutes, slots/day, lookback bars, patch, recent single-bar tokens, bars in "next hour"
    "5m": dict(minutes=5, slots=78, L=156, P=6, R=6, W=12),
    "1h": dict(minutes=60, slots=7, L=71, P=2, R=3, W=1),
}
BAR_FEATS = ["r_bar", "body", "range", "clv", "vol_rel", "day_ret", "dist_hi", "dist_lo", "dist_vwap",
             "gap", "cumvol_rel", "tod", "first_bar", "present"]
SPLIT_DAYS = dict(test=12, val=12)   # 5m: last 12 days test, previous 12 val, rest train
TIME_BUCKETS = 12


# ---------------------------------------------------------------- download / merge
def _get(url, dst, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                dst.write_bytes(r.read())
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            time.sleep(2 * (k + 1))
        except Exception:
            time.sleep(2 * (k + 1))
    return False


def download_hf(symbols, intervals=("1h", "5m")):
    jobs = []
    for iv in intervals:
        (RAW / iv).mkdir(parents=True, exist_ok=True)
        for s in symbols:
            dst = RAW / iv / f"{s}.csv"
            if not dst.exists():
                folder = "prices" if s[0].upper() < "L" else "prices_1"
                jobs.append((HF_URL.format(repo=C.HF_US, path=f"{folder}/{iv}/{s}.csv"), dst))
    if jobs:
        print(f"downloading {len(jobs)} intraday files from the Hub...", flush=True)
        with ThreadPoolExecutor(16) as ex:
            ok = list(ex.map(lambda j: _get(*j), jobs))
        print(f"  {sum(ok)} ok, {len(ok) - sum(ok)} missing", flush=True)
    for iv in intervals:
        dst = RAW / f"macro_{iv}.parquet"
        if not dst.exists():
            df = duckdb.sql(f"SELECT * FROM read_parquet('{MACRO_PQ.format(iv=iv)}') WHERE symbol IN "
                            f"({','.join(repr(s) for s in MACRO_INTRA)})").df()
            df.to_parquet(dst)


def download_yahoo(symbols, iv, period="60d"):
    """Newest intraday bars from Yahoo, long format (symbol, ts, OHLCV)."""
    import yfinance as yf
    frames = []
    for i in range(0, len(symbols), 100):
        batch = list(symbols[i:i + 100])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = yf.download(batch, period=period, interval=iv, auto_adjust=False, prepost=False,
                             group_by="column", threads=True, progress=False)
        if df.empty:
            continue
        df = df[["Open", "High", "Low", "Close", "Volume"]].stack(level=1, future_stack=True).reset_index()
        df = df.rename(columns={df.columns[0]: "ts", df.columns[1]: "symbol"})
        frames.append(df.dropna(subset=["Close"]))
    out = pd.concat(frames, ignore_index=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.tz_convert("America/New_York")
    return out


def load_hf(symbols, iv):
    frames = []
    for s in symbols:
        f = RAW / iv / f"{s}.csv"
        if f.exists():
            d = pd.read_csv(f, usecols=["datetime", "Open", "High", "Low", "Close", "Volume"])
            d["symbol"] = s
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df.pop("datetime"), utc=True).dt.tz_convert("America/New_York")
    return df


def merge(hf, yh):
    """Union of HF and Yahoo bars per symbol; rescale HF bars if a split happened in between."""
    out = []
    yh_g = dict(tuple(yh.groupby("symbol"))) if len(yh) else {}
    for s, a in hf.groupby("symbol"):
        b = yh_g.pop(s, None)
        if b is not None and len(b):
            ov = a.merge(b, on="ts", suffixes=("", "_y"))
            if len(ov) > 5:
                ratio = np.median(ov.Close / ov.Close_y)
                if abs(ratio - 1) > 0.05:          # split / consolidation after the HF snapshot
                    a = a.copy()
                    a[["Open", "High", "Low", "Close"]] /= ratio
                    a["Volume"] *= ratio
            a = pd.concat([a, b[~b.ts.isin(a.ts)]])
        out.append(a)
    out += list(yh_g.values())
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- grid
def to_grid(df, symbols, days, minutes, slots):
    """Long bars -> dense arrays [D, S, N] for O, H, L, C, V (NaN where no bar)."""
    D, S, N = len(days), slots, len(symbols)
    ts = df.ts
    mins = (ts.dt.hour * 60 + ts.dt.minute) - (9 * 60 + 30)
    slot = (mins // minutes).to_numpy()
    day = pd.DatetimeIndex(ts.dt.tz_localize(None).dt.normalize())
    di = days.get_indexer(day)
    si = pd.Index(symbols).get_indexer(df.symbol)
    ok = (slot >= 0) & (slot < S) & (di >= 0) & (si >= 0) & (mins.to_numpy() >= 0)
    out = {}
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        a = np.full((D, S, N), np.nan, np.float32)
        a[di[ok], slot[ok], si[ok]] = df[col].to_numpy(np.float32)[ok]
        out[col] = a
    return out


def macro_grid(mdf, days, minutes, slots):
    """Macro closes as of each stock-bar end time (asof join, any timezone/bar alignment)."""
    D, S = len(days), slots
    end_min = np.minimum(np.tile(np.arange(S), D) * minutes + 9 * 60 + 30 + minutes, 16 * 60)  # bar end <= 16:00
    ends = (pd.DatetimeIndex(np.repeat(days.values, S)).tz_localize("America/New_York")
            + pd.to_timedelta(end_min, unit="m"))
    grid = pd.DataFrame({"end": ends})
    out = np.full((D * S, len(MACRO_INTRA)), np.nan, np.float32)
    for j, s in enumerate(MACRO_INTRA):
        m = mdf[mdf.symbol == s].sort_values("ts")
        if m.empty:
            continue
        m = pd.DataFrame({"end": m.ts + pd.Timedelta(minutes=minutes), "v": m.Close.to_numpy(np.float32)})
        j_ = pd.merge_asof(grid, m.sort_values("end"), on="end", direction="backward",
                           tolerance=pd.Timedelta(hours=4))
        out[:, j] = j_.v.to_numpy()
    return out.reshape(D, S, -1)


# ---------------------------------------------------------------- features / targets
def nan_med_prev(x, k=10):
    """Median over the previous k days (same slot), per [D, S, N]."""
    out = np.full_like(x, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for d in range(1, x.shape[0]):
            out[d] = np.nanmedian(x[max(0, d - k):d], 0)
    return out


def bar_features(g, sig_d, minutes):
    O, H, L, Cl, V = g["Open"], g["High"], g["Low"], g["Close"], g["Volume"]
    D, S, N = Cl.shape
    sb = sig_d[:, None, :] * np.sqrt(minutes / 390)                 # bar-level vol
    sd = sig_d[:, None, :]
    flat = pd.DataFrame(Cl.reshape(D * S, N)).ffill()
    cprev = flat.shift(1).to_numpy().reshape(D, S, N)
    present = np.isfinite(Cl)
    first = present & (np.cumsum(present, 1) == 1)
    o_day = np.where(first, O, np.nan)
    o_day = np.nanmax(o_day, 1, keepdims=True)                      # one value per day
    prev_close = np.where(first, cprev, np.nan)
    prev_close = np.nanmax(prev_close, 1, keepdims=True)
    runH = np.fmax.accumulate(np.where(present, H, np.nan), 1)
    runL = np.fmin.accumulate(np.where(present, L, np.nan), 1)
    typ = (H + L + Cl) / 3
    cv = np.nancumsum(np.where(present, V, 0), 1)
    vwap = np.nancumsum(np.where(present, typ * V, 0), 1) / np.where(cv > 0, cv, np.nan)
    logV = np.log1p(np.where(present, V, np.nan))
    logcv = np.log1p(np.where(present, cv, np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        f = {
            "r_bar": np.log(Cl / cprev) / sb,
            "body": np.log(Cl / O) / sb,
            "range": np.log(H / L) / sb,
            "clv": np.where(H > L, (Cl - L) / (H - L) - 0.5, 0),
            "vol_rel": logV - nan_med_prev(logV),
            "day_ret": np.log(Cl / o_day) / sd,
            "dist_hi": np.log(Cl / runH) / sd,
            "dist_lo": np.log(Cl / runL) / sd,
            "dist_vwap": np.log(Cl / vwap) / sd,
            "gap": np.broadcast_to(np.log(o_day / prev_close) / sd, Cl.shape),
            "cumvol_rel": logcv - nan_med_prev(logcv),
            "tod": np.broadcast_to(((np.arange(S) + 1) * minutes / 390)[None, :, None], Cl.shape),
            "first_bar": first.astype(np.float32),
            "present": present.astype(np.float32),
        }
    Fb = np.stack([np.where(present, np.nan_to_num(np.clip(f[k], -12, 12)), 0) for k in BAR_FEATS], -1)
    return Fb.astype(np.float32)


def targets(g, sig_d, minutes, W):
    """Vol-scaled forward returns [D,S,N,5], next-hour hi/lo [D,S,N,2], timing buckets [D,S,N,2]."""
    H, L, Cl = g["High"], g["Low"], g["Close"]
    D, S, N = Cl.shape
    sd = sig_d[:, None, :]
    present = np.isfinite(Cl)
    last = np.where(present.any(1), S - 1 - np.argmax(present[:, ::-1], 1), -1)    # [D, N]
    fwd = np.full((D, S, N, 5), np.nan, np.float32)
    raw = np.full((D, S, N, 5), np.nan, np.float32)
    s_idx = np.arange(S)[None, :, None]
    for j, hm in enumerate(HORIZON_MIN):
        if hm is None:
            end = np.broadcast_to(last[:, None, :], Cl.shape)
            k = end - s_idx
        else:
            if hm % minutes:
                continue
            k = np.full(Cl.shape, hm // minutes)
            end = s_idx + k
        valid = present & (k > 0) & (end <= last[:, None, :]) & (end < S)
        if minutes == 60 and hm is not None:
            valid &= end < S - 1           # 15:30 bar is only 30 min long: keep it for "close" only
        e = np.clip(end, 0, S - 1)
        ce = np.take_along_axis(Cl, e, 1)
        r = np.log(ce / Cl)
        raw[..., j] = np.where(valid, r, np.nan)
        fwd[..., j] = np.where(valid, r / (sd * np.sqrt(np.maximum(k, 1) * minutes / 390)), np.nan)
    exc = np.full((D, S, N, 2), np.nan, np.float32)
    exc_raw = np.full((D, S, N, 2), np.nan, np.float32)
    timing = np.full((D, S, N, 2), -1, np.int8)
    win_ok = present & (s_idx + W <= last[:, None, :])
    if minutes == 60:
        win_ok &= (s_idx + W) < S - 1
    Hs = np.stack([np.roll(H, -k, 1) for k in range(1, W + 1)], -1)     # [D,S,N,W]
    Ls = np.stack([np.roll(L, -k, 1) for k in range(1, W + 1)], -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hi, lo = np.log(np.nanmax(Hs, -1) / Cl), np.log(np.nanmin(Ls, -1) / Cl)
    scale = sd * np.sqrt(W * minutes / 390)
    exc_raw[..., 0], exc_raw[..., 1] = np.where(win_ok, hi, np.nan), np.where(win_ok, lo, np.nan)
    exc[..., 0], exc[..., 1] = exc_raw[..., 0] / scale, exc_raw[..., 1] / scale
    if W == TIME_BUCKETS:
        th = np.argmax(np.nan_to_num(Hs, nan=-np.inf), -1)
        tl = np.argmin(np.nan_to_num(Ls, nan=np.inf), -1)
        timing[..., 0] = np.where(win_ok, th, -1)
        timing[..., 1] = np.where(win_ok, tl, -1)
    return fwd, raw, exc, exc_raw, timing


def market_features(g, mac, sig_ref, minutes, days):
    """[D, S, Fm]: macro bar returns, VIX level, cross-sectional breadth, calendar."""
    D, S, _ = mac.shape
    flat = pd.DataFrame(mac.reshape(D * S, -1)).ffill(limit=12 * 60 // minutes)
    lv = np.log(flat.where(flat > 0))
    r = lv.diff()
    r = r / r.rolling(2000 // (minutes // 5 or 1), min_periods=50).std()
    feats = [r.to_numpy().reshape(D, S, -1)]
    vix = lv.iloc[:, MACRO_INTRA.index("^VIX")]
    feats.append(((vix - vix.rolling(20 * S, min_periods=S).mean()) / 0.1).to_numpy().reshape(D, S, 1))
    rb = np.log(g["Close"] / pd.DataFrame(g["Close"].reshape(D * S, -1)).ffill().shift(1).to_numpy().reshape(
        g["Close"].shape)) / (sig_ref[:, None, :] * np.sqrt(minutes / 390))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats.append(np.nanmean(np.clip(rb, -12, 12), -1, keepdims=True))
        feats.append(np.nanmean(rb > 0, -1, keepdims=True) - 0.5)
        feats.append(np.nanstd(np.clip(rb, -12, 12), -1, keepdims=True))
    dow = pd.DatetimeIndex(days).dayofweek.to_numpy()
    feats.append(np.broadcast_to((dow[:, None, None] == np.arange(5)).astype(np.float32), (D, S, 5)))
    feats.append(np.broadcast_to(((np.arange(S) + 1) * minutes / 390)[None, :, None], (D, S, 1)))
    M = np.concatenate([np.asarray(f, np.float32) for f in feats], -1)
    return np.nan_to_num(np.clip(M, -12, 12)).astype(np.float32)


# ---------------------------------------------------------------- daily context
_EXT = None


def daily_context(days, symbols):
    """Daily features as of the previous close for every intraday day -> X [D,N,F], A, M, vol."""
    global _EXT
    from src.live import extended_daily
    if _EXT is None:
        _EXT = extended_daily()
    ext = _EXT
    f = np.load(C.DATA / "features.npz")
    a = np.load(C.DATA / "analogs.npz")
    ddates = pd.DatetimeIndex(pd.to_datetime(f["dates"]))
    X, A, M, vol = f["X"], a["A"], f["M"], f["vol"]
    if len(ext["dates"]):
        ddates = ddates.append(pd.DatetimeIndex(ext["dates"]))
        X = np.concatenate([X, ext["X"]]); A = np.concatenate([A, ext["A"].astype(np.float16)])
        M = np.concatenate([M, ext["M"]]); vol = np.concatenate([vol, ext["vol"]])
    prev = ddates.searchsorted(pd.DatetimeIndex(days)) - 1                 # last close strictly before
    assert (prev >= 0).all()
    ctx = np.concatenate([X[prev].astype(np.float32), A[prev].astype(np.float32)], -1)
    sig = np.nan_to_num(vol[prev], nan=0.02).clip(0.004, 0.2).astype(np.float32)
    return ctx.astype(np.float16), M[prev].astype(np.float32), sig, ddates[prev]


# ---------------------------------------------------------------- build
def build(iv, symbols, yahoo=True):
    cfg = RES[iv]
    hf = load_hf(symbols, iv)
    mac = pd.read_parquet(RAW / f"macro_{iv}.parquet")
    mac["ts"] = pd.to_datetime(mac["datetime"], utc=True).dt.tz_convert("America/New_York")
    if yahoo:
        print(f"[{iv}] fetching newest bars from Yahoo...", flush=True)
        yh = download_yahoo(symbols, iv)
        ym = download_yahoo(MACRO_INTRA, iv)
        hf = merge(hf, yh)
        mac = pd.concat([mac[["symbol", "ts", "Close"]], ym[["symbol", "ts", "Close"]]]).drop_duplicates(
            ["symbol", "ts"], keep="last")
    spy = hf[hf.symbol == "SPY"].ts
    days = pd.DatetimeIndex(sorted(set(spy.dt.tz_localize(None).dt.normalize())))
    print(f"[{iv}] {len(days)} sessions {days[0].date()} .. {days[-1].date()}, {hf.symbol.nunique()} symbols",
          flush=True)
    g = to_grid(hf, symbols, days, cfg["minutes"], cfg["slots"])
    ctx, dM, sig, prevd = daily_context(days, symbols)
    Fb = bar_features(g, sig, cfg["minutes"])
    fwd, raw, exc, exc_raw, timing = targets(g, sig, cfg["minutes"], cfg["W"])
    macg = macro_grid(mac, days, cfg["minutes"], cfg["slots"])
    Mk = market_features(g, macg, sig, cfg["minutes"], days)
    np.savez(C.DATA / f"intraday_{iv}.npz", days=np.array(days.strftime("%Y-%m-%d"), dtype="U10"), symbols=np.array(symbols),
             Fb=Fb.astype(np.float16), Mk=Mk, ctx=ctx, dM=dM, sig=sig, close=g["Close"], high=g["High"],
             low=g["Low"], fwd=fwd, raw=raw, exc=exc, exc_raw=exc_raw, timing=timing,
             bar_feats=np.array(BAR_FEATS), horizons=np.array(HORIZON_NAMES))
    cover = np.isfinite(g["Close"]).mean()
    print(f"[{iv}] grid {g['Close'].shape}, bar coverage {cover:.1%}, targets: "
          + ", ".join(f"{h} {np.isfinite(fwd[..., j]).mean():.0%}" for j, h in enumerate(HORIZON_NAMES)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-yahoo", action="store_true")
    ap.add_argument("--only", choices=list(RES), default=None)
    args = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    symbols = list(np.load(C.DATA / "panel.npz")["symbols"])
    download_hf(symbols)
    for iv in ([args.only] if args.only else ["1h", "5m"]):
        build(iv, symbols, yahoo=not args.no_yahoo)


if __name__ == "__main__":
    main()
