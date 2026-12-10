"""Live inputs for prediction: fresh Yahoo bars spliced onto the HF dataset history.

The model was trained on the HF snapshot. Here we download the last few months of daily bars
for the same symbols (same yfinance call the dataset fetcher uses: auto_adjust=False), append
the days the snapshot doesn't have yet, and recompute features over a recent window with the
*frozen* training normalisation, so live inputs are distributed exactly like training inputs.

Splicing: Yahoo re-bases "Adj Close" whenever a dividend or split happens, so fresh adjusted
prices are rescaled to match the snapshot on the last shared day. Returns are continuous across
the seam; raw prices only enter as ratios (dollar volume, OHLC adjustment factor).
"""
import datetime as dt
import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import subprocess

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src import analogs as AN
from src import features as FE

ET = ZoneInfo("America/New_York")
FIELDS = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "adj": "Adj Close",
          "volume": "Volume", "div": "Dividends", "split": "Stock Splits"}
CACHE = C.DATA / "live_cache"


def market_state(now=None):
    now = now or dt.datetime.now(ET)
    open_t, close_t = now.replace(hour=9, minute=30, second=0), now.replace(hour=16, minute=0, second=0)
    if now.weekday() >= 5 or now < open_t:
        return "closed", 0.0
    if now >= close_t + dt.timedelta(minutes=20):   # give Yahoo time to finalise the daily bar
        return "closed", 1.0
    return "open", min(1.0, max(0.02, (now - open_t) / (close_t - open_t)))


def download(symbols, start):
    import yfinance as yf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = yf.download(list(symbols), start=start, interval="1d", auto_adjust=False, actions=True,
                         group_by="column", threads=True, progress=False)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    return df


def splice(p, intraday, now=None):
    """Append fresh trading days to the stored panel. Returns (ext panel dict, dates, info)."""
    symbols = list(p["symbols"])
    stored = pd.DatetimeIndex(pd.to_datetime(p["dates"]))
    T, N = p["adj"].shape
    print(f"downloading {len(symbols)} symbols + {len(p['macro_names'])} macro series from Yahoo...", flush=True)
    start = stored[-60].strftime("%Y-%m-%d")   # overlap with the snapshot to anchor + cross-check
    fresh = download(symbols, start)
    fresh_m = download(list(p["macro_names"]), start)

    spy = fresh["Close"]["SPY"].dropna()
    new_dates = spy.index[spy.index > stored[-1]]
    now = now or dt.datetime.now(ET)
    state, frac = market_state(now)
    today = pd.Timestamp(now.date())
    provisional = False
    if state == "open" and len(new_dates) and new_dates[-1] == today:
        if intraday:
            provisional = True
        else:
            new_dates = new_dates[:-1]
    n_new = len(new_dates)
    info = dict(snapshot_end=stored[-1].date(), new_days=[d.date() for d in new_dates],
                provisional=provisional, session_frac=frac, missing=[], mismatched=[])

    ext = {k: p[k] for k in ("symbols", "is_target", "macro_names", "macro_kinds")}
    for key, col in FIELDS.items():
        new = np.full((n_new, N), np.nan, np.float32)
        if n_new:
            new = fresh[col].reindex(index=new_dates, columns=symbols).to_numpy(np.float32)
        ext[key] = new
    # re-base adjusted prices onto the snapshot's scale at the last shared day
    fadj = fresh["Adj Close"].reindex(columns=symbols)
    sadj = pd.DataFrame(p["adj"][-60:], index=stored[-60:], columns=symbols)
    shared = fadj.index.intersection(sadj.index)
    for j, s in enumerate(symbols):
        both = (fadj.loc[shared, s] > 0) & (sadj.loc[shared, s] > 0)
        if not both.any():
            info["missing"].append(s)
            ext["adj"][:, j] = np.nan
            continue
        d0 = both[both].index[-1]
        ext["adj"][:, j] *= sadj.at[d0, s] / fadj.at[d0, s]
        # data-quality check: daily returns on the shared days should agree
        sh = both[both].index
        if len(sh) > 2:
            diff = np.abs(np.diff(np.log(fadj.loc[sh, s].to_numpy())) - np.diff(np.log(sadj.loc[sh, s].to_numpy())))
            if diff.max() > 0.01:
                info["mismatched"].append(f"{s} ({diff.max():.1%})")
    # one-day moves > 40% in the new bars: usually an unadjusted spin-off / corporate action
    # (Yahoo doesn't adjust for spin-offs), occasionally real news. Either way, flag it.
    prev = p["adj"][-1]
    seq = np.vstack([prev[None], ext["adj"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = np.abs(np.diff(np.log(seq), axis=0)) > np.log(1.4)
    info["jumps"] = sorted({symbols[j] for _, j in zip(*np.nonzero(jump))})
    if provisional:   # extrapolate today's partial volume to a full session
        ext["volume"][-1] /= frac
    for k in ("div", "split"):
        ext[k] = np.nan_to_num(ext[k])

    # macro: same alignment + lag rules as the dataset build
    ext_dates = stored.append(new_dates)
    mac = np.full((n_new, len(p["macro_names"])), np.nan, np.float32)
    for j, (nm, kind) in enumerate(zip(p["macro_names"], p["macro_kinds"])):
        lag = C.MACRO[str(nm)][1]
        if nm not in fresh_m["Close"]:
            continue
        s = fresh_m["Close"][nm].dropna()
        s = s[s > 0] if kind == "ret" else s
        s = s.groupby(level=0).last()
        s.index = s.index + pd.Timedelta(days=lag)
        s = s.reindex(s.index.union(ext_dates)).ffill(limit=5)
        mac[:, j] = s.reindex(new_dates).to_numpy(np.float32)
    ext["macro"] = mac
    # trends: weekly series can't be fetched quickly (Google rate limits); carry the snapshot's
    # last value forward under the same 21-day staleness limit the dataset build used
    tr = p["trends"]
    last = np.where(np.isfinite(tr).any(0), T - 1 - np.argmax(np.isfinite(tr[::-1]), 0), -10**6)
    newtr = np.full((n_new, N), np.nan, np.float32)
    for k in range(n_new):
        ok = (T + k - last) <= 21
        newtr[k, ok] = tr[last[ok], np.nonzero(ok)[0]]
    ext["trends"] = newtr
    trended = np.asarray(p["is_trended"])
    info["trends_stale"] = bool(n_new and (~np.isfinite(newtr[-1, trended])).mean() > 0.5)
    return ext, new_dates, info


def analog_db():
    """Analog DB with every historical path whose outcome is known. Cached on disk."""
    import faiss
    CACHE.mkdir(exist_ok=True)
    idx_f, arr_f = CACHE / "analog.faiss", CACHE / "analog_db.npz"
    src_mtime = (C.DATA / "features.npz").stat().st_mtime
    if idx_f.exists() and arr_f.exists() and idx_f.stat().st_mtime > src_mtime:
        a = np.load(arr_f)
        return faiss.read_index(str(idx_f)), a["db_y"], a["db_n"]
    print("building analog index (one-off, ~30 s)...", flush=True)
    db = AN.AnalogDB()
    db.add_until(10 ** 9)
    faiss.write_index(db.index, str(idx_f))
    np.savez(arr_f, db_y=db.db_y, db_n=db.db_n)
    return db.index, db.db_y, db.db_n


def analog_query(path_rows, n):
    """Standardised analog features for query paths. Runs in a subprocess (see analogs.py import note)."""
    CACHE.mkdir(exist_ok=True)
    io = CACHE / "query.npz"
    np.savez(io, paths=path_rows, n=n)
    subprocess.run([sys.executable, "-W", "ignore", "-m", "src.live", "--analog-query", str(io)],
                   cwd=C.ROOT, check=True)
    return np.load(io)["A"]


def _analog_query_worker(io):
    st = np.load(AN.STATS_FILE)
    q = np.load(io)
    index, db_y, db_n = analog_db()
    keys = np.ascontiguousarray((q["paths"] - st["mu"]) @ st["P"])
    dist, ids = index.search(keys, AN.K)
    A = AN.standardize(AN.summarise(dist, ids, q["n"], db_y, db_n), st["mu_a"], st["sd_a"])
    np.savez(io, paths=q["paths"], n=q["n"], A=A.astype(np.float32))


def build_inputs(lookback, live=True, intraday=False, now=None):
    """Model inputs for the most recent day. Returns dict with X [L,N,F], M [L,Fm], A [N,11], ..."""
    p = dict(np.load(C.DATA / "panel.npz"))
    stored = pd.DatetimeIndex(pd.to_datetime(p["dates"]))
    T = len(stored)
    W = FE.WARMUP + lookback
    if live:
        ext, new_dates, info = splice(p, intraday, now)
    else:
        ext, new_dates, info = None, stored[:0], dict(snapshot_end=stored[-1].date(), new_days=[],
                                                      provisional=False, missing=[], mismatched=[], jumps=[])
    n_new = len(new_dates)
    a = T - (W - n_new)
    win = FE.window(p, a, T)
    if n_new:
        for k in FE.PANEL_KEYS:
            win[k] = np.concatenate([win[k], ext[k]], 0)
    dates = stored[a:].append(new_dates)
    out = FE.compute(win, dates, hist_offset=FE.hist_before(p, a), open_month_end=True)
    X, M = FE.standardize(out, FE.load_stats())

    # analogs for the last row
    st = np.load(AN.STATS_FILE)
    r1s = out["feats"]["r1"].to_numpy(np.float32)
    tok = out["token"].to_numpy()
    n = np.nonzero(tok[-1] & (out["hist"].to_numpy()[-1] >= AN.WIN + 1))[0]
    A = np.zeros((tok.shape[1], len(AN.NAMES)), np.float32)
    if len(n):
        A[n] = analog_query(AN.paths(r1s, np.full(len(n), len(dates) - 1), n), n)

    return dict(X=X[-lookback:], M=M[-lookback:], A=A, token=tok[-1], close=out["c"].to_numpy()[-1],
                dates=pd.DatetimeIndex(dates[-lookback:]),
                vol=out["vs"].to_numpy()[-1], date=dates[-1].date(), info=info)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--analog-query"]:
        _analog_query_worker(sys.argv[2])


def extended_daily():
    """Daily model inputs (as of each close) for the trading days after the HF snapshot, from Yahoo.
    Returns dict(dates, X [k,N,F], M [k,Fm], A [k,N,11], vol [k,N], close [k,N]); k may be 0."""
    p = dict(np.load(C.DATA / "panel.npz"))
    stored = pd.DatetimeIndex(pd.to_datetime(p["dates"]))
    T, N = p["adj"].shape
    ext, new_dates, info = splice(p, intraday=False)
    k = len(new_dates)
    if k == 0:
        F = len(FE.load_stats()["feat_names"])
        return dict(dates=new_dates, X=np.zeros((0, N, F), np.float16), M=np.zeros((0, 0), np.float32),
                    A=np.zeros((0, N, len(AN.NAMES)), np.float32), vol=np.zeros((0, N), np.float32),
                    close=np.zeros((0, N), np.float32), info=info)
    a = T - (FE.WARMUP + 300)
    win = FE.window(p, a, T)
    for key in FE.PANEL_KEYS:
        win[key] = np.concatenate([win[key], ext[key]], 0)
    dates = stored[a:].append(new_dates)
    out = FE.compute(win, dates, hist_offset=FE.hist_before(p, a), open_month_end=True)
    X, M = FE.standardize(out, FE.load_stats())
    rows = np.arange(len(dates) - k, len(dates))
    r1s = out["feats"]["r1"].to_numpy(np.float32)
    ok = out["token"].to_numpy() & (out["hist"].to_numpy() >= AN.WIN + 1)
    A = np.zeros((k, N, len(AN.NAMES)), np.float32)
    qt, qn = np.nonzero(ok[rows])
    if len(qt):
        A[qt, qn] = analog_query(AN.paths(r1s, rows[qt], qn), qn)
    return dict(dates=new_dates, X=X[rows], M=M[rows], A=A, vol=out["vs"].to_numpy(np.float32)[rows],
                close=out["c"].to_numpy(np.float32)[rows], info=info)
