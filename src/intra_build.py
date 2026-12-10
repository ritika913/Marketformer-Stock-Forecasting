"""Build the 5-minute training set from the Alpaca download (2016 -> now).

Grid: [day, slot(78 x 5 min, 09:30-16:00 ET), symbol(527)]. Stored as memory-mapped arrays in
data/intra/ (~6 GB) so training reads slices from disk instead of holding everything in RAM.

Per bar (all scale-free; returns are in units of the stock's daily volatility as of the previous close):
  r_bar, body, range, clv, vol_rel (volume vs the same time slot over the past 10 days), day_ret,
  dist_hi / dist_lo (from the day's running high/low), dist_vwap (exact session VWAP), gap (overnight),
  cumvol_rel, tsize_rel (average trade size vs normal: institutional flow), tod, first_bar, present
Targets at each bar close (never across the overnight gap):
  returns to +15m/+30m/+1h/+2h/close, next-hour highest high / lowest low, and their 5-min bucket.
"""
import sys
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.intra_data import HORIZON_NAMES, nan_med_prev, targets, daily_context

SRC = C.RAW / "alpaca_5m"
SRC_EXTRA = C.RAW / "alpaca_5m_extra"
OUT = C.DATA / "intra"
S, MIN, W = 78, 5, 12
EXTRA = ["VIXY", "UUP", "USO"]
BAR_FEATS = ["r_bar", "body", "range", "clv", "vol_rel", "day_ret", "dist_hi", "dist_lo", "dist_vwap", "gap",
             "cumvol_rel", "tsize_rel", "tod", "first_bar", "present"]
CHUNK, WARM = 100, 30          # days per build chunk, warm-up days (rolling windows)


def session_days(con):
    d = con.execute(f"""SELECT DISTINCT CAST(timezone('America/New_York', ts) AS DATE) AS d
                        FROM read_parquet('{SRC}/*.parquet') WHERE symbol = 'SPY' ORDER BY d""").fetchnumpy()["d"]
    return pd.DatetimeIndex(pd.to_datetime(d))


def load_grid(con, src, days, symbols):
    """Bars for `days` from the parquet store -> dict of [D, S, N] arrays (NaN where no bar)."""
    lo = days[0].tz_localize("America/New_York").tz_convert("UTC")
    hi = (days[-1] + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")
    df = con.execute(f"""SELECT symbol, ts, open, high, low, close, volume, vwap, trades
                         FROM read_parquet('{src}/*.parquet')
                         WHERE ts >= '{lo.isoformat()}' AND ts < '{hi.isoformat()}'""").df()
    return grid_from_df(df, days, symbols)


def grid_from_df(df, days, symbols):
    """Long bars (symbol, ts UTC, open..trades) -> dict of [D, S, N] arrays."""
    D, N = len(days), len(symbols)
    et = pd.to_datetime(df.ts, utc=True).dt.tz_convert("America/New_York")
    mins = et.dt.hour * 60 + et.dt.minute - (9 * 60 + 30)
    slot = (mins // MIN).to_numpy()
    di = days.get_indexer(pd.DatetimeIndex(et.dt.tz_localize(None).dt.normalize()))
    si = pd.Index(symbols).get_indexer(df.symbol)
    ok = (mins.to_numpy() >= 0) & (slot < S) & (di >= 0) & (si >= 0)
    g = {}
    for col, key in [("open", "Open"), ("high", "High"), ("low", "Low"), ("close", "Close"), ("volume", "Volume"),
                     ("vwap", "VWAP"), ("trades", "Trades")]:
        a = np.full((D, S, N), np.nan, np.float32)
        a[di[ok], slot[ok], si[ok]] = df[col].to_numpy(np.float32)[ok]
        g[key] = a
    return g


def bar_features(g, sig_d):
    O, H, L, Cl, V, VW, TR = (g[k] for k in ["Open", "High", "Low", "Close", "Volume", "VWAP", "Trades"])
    D, S_, N = Cl.shape
    sb = sig_d[:, None, :] * np.sqrt(MIN / 390)
    sd = sig_d[:, None, :]
    cprev = pd.DataFrame(Cl.reshape(D * S_, N)).ffill().shift(1).to_numpy().reshape(D, S_, N)
    present = np.isfinite(Cl)
    first = present & (np.cumsum(present, 1) == 1)
    o_day = np.nanmax(np.where(first, O, np.nan), 1, keepdims=True)
    prev_close = np.nanmax(np.where(first, cprev, np.nan), 1, keepdims=True)
    runH = np.fmax.accumulate(np.where(present, H, np.nan), 1)
    runL = np.fmin.accumulate(np.where(present, L, np.nan), 1)
    v0 = np.where(present, V, 0)
    cv = np.cumsum(v0, 1)
    vw = np.where(np.isfinite(VW), VW, (H + L + Cl) / 3)
    vwap = np.cumsum(np.where(present, vw * v0, 0), 1) / np.where(cv > 0, cv, np.nan)
    logV = np.log1p(np.where(present, V, np.nan))
    logcv = np.log1p(np.where(present, cv, np.nan))
    tsize = np.log(np.where(present & (TR > 0), V / np.maximum(TR, 1), np.nan))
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
        "tsize_rel": tsize - nan_med_prev(tsize),
        "tod": np.broadcast_to(((np.arange(S_) + 1) * MIN / 390)[None, :, None], Cl.shape),
        "first_bar": first.astype(np.float32),
        "present": present.astype(np.float32),
    }
    return np.stack([np.where(present, np.nan_to_num(np.clip(f[k], -12, 12)), 0) for k in BAR_FEATS], -1)


def market_features(g, ex, sig_d, days):
    """[D, S, Fm]: proxy-ETF bar returns (VIXY/UUP/USO) + VIXY level, breadth of the universe, calendar."""
    D = g["Close"].shape[0]
    feats = []
    flat = pd.DataFrame(ex.reshape(D * S, -1)).ffill(limit=12)
    lv = np.log(flat.where(flat > 0))
    r = lv.diff()
    feats.append((r / r.rolling(2000, min_periods=200).std()).to_numpy().reshape(D, S, -1))
    vixy = lv.iloc[:, 0]
    feats.append(((vixy - vixy.rolling(20 * S, min_periods=S).mean()) / 0.1).to_numpy().reshape(D, S, 1))
    Cl = g["Close"]
    cprev = pd.DataFrame(Cl.reshape(D * S, -1)).ffill().shift(1).to_numpy().reshape(Cl.shape)
    rb = np.clip(np.log(Cl / cprev) / (sig_d[:, None, :] * np.sqrt(MIN / 390)), -12, 12)
    feats += [np.nanmean(rb, -1, keepdims=True), np.nanmean(rb > 0, -1, keepdims=True) - 0.5,
              np.nanstd(rb, -1, keepdims=True)]
    dow = days.dayofweek.to_numpy()
    feats.append(np.broadcast_to((dow[:, None, None] == np.arange(5)).astype(np.float32), (D, S, 5)))
    feats.append(np.broadcast_to(((np.arange(S) + 1) * MIN / 390)[None, :, None], (D, S, 1)))
    return np.nan_to_num(np.clip(np.concatenate([np.asarray(f, np.float32) for f in feats], -1), -12, 12))


def memmap(name, shape, dtype):
    return np.lib.format.open_memmap(OUT / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    symbols = list(np.load(C.DATA / "panel.npz")["symbols"])
    N = len(symbols)
    days = session_days(con)
    D = len(days)
    have_extra = SRC_EXTRA.exists() and any(SRC_EXTRA.glob("*.parquet"))
    print(f"{D} sessions {days[0].date()} .. {days[-1].date()}, {N} symbols, extra proxies: {have_extra}", flush=True)

    ctx, dM, sig, _ = daily_context(days, symbols)
    Fb = memmap("Fb", (D, S, N, len(BAR_FEATS)), np.float16)
    fwd = memmap("fwd", (D, S, N, len(HORIZON_NAMES)), np.float16)
    exc = memmap("exc", (D, S, N, 2), np.float16)
    tim = memmap("timing", (D, S, N, 2), np.int8)
    close = memmap("close", (D, S, N), np.float32)
    Mk = None
    t0 = time.time()
    for c0 in range(0, D, CHUNK):
        c1 = min(D, c0 + CHUNK)
        w0 = max(0, c0 - WARM)
        dd = days[w0:c1]
        g = load_grid(con, SRC, dd, symbols)
        ex = load_grid(con, SRC_EXTRA, dd, EXTRA)["Close"] if have_extra else np.full((len(dd), S, 3), np.nan,
                                                                                      np.float32)
        sg = sig[w0:c1]
        k = c0 - w0
        Fb[c0:c1] = bar_features(g, sg)[k:].astype(np.float16)
        f_, _, e_, _, t_ = targets(g, sg, MIN, W)
        fwd[c0:c1] = f_[k:].astype(np.float16)
        exc[c0:c1] = e_[k:].astype(np.float16)
        tim[c0:c1] = t_[k:]
        close[c0:c1] = g["Close"][k:]
        m = market_features(g, ex, sg, dd)[k:]
        Mk = m if Mk is None else np.concatenate([Mk, m])
        el = time.time() - t0
        print(f"  {days[c0].date()}..{days[c1 - 1].date()}  {el / 60:.1f} min, ETA {el / c1 * (D - c1) / 60:.0f} min",
              flush=True)
    for a in (Fb, fwd, exc, tim, close):
        a.flush()

    # normalisation stats for the bar features (train period only, sampled)
    tr = np.nonzero(days < pd.Timestamp(C.INTRA_VAL_START))[0]
    rng = np.random.default_rng(0)
    samp = np.concatenate([Fb[d].reshape(-1, Fb.shape[-1]) for d in rng.choice(tr, min(120, len(tr)), replace=False)])
    samp = samp[samp[:, BAR_FEATS.index("present")] > 0].astype(np.float32)
    mu, sd = samp.mean(0), samp.std(0) + 1e-6
    for k in ("tod", "first_bar", "present", "clv"):
        mu[BAR_FEATS.index(k)], sd[BAR_FEATS.index(k)] = 0.0, 1.0
    mtr = Mk[tr].reshape(-1, Mk.shape[-1])
    np.savez(OUT / "meta.npz", days=np.array(days.strftime("%Y-%m-%d"), dtype="U10"), symbols=np.array(symbols),
             bar_feats=np.array(BAR_FEATS), horizons=np.array(HORIZON_NAMES), feat_mu=mu, feat_sd=sd,
             Mk=Mk.astype(np.float32), mk_mu=mtr.mean(0), mk_sd=mtr.std(0) + 1e-6, ctx=ctx, dM=dM, sig=sig)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
