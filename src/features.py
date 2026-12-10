"""Stage 2: turn the raw panel into model-ready, strictly causal features and targets.

Everything on row t uses information available at the US close of day t only.
Outputs data/features.npz:
  X      [T, N, F] float16  per-stock features (standardised with train-period stats)
  M      [T, Fm]  float32   market / macro / breadth / calendar features
  fwd    [T, N, H] float32  forward log returns (targets), NaN when unknown
  vol    [T, N]   float32   trailing daily volatility used to scale returns
  token  [T, N]   bool      stock is tradable / has enough history at t
and data/norm_stats.npz (the frozen normalisation, reused by live prediction).

`compute()` works on any contiguous window of rows (given how many valid bars each stock had
before the window), which is what live prediction uses. Rolling windows reach back at most
~300 rows, so a window with >= WARMUP rows of history reproduces the full-history values.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

WARMUP = 700
FIXED_STATS = {"trend_avail": (0.0, 1.0), "div_flag": (0.0, 1.0), "split_flag": (0.0, 1.0),
               "present": (0.0, 1.0), "clv": (0.0, 1.0)}   # flags / bounded: keep as-is
RANK_SD = 0.29                                              # uniform ranks in [-0.5, 0.5] -> unit variance
STATS_FILE = C.DATA / "norm_stats.npz"


def clean_spikes(logc):
    """Drop one-bar spikes that immediately revert (Yahoo feed glitches)."""
    r = logc.diff()
    nxt = r.shift(-1)
    spike = (r.abs() > 0.35) & (nxt.abs() > 0.35) & (np.sign(r) != np.sign(nxt)) & ((r + nxt).abs() < 0.15)
    return spike


def roll_z(df, w, minp):
    m = df.rolling(w, min_periods=minp).mean()
    s = df.rolling(w, min_periods=minp).std()
    return (df - m) / s.replace(0, np.nan)


def xs_rank(df, mask):
    return df.where(mask).rank(axis=1, pct=True) - 0.5


def compute(p, dates, hist_offset=None, open_month_end=False):
    """Raw (unstandardised) features for the rows in `p`.

    p: dict with [T, N] arrays open/high/low/close/adj/volume/div/split/trends, macro [T, Nm],
       macro_names, macro_kinds, symbols, is_target.
    hist_offset: [N] number of valid bars each stock had before the first row (0 for full history).
    open_month_end: the last month in `dates` is still in progress (live data).
    Returns feats (dict of DataFrames), mk (dict of Series), and helpers.
    """
    dates = pd.DatetimeIndex(dates)
    symbols = p["symbols"]
    D = lambda a: pd.DataFrame(a, index=dates)  # noqa: E731

    close, adj = D(p["close"]), D(p["adj"])
    factor = (adj / close).where(lambda x: (x > 0) & np.isfinite(x))
    c = adj.where(adj > 0)
    o, h, l = D(p["open"]) * factor, D(p["high"]) * factor, D(p["low"]) * factor
    logc = np.log(c)
    spike = clean_spikes(logc)
    for df in (c, o, h, l):
        df[spike] = np.nan
    logc = np.log(c)
    h = np.maximum(h, np.maximum(o, c)); l = np.minimum(l, np.minimum(o, c))
    dv = np.log((close * D(p["volume"])).where(lambda x: x > 0))

    valid = c.notna()
    hist = valid.cumsum()
    if hist_offset is not None:
        hist = hist + np.asarray(hist_offset)[None, :]
    token = valid & (hist >= 20)

    r1 = logc.diff()
    vol = r1.rolling(60, min_periods=15).std().clip(lower=0.004).ffill()
    vol20 = r1.rolling(20, min_periods=10).std().clip(lower=0.003)
    vs = vol

    spy = r1[list(symbols).index("SPY")]
    feats = {}
    feats["r1"] = r1 / vs
    feats["gap"] = (np.log(o) - logc.shift(1)) / vs
    feats["intraday"] = (logc - np.log(o)) / vs
    feats["range"] = (np.log(h) - np.log(l)) / vs
    rng = (h - l).replace(0, np.nan)
    feats["clv"] = ((c - l) / rng - 0.5).fillna(0)
    feats["dvol_z"] = roll_z(dv, 60, 10)
    feats["dvol_z5"] = feats["dvol_z"].rolling(5, min_periods=1).mean()
    dv60 = dv.rolling(60, min_periods=10).mean()
    feats["size_rank"] = xs_rank(dv60, token)
    for k in (5, 20, 60, 120, 250):
        feats[f"mom{k}"] = (logc - logc.shift(k)) / (vs * np.sqrt(k))
    feats["mom12_1"] = (logc.shift(21) - logc.shift(252)) / (vs * np.sqrt(231))
    feats["vol_ratio"] = np.log(vol20 / vol)
    lv = np.log(vol)
    feats["log_vol"] = lv
    feats["rel_vol"] = lv.sub(lv.where(token).mean(1), axis=0)
    hi = logc.rolling(252, min_periods=20).max(); lo = logc.rolling(252, min_periods=20).min()
    feats["dist_hi"] = (logc - hi) / (vs * np.sqrt(252))
    feats["dist_lo"] = (logc - lo) / (vs * np.sqrt(252))
    for k in (20, 50, 200):
        feats[f"ma{k}"] = (logc - np.log(c.rolling(k, min_periods=k // 2).mean())) / (vs * np.sqrt(k))
    up = r1.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    dn = (-r1).clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    feats["rsi"] = (up / (up + dn) - 0.5) * 4
    # beta / residual vs SPY
    sx = spy.to_frame().values
    cov = (r1 * sx).rolling(60, min_periods=20).mean() - r1.rolling(60, min_periods=20).mean().mul(
        spy.rolling(60, min_periods=20).mean(), axis=0)
    var = spy.rolling(60, min_periods=20).var(ddof=0)
    beta = cov.div(var, axis=0).clip(-3, 5)
    feats["beta"] = beta
    resid = r1 - beta.mul(spy, axis=0)
    feats["resid1"] = resid / vs
    feats["resid20"] = resid.rolling(20, min_periods=10).sum() / (vs * np.sqrt(20))
    feats["gap_mom20"] = (np.log(o) - logc.shift(1)).rolling(20, min_periods=10).sum() / (vs * np.sqrt(20))
    feats["max20"] = r1.rolling(20, min_periods=10).max() / vs
    feats["min20"] = r1.rolling(20, min_periods=10).min() / vs
    feats["xs_r1"] = xs_rank(r1, token)
    feats["xs_mom20"] = xs_rank(feats["mom20"], token)
    feats["xs_mom250"] = xs_rank(feats["mom250"], token)
    feats["xs_resid20"] = xs_rank(feats["resid20"], token)
    # Google Trends (scale-free: log + trailing z-score / change)
    tr = np.log(D(p["trends"]) + 0.5)
    feats["trend_z"] = roll_z(tr, 260, 60)
    feats["trend_chg4w"] = tr - tr.shift(20)
    feats["trend_chg1w"] = tr - tr.shift(5)
    feats["trend_avail"] = tr.notna().astype(np.float32)
    feats["div_flag"] = (D(p["div"]) > 0).astype(np.float32)
    sp = D(p["split"])
    feats["split_flag"] = ((sp > 0) & (sp != 1)).astype(np.float32)
    feats["age"] = np.log1p(hist) / np.log(9000)
    feats["present"] = valid.astype(np.float32)

    # ---- market / macro context -------------------------------------------------
    mk = {}
    tgt = np.asarray(p["is_target"])
    eq_ret = r1.loc[:, tgt].where(token.loc[:, tgt]).mean(1)
    mk["eq_ret"] = eq_ret / eq_ret.rolling(60, min_periods=20).std()
    mk["eq_mom20"] = eq_ret.rolling(20).sum() / (eq_ret.rolling(60, min_periods=20).std() * np.sqrt(20))
    mk["dispersion"] = np.log(r1.loc[:, tgt].where(token.loc[:, tgt]).std(1) / vs.loc[:, tgt].median(1))
    tt = token.loc[:, tgt]
    mk["breadth50"] = (feats["ma50"].loc[:, tgt] > 0).where(tt).mean(1) - 0.5
    mk["breadth200"] = (feats["ma200"].loc[:, tgt] > 0).where(tt).mean(1) - 0.5
    mk["adv_dec"] = (r1.loc[:, tgt] > 0).where(tt).mean(1) - 0.5
    mk["new_hi_lo"] = ((logc >= hi).loc[:, tgt].where(tt).mean(1) - (logc <= lo).loc[:, tgt].where(tt).mean(1))
    mac = p["macro"]
    for j, (nm, kind) in enumerate(zip(p["macro_names"], p["macro_kinds"])):
        s = pd.Series(mac[:, j], index=dates)
        if kind == "ret":
            r = np.log(s).diff()
            sd = r.rolling(60, min_periods=20).std().clip(lower=1e-4)
            mk[f"{nm}_r1"] = r / sd
            mk[f"{nm}_m20"] = r.rolling(20, min_periods=10).sum() / (sd * np.sqrt(20))
        else:
            mk[f"{nm}_z"] = roll_z(s, 252, 60)
            d5 = s.diff(5)
            mk[f"{nm}_d5"] = d5 / d5.rolling(252, min_periods=60).std()
    # calendar
    dow = dates.dayofweek
    for d in range(5):
        mk[f"dow{d}"] = pd.Series((dow == d).astype(np.float32), index=dates)
    mk["month_sin"] = pd.Series(np.sin(2 * np.pi * dates.month / 12), index=dates)
    mk["month_cos"] = pd.Series(np.cos(2 * np.pi * dates.month / 12), index=dates)
    ym = pd.Series(dates.year * 12 + dates.month, index=dates)
    pos = ym.groupby(ym).cumcount(); cnt = ym.map(ym.value_counts())
    if open_month_end:  # month still in progress: count the weekdays still to come
        last = dates[-1]
        rest = len(pd.bdate_range(last + pd.Timedelta(days=1), last + pd.offsets.MonthEnd(0)))
        cnt = cnt + np.where(ym == ym.iloc[-1], rest, 0)
    mk["turn_of_month"] = ((pos <= 2) | (pos >= cnt - 2)).astype(np.float32)
    mk["opex_week"] = pd.Series(((dates.day >= 15) & (dates.day <= 21)).astype(np.float32), index=dates)
    mk["quarter_end"] = pd.Series((dates.month % 3 == 0).astype(np.float32) * (dates.day > 20), index=dates)
    return dict(feats=feats, mk=mk, token=token, valid=valid, hist=hist, c=c, logc=logc, vs=vs, spike=spike)


def _clipped(a):
    a = np.asarray(a, np.float32)
    return np.clip(np.where(np.isfinite(a), a, np.nan), -10, 10)


def standardize(out, stats):
    """Raw features -> model inputs using frozen stats. Returns X [T,N,F] fp16, M [T,Fm] fp32."""
    names, m_names = list(stats["feat_names"]), list(stats["market_names"])
    tok = out["token"].to_numpy()
    T, N = tok.shape
    X = np.zeros((T, N, len(names)), np.float16)
    for k, name in enumerate(names):
        a = np.clip((_clipped(out["feats"][name].to_numpy()) - stats["feat_mu"][k]) / stats["feat_sd"][k], -6, 6)
        a = np.nan_to_num(a, nan=0.0)
        a[~tok] = 0
        X[:, :, k] = a.astype(np.float16)
    M = _clipped(np.stack([out["mk"][n].to_numpy(np.float32) for n in m_names], 1))
    M = np.nan_to_num(np.clip((M - stats["mkt_mu"]) / stats["mkt_sd"], -6, 6), nan=0.0).astype(np.float32)
    return X, M


def train_rows_mask(dates):
    dates = pd.DatetimeIndex(dates)
    return (dates >= pd.Timestamp(C.TRAIN_START) - pd.Timedelta(days=400)) & (dates < pd.Timestamp(C.VAL_START))


def stats_from(out, rows):
    """Normalisation stats from the given rows of a compute() result."""
    tok = out["token"].to_numpy()[rows]
    names, m_names = list(out["feats"]), list(out["mk"])
    mu, sd = np.zeros(len(names)), np.ones(len(names))
    for k, name in enumerate(names):
        if name in FIXED_STATS:
            mu[k], sd[k] = FIXED_STATS[name]
        elif name.startswith("xs_") or name == "size_rank":
            mu[k], sd[k] = 0.0, RANK_SD
        else:
            ref = _clipped(out["feats"][name].to_numpy()[rows])[tok]
            mu[k], sd[k] = np.nanmean(ref), np.nanstd(ref) + 1e-6
    M = _clipped(np.stack([out["mk"][n].to_numpy(np.float32) for n in m_names], 1))[rows]
    return dict(feat_names=np.array(names), feat_mu=mu, feat_sd=sd, market_names=np.array(m_names),
                mkt_mu=np.nanmean(M, 0), mkt_sd=np.nanstd(M, 0) + 1e-6)


def stats_chunked(p, chunk=1200):
    """Same stats as a full build, computed in time chunks so peak RAM stays ~0.5 GB."""
    dates = pd.DatetimeIndex(pd.to_datetime(p["dates"]))
    rows = np.nonzero(train_rows_mask(dates))[0]
    acc = None
    for s in range(rows[0], rows[-1] + 1, chunk):
        e = min(s + chunk, rows[-1] + 1)
        w0 = max(0, s - WARMUP)
        sub = window(p, w0, e)
        out = compute(sub, dates[w0:e], hist_offset=hist_before(p, w0))
        keep = np.arange(w0, e) >= s
        tok = out["token"].to_numpy()[keep]
        names, m_names = list(out["feats"]), list(out["mk"])
        if acc is None:
            acc = dict(fs=np.zeros(len(names)), fq=np.zeros(len(names)), fn=np.zeros(len(names)),
                       ms=np.zeros(len(m_names)), mq=np.zeros(len(m_names)), mn=np.zeros(len(m_names)))
        for k, name in enumerate(names):
            v = _clipped(out["feats"][name].to_numpy()[keep])[tok].astype(np.float64)
            v = v[np.isfinite(v)]
            acc["fs"][k] += v.sum(); acc["fq"][k] += (v * v).sum(); acc["fn"][k] += len(v)
        M = _clipped(np.stack([out["mk"][n].to_numpy(np.float32) for n in m_names], 1))[keep].astype(np.float64)
        f = np.isfinite(M)
        acc["ms"] += np.where(f, M, 0).sum(0); acc["mq"] += np.where(f, M * M, 0).sum(0); acc["mn"] += f.sum(0)
        print(f"  stats chunk {dates[s].date()}..{dates[e - 1].date()}", flush=True)
    mu = acc["fs"] / acc["fn"]; sd = np.sqrt(acc["fq"] / acc["fn"] - mu ** 2) + 1e-6
    for k, name in enumerate(names):
        if name in FIXED_STATS:
            mu[k], sd[k] = FIXED_STATS[name]
        elif name.startswith("xs_") or name == "size_rank":
            mu[k], sd[k] = 0.0, RANK_SD
    mm = acc["ms"] / acc["mn"]; msd = np.sqrt(acc["mq"] / acc["mn"] - mm ** 2) + 1e-6
    return dict(feat_names=np.array(names), feat_mu=mu, feat_sd=sd, market_names=np.array(m_names),
                mkt_mu=mm.astype(np.float32), mkt_sd=msd.astype(np.float32))


PANEL_KEYS = ("open", "high", "low", "close", "adj", "volume", "div", "split", "trends", "macro")


def window(p, a, b):
    sub = {k: p[k][a:b] for k in PANEL_KEYS}
    sub.update(symbols=p["symbols"], is_target=p["is_target"], macro_names=p["macro_names"],
               macro_kinds=p["macro_kinds"])
    return sub


def hist_before(p, a):
    """Valid bars per stock before row a (after glitch-spike removal, as compute() counts them)."""
    if a == 0:
        return np.zeros(p["adj"].shape[1], np.int64)
    adj = p["adj"][: a + 1]
    c = pd.DataFrame(np.where(adj > 0, adj, np.nan))
    spike = clean_spikes(np.log(c)).to_numpy()
    valid = c.notna().to_numpy() & ~spike
    return valid[:a].sum(0)


def load_stats():
    s = np.load(STATS_FILE)
    return {k: s[k] for k in s.files}


def build():
    p = dict(np.load(C.DATA / "panel.npz"))
    dates = pd.DatetimeIndex(pd.to_datetime(p["dates"]))
    out = compute(p, dates)
    rows = train_rows_mask(dates)
    stats = stats_from(out, rows)
    np.savez(STATS_FILE, **stats)
    X, M = standardize(out, stats)
    tok = out["token"].to_numpy()
    fwd = np.stack([(out["logc"].shift(-hz) - out["logc"]).to_numpy(np.float32) for hz in C.HORIZONS], -1)
    fwd[~tok] = np.nan

    np.savez(
        C.DATA / "features.npz", X=X, M=M, fwd=fwd, vol=out["vs"].to_numpy(np.float32), token=tok,
        close=out["c"].to_numpy(np.float32), dates=p["dates"], symbols=p["symbols"], names=p["names"],
        is_target=p["is_target"], is_trended=p["is_trended"], feat_names=stats["feat_names"],
        market_names=stats["market_names"], r1s=out["feats"]["r1"].to_numpy(np.float32),
    )
    print(f"X {X.shape}  M {M.shape}  spikes removed {int(out['spike'].to_numpy().sum())}")
    print("feature std (train, should be ~1):",
          np.round(X[rows].astype(np.float32).reshape(-1, X.shape[2])[tok[rows].ravel()].std(0), 2))


if __name__ == "__main__":
    if "--stats-only" in sys.argv:   # low-memory: (re)create norm_stats.npz without rebuilding features
        np.savez(STATS_FILE, **stats_chunked(dict(np.load(C.DATA / "panel.npz"))))
        print("wrote", STATS_FILE)
    else:
        build()
