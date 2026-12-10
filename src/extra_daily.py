"""Daily alternative-data features on the 5-minute grid -> data/intra/extra_daily.npy [D, S, N, F].

Everything is aligned to when it was public (the value used during session d):
  short volume (FINRA Reg SHO)   day d-1 file (published the evening of d-1)
  short interest (FINRA)         latest report whose publication (settlement + 8 business days) is before d
  Wikipedia page views           UTC day d-1 (complete by 20:00 ET on d-1)
  CBOE volatility indices        close of d-1
  macro calendar / FOMC          scheduled in advance, so day d itself (FOMC statement at 14:00 ET)
  SEC Form 4 insider trades      filings dated before d (the data sets carry no time of day)
Per stock:  sv_ratio_z, sv_ratio_5d, si_dtc, si_chg, wiki_z, wiki_5d,
            ins_buyers_30, ins_sellers_30, ins_buy_val_90 (vs daily $ volume), ins_ceo_buy_90, ins_opp_buy_90
Market:     vix9d_vix, vix_vix3m, vix3m_vix6m, skew_z, vvix_z, vxn_vix
Calendar:   macro_today, fomc_today, fomc_after (from the 14:00 bar end), post_fomc, days_to_fomc
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

S = 78
ALT = C.RAW / "alt"
OUT = C.DATA / "intra"
FEATS = ["sv_ratio_z", "sv_ratio_5d", "si_dtc", "si_chg", "wiki_z", "wiki_5d",
         "ins_buyers_30", "ins_sellers_30", "ins_buy_val_90", "ins_ceo_buy_90", "ins_opp_buy_90",
         "vix9d_vix", "vix_vix3m", "vix3m_vix6m", "skew_z", "vvix_z", "vxn_vix",
         "macro_today", "fomc_today", "fomc_after", "post_fomc", "days_to_fomc"]
FOMC_SLOT = (14 * 60 - (9 * 60 + 30)) // 5 - 1            # bar ending 14:00 ET
N_STOCK, N_MKT = 11, 6


def insider_features(days, symbols):
    """Rolling insider-trading features per (day, stock), using filings dated strictly before each day."""
    f = ALT / "insider_trades.parquet"
    if not f.exists():
        return {}
    t = pd.read_parquet(f)
    t = t[t.symbol.isin(symbols) & ~t.plan_10b5_1]
    # routine insider: traded this issuer in the same calendar month in each of the previous 3 years
    ym = set(zip(t.owner, t.symbol, t.trans_date.dt.year, t.trans_date.dt.month))
    y, m = t.trans_date.dt.year, t.trans_date.dt.month
    t["routine"] = [all((o, s_, yy - k, mm) in ym for k in (1, 2, 3)) for o, s_, yy, mm in zip(t.owner, t.symbol, y, m)]
    t["vis"] = t.filing_date + pd.offsets.BDay(1)           # usable from the next session
    cal = pd.date_range(days[0] - pd.Timedelta(days=120), days[-1], freq="D")

    def roll(sub, val, window):
        w = sub.groupby(["vis", "symbol"])[val].sum().unstack().reindex(columns=symbols)
        w = w.reindex(w.index.union(cal)).sort_index().fillna(0)
        return w.rolling(f"{window}D").sum().reindex(days, method="ffill")

    buys, sells = t[t.code == "P"], t[t.code == "S"]
    one = lambda d: d.assign(n=1).drop_duplicates(["vis", "symbol", "owner"])  # noqa: E731
    p = np.load(C.DATA / "panel.npz")
    pdates = pd.DatetimeIndex(pd.to_datetime(p["dates"]))
    dv = pd.DataFrame(p["close"] * p["volume"], index=pdates, columns=[str(s) for s in p["symbols"]])
    adv = dv.rolling(20, min_periods=5).mean().shift(1).reindex(columns=symbols)
    adv = adv.reindex(adv.index.union(days)).sort_index().ffill().reindex(days)
    return {
        "ins_buyers_30": np.log1p(roll(one(buys), "n", 30)),
        "ins_sellers_30": np.log1p(roll(one(sells), "n", 30)),
        "ins_buy_val_90": np.log1p(roll(buys.fillna({"value": 0}), "value", 90) / adv.clip(lower=1e5) * 1e4),
        "ins_ceo_buy_90": (roll(buys[buys.ceo_cfo].assign(n=1), "n", 90) > 0).astype(float),
        "ins_opp_buy_90": np.log1p(roll(one(buys[~buys.routine]), "n", 90)),
    }


def lagged_daily(df, col, days, symbols, lag_days=1):
    """Pivot a (date, symbol, value) table onto `days`, using only rows dated before each day (by lag_days)."""
    w = df.pivot_table(index="date", columns="symbol", values=col, aggfunc="last")
    allidx = w.index.union(days)
    w = w.reindex(allidx).sort_index()
    w = w.shift(lag_days) if lag_days else w                   # value from the previous available row
    return w.reindex(days).reindex(columns=symbols)


def zscore_prior(x, win=60, minp=20):
    m = x.rolling(win, min_periods=minp).mean().shift(1)
    s = x.rolling(win, min_periods=minp).std().shift(1)
    return (x - m) / s


def build_daily(days, symbols):
    """[D, N, F_stock], [D, F_market], calendar [D, S, F_cal] for the given session days."""
    days = pd.DatetimeIndex(days)
    D, N = len(days), len(symbols)
    cal_days = pd.bdate_range(days[0] - pd.Timedelta(days=400), days[-1] + pd.Timedelta(days=60))
    stock = {}
    # FINRA short-sale volume: ratio on d-1 vs its own history
    f = ALT / "finra_shortvol.parquet"
    if f.exists():
        sv = pd.read_parquet(f)
        sv["ratio"] = sv.short_vol / sv.total_vol.where(sv.total_vol > 0)
        r = sv.pivot_table(index="date", columns="symbol", values="ratio").reindex(columns=symbols)
        r = r.reindex(r.index.union(days)).sort_index()
        z = zscore_prior(r)
        r5 = r.rolling(5, min_periods=3).mean() - r.rolling(60, min_periods=20).mean().shift(5)
        stock["sv_ratio_z"] = z.shift(1).reindex(days)
        stock["sv_ratio_5d"] = (r5 * 10).shift(1).reindex(days)
    # FINRA short interest, keyed by (conservative) publication date
    f = ALT / "finra_shortint.parquet"
    if f.exists():
        si = pd.read_parquet(f)
        si["pub"] = si.settlementDate + pd.offsets.BDay(8)
        si["dtc"] = np.log1p(si.daysToCoverQuantity.clip(lower=0))
        si["chg"] = np.log((si.currentShortPositionQuantity + 1) / (si.previousShortPositionQuantity + 1)).clip(-2, 2)
        for col, name in [("dtc", "si_dtc"), ("chg", "si_chg")]:
            w = si.pivot_table(index="pub", columns="symbol", values=col, aggfunc="last").reindex(columns=symbols)
            w = w.reindex(w.index.union(days)).sort_index().ffill(limit=40)
            stock[name] = w.shift(1).reindex(days)              # published strictly before day d
    # Wikipedia page views, UTC day d-1
    f = ALT / "wiki_views.parquet"
    if f.exists():
        wv = pd.read_parquet(f)
        lv = np.log1p(wv.pivot_table(index="date", columns="symbol", values="views")).reindex(columns=symbols)
        lv = lv.reindex(lv.index.union(days)).sort_index()
        med = lv.rolling(60, min_periods=20).median()
        stock["wiki_z"] = (lv - med.shift(1)).shift(1).reindex(days)
        stock["wiki_5d"] = (lv.rolling(5, min_periods=3).mean() - med.shift(5)).shift(1).reindex(days)
    stock.update(insider_features(days, symbols))
    # CBOE market volatility structure, close of d-1
    mkt = {}
    f = ALT / "cboe.parquet"
    if f.exists():
        cb = pd.read_parquet(f).pivot_table(index="date", columns="series", values="close")
        cb = cb.reindex(cb.index.union(days)).sort_index().ffill(limit=5)
        lg = np.log(cb.where(cb > 0))
        mkt["vix9d_vix"] = lg.VIX9D - lg.VIX
        mkt["vix_vix3m"] = lg.VIX - lg.VIX3M
        mkt["vix3m_vix6m"] = lg.VIX3M - lg.VIX6M
        mkt["skew_z"] = zscore_prior(cb.SKEW, 252, 60)
        mkt["vvix_z"] = zscore_prior(cb.VVIX, 252, 60)
        mkt["vxn_vix"] = lg.VXN - lg.VIX
        mkt = {k: (v.shift(1).reindex(days) * (10 if "_v" in k and "z" not in k else 1)) for k, v in mkt.items()}
    # calendar (known in advance)
    cal = np.zeros((D, S, 5), np.float32)
    f = ALT / "calendar.parquet"
    if f.exists():
        ev = pd.read_parquet(f)
        macro = set(ev[ev.event != "fomc"].date)
        fomc = pd.DatetimeIndex(sorted(set(ev[ev.event == "fomc"].date)))
        is_fomc = days.isin(fomc)
        cal[:, :, 0] = days.isin(macro)[:, None]
        cal[:, :, 1] = is_fomc[:, None]
        cal[:, FOMC_SLOT:, 2] = is_fomc[:, None]
        prev = pd.DatetimeIndex([days[0] - pd.Timedelta(days=1)]).append(days[:-1])
        cal[:, :, 3] = prev.isin(fomc)[:, None]
        nxt = fomc.searchsorted(days)
        bd = np.array([np.busday_count(d.date(), fomc[i].date()) if i < len(fomc) else 30
                       for d, i in zip(days, nxt)], np.float32)
        cal[:, :, 4] = (np.minimum(bd, 30) / 30)[:, None]
    st = np.stack([np.asarray(stock[k], np.float32) if k in stock else np.zeros((D, N), np.float32)
                   for k in FEATS[:N_STOCK]], -1)
    mk = np.stack([mkt[k].to_numpy(np.float32) if k in mkt else np.zeros(D, np.float32)
                   for k in FEATS[N_STOCK:N_STOCK + N_MKT]], -1)
    return np.nan_to_num(np.clip(st, -8, 8)), np.nan_to_num(np.clip(mk, -8, 8)), cal


def to_grid(st, mk, cal):
    """Daily per-stock + market + per-slot calendar -> [D, S, N, F]."""
    D, N, _ = st.shape
    a = np.broadcast_to(st[:, None], (D, S, N, st.shape[-1]))
    b = np.broadcast_to(mk[:, None, None, :], (D, S, N, mk.shape[-1]))
    c = np.broadcast_to(cal[:, :, None, :], (D, S, N, cal.shape[-1]))
    return np.concatenate([a, b, c], -1)


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    t0 = time.time()
    meta = np.load(OUT / "meta.npz")
    days = pd.DatetimeIndex(pd.to_datetime(meta["days"]))
    symbols = [str(s) for s in meta["symbols"]]
    st, mk, cal = build_daily(days, symbols)
    D, N = len(days), len(symbols)
    out = np.lib.format.open_memmap(OUT / "extra_daily.npy", mode="w+", dtype=np.float16, shape=(D, S, N, len(FEATS)))
    for c0 in range(0, D, 200):
        c1 = min(D, c0 + 200)
        out[c0:c1] = to_grid(st[c0:c1], mk[c0:c1], cal[c0:c1]).astype(np.float16)
    out.flush()
    tr = np.nonzero(days < pd.Timestamp(C.INTRA_VAL_START))[0]
    samp = np.concatenate([out[d].reshape(-1, len(FEATS)) for d in
                           np.random.default_rng(0).choice(tr, 150, replace=False)]).astype(np.float32)
    np.savez(OUT / "extra_daily_meta.npz", names=np.array(FEATS), mu=samp.mean(0), sd=samp.std(0) + 1e-6)
    cover = (st != 0).mean((0, 1))
    print(f"done {out.shape} in {(time.time() - t0) / 60:.1f} min | per-stock coverage "
          f"{dict(zip(FEATS[:N_STOCK], cover.round(3)))} | market nonzero {(mk != 0).mean(0).round(2)}", flush=True)


if __name__ == "__main__":
    main()
