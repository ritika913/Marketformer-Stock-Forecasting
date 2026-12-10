"""Extra daily features (2016+) for the daily model -> data/daily_extra.npz  Xe [T, N, F] float16 (standardised).

Everything is as of the US close of day t (the daily model's decision time), aligned to features.npz dates:
  alt data (src/extra_daily.py)     short volume/interest, Wikipedia, insider trades, VIX structure (day t's
                                    values as used in session t, i.e. published by the previous evening)
  calendar                          macro release / FOMC today, the day after FOMC, days to FOMC, and
                                    macro release / FOMC TOMORROW (scheduled in advance)
  events at the close (slot 77)     analyst actions, price targets, EPS/sales surprises, earnings, guidance
  news at the close                 article counts, abnormal coverage, sentiment (FinBERT)
  overnight vs daytime history      on_1/5/21, id_1/5/21, reversal frequency, first-30-min move
  intraday microstructure of day t  last-30-min move, realised 5-min volatility, close vs VWAP,
                                    cumulative volume vs normal, average trade size vs normal
Before 2016 (no intraday / alt data) every value is 0 and `has_extra` = 0.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src import extra_daily as XD

INTRA = C.DATA / "intra"
TRAIN_END = "2024-01-01"
LAST = 77                                                  # last 5-min bar of the session


CAL_NAMES = ["macro_today", "fomc_today", "post_fomc", "days_to_fomc", "macro_tomorrow", "fomc_tomorrow"]
PRICE_KEEP = ["on_1", "on_5", "on_21", "id_1", "id_5", "id_21", "rev_up_dn", "rev_dn_up", "first30"]
MICRO = ["last30m", "intraday_rvol", "close_vs_vwap", "volume_vs_normal", "trade_size_vs_normal"]


def names_for(events_names, news_names):
    return (list(XD.FEATS[:XD.N_STOCK + XD.N_MKT]) + CAL_NAMES + list(events_names) + list(news_names)
            + PRICE_KEEP + MICRO + ["has_extra"])


def rows_from_blocks(st, mk, cal, ev_last, news_last, price_last, Fb_days, bar_feats, cal_next=None):
    """Raw (unstandardised) daily-extra rows for a set of sessions, as of each session's close.

    st [d,N,11], mk [d,6], cal [d,S,5] from extra_daily.build_daily; ev_last/news_last [d,N,F] = the event /
    news blocks at the last bar; price_last [d,N,len(PRICE_KEEP)]; Fb_days [d,S,N,Fbar] raw bar features.
    cal_next [d,2]: macro/FOMC flags of the NEXT session (scheduled in advance); default = shift of `cal`.
    Shared by the archive build (main) and live prediction, so both construct identical inputs."""
    d, N = st.shape[0], st.shape[1]
    calday = cal[:, 0, [0, 1, 3, 4]]
    if cal_next is None:
        cal_next = np.zeros((d, 2), np.float32)
        cal_next[:-1] = calday[1:, :2]
    calf = np.broadcast_to(np.concatenate([calday, cal_next], -1)[:, None], (d, N, 6))
    r = Fb_days[..., bar_feats.index("r_bar")]
    micro = np.stack([
        r[:, -6:].sum(1) / np.sqrt(6),                                   # last 30 minutes
        np.log(np.sqrt((r[:, 1:] ** 2).mean(1)) + 1e-3),                 # realised intraday vol (ex. open)
        Fb_days[:, LAST, :, bar_feats.index("dist_vwap")],
        Fb_days[:, LAST, :, bar_feats.index("cumvol_rel")],
        Fb_days[..., bar_feats.index("tsize_rel")].mean(1),
    ], -1)
    X = np.concatenate([st, np.broadcast_to(mk[:, None], (d, N, mk.shape[-1])), calf, ev_last, news_last,
                        price_last, micro, np.ones((d, N, 1), np.float32)], -1).astype(np.float32)
    return np.nan_to_num(np.clip(X, -12, 12))


def standardize(X, mu, sd):
    has = X[..., -1:]
    Xs = np.clip((X - mu) / sd, -8, 8) * has
    Xs[..., -1] = has[..., 0]
    return Xs


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    t0 = time.time()
    f = np.load(C.DATA / "features.npz")
    ddates = pd.DatetimeIndex(pd.to_datetime(f["dates"]))
    symbols = [str(s) for s in f["symbols"]]
    T, N = len(ddates), len(symbols)
    meta = np.load(INTRA / "meta.npz")
    idays = pd.DatetimeIndex(pd.to_datetime(meta["days"]))
    assert [str(s) for s in meta["symbols"]] == symbols
    rows = ddates.get_indexer(idays)
    ok = rows >= 0
    di, dr = np.nonzero(ok)[0], rows[ok]
    bf = list(meta["bar_feats"])
    st, mk, cal = XD.build_daily(idays[ok], symbols)
    ev = np.load(INTRA / "extra_events.npy", mmap_mode="r")
    nw = np.load(INTRA / "news.npy", mmap_mode="r")
    xp = np.load(INTRA / "extra_price.npy", mmap_mode="r")
    pnames = list(np.load(INTRA / "extra_price_meta.npz")["names"])
    pidx = [pnames.index(k) for k in PRICE_KEEP]
    Fb = np.load(INTRA / "Fb.npy", mmap_mode="r")
    # scheduled events of the NEXT session (looked up over all intraday sessions, so the last daily row works too)
    _, _, cal_all = XD.build_daily(idays, symbols)
    nxt_flags = np.zeros((len(idays), 2), np.float32)
    nxt_flags[:-1] = cal_all[1:, 0, [0, 1]]
    cal_next = nxt_flags[ok]
    names = names_for(np.load(INTRA / "extra_events_meta.npz")["names"], np.load(INTRA / "news_meta.npz")["names"])
    X = np.zeros((T, N, len(names)), np.float32)
    for c0 in range(0, len(di), 100):
        sl = slice(c0, c0 + 100)
        X[dr[sl]] = rows_from_blocks(st[sl], mk[sl], cal[sl], np.asarray(ev[di[sl], LAST], np.float32),
                                     np.asarray(nw[di[sl], LAST], np.float32),
                                     np.asarray(xp[di[sl], LAST][..., pidx], np.float32),
                                     np.asarray(Fb[di[sl]], np.float32), bf, cal_next[sl])
    tr = (ddates >= "2016-03-01") & (ddates < TRAIN_END)
    ref = X[tr].reshape(-1, X.shape[-1])
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    mu[-1], sd[-1] = 0.0, 1.0
    Xs = standardize(X, mu, sd)
    np.savez(C.DATA / "daily_extra.npz", Xe=Xs.astype(np.float16), names=np.array(names), mu=mu, sd=sd,
             first=str(idays[ok][0].date()))
    print(f"daily_extra {Xs.shape} ({len(names)} features) in {(time.time() - t0) / 60:.1f} min; "
          f"covers {idays[ok][0].date()} .. {idays[ok][-1].date()}", flush=True)


if __name__ == "__main__":
    main()
