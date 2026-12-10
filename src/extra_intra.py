"""Extra price-derived intraday features (no new data needed) -> data/intra/extra_price.npy [D, S, N, F].

From the post-2015 evidence on short-horizon predictability:
  * same-time-of-day seasonality (Heston, Korajczyk & Sadka 2010; Bogousslavsky 2016): the stock's return over
    the NEXT 15 min / 1 h at this same clock time on previous days (prior 1/5/20/40 sessions). Past days only.
  * overnight vs intraday decomposition (Lou, Polk & Skouras 2019; Akbas et al. 2022): sums of overnight
    (close->open) and intraday (open->close) returns over the previous 1/5/21 sessions, plus the share of recent
    days where overnight and daytime moves had opposite signs ("daytime reversal").
  * market intraday momentum (Gao et al. 2018): the stock's and SPY's first-30-minute return once 10:00 has passed.
All returns are in units of the stock's daily volatility (as of the previous close).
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
from src.intra_build import CHUNK, MIN, S, SRC, load_grid

OUT = C.DATA / "intra"
WARM = 60                     # sessions of history needed (40-day seasonality + 21-day sums)
FEATS = ["seas15_1", "seas15_5", "seas15_20", "seas15_40", "seas60_5", "seas60_20", "seas60_40",
         "on_1", "on_5", "on_21", "id_1", "id_5", "id_21", "rev_up_dn", "rev_dn_up", "first30", "spy_first30"]


def prior_mean(x, k):
    """Mean over the previous k days (axis 0), excluding the current day; NaN-aware."""
    c = np.nancumsum(np.nan_to_num(x), 0)
    n = np.cumsum(np.isfinite(x), 0)
    c = np.concatenate([np.zeros_like(c[:1]), c], 0)
    n = np.concatenate([np.zeros_like(n[:1]), n], 0)
    D = x.shape[0]
    hi = np.arange(D)
    lo = np.maximum(hi - k, 0)
    s = c[hi] - c[lo]
    m = n[hi] - n[lo]
    return np.where(m > 0, s / np.maximum(m, 1), 0)


def prior_sum(x, k):
    return prior_mean(x, k) * np.minimum(np.arange(x.shape[0]), k).reshape(-1, *([1] * (x.ndim - 1)))


def features(g, sig, spy):
    Cl, O = g["Close"], g["Open"]
    D, S_, N = Cl.shape
    present = np.isfinite(Cl)
    first = np.argmax(present, 1)                                         # [D, N]
    last = S_ - 1 - np.argmax(present[:, ::-1], 1)
    has = present.any(1)
    o_day = np.where(has, np.take_along_axis(O, first[:, None], 1)[:, 0], np.nan)
    c_day = np.where(has, np.take_along_axis(Cl, last[:, None], 1)[:, 0], np.nan)
    sd = sig                                                              # [D, N]
    c_prev = np.concatenate([np.full((1, N), np.nan), c_day[:-1]], 0)
    r_on = np.log(o_day / c_prev) / sd                                    # today's overnight move
    r_id = np.log(c_day / o_day) / sd                                     # today's open->close move
    f = {}
    # seasonality: forward return from slot s at the same time of day on previous sessions
    cf = pd.DataFrame(Cl.reshape(D * S_, N)).ffill(limit=3).to_numpy().reshape(D, S_, N)
    for h, name in [(3, "seas15"), (12, "seas60")]:
        fwd = np.full_like(Cl, np.nan)
        fwd[:, :S_ - h] = np.log(cf[:, h:] / cf[:, :S_ - h])
        fwd = fwd / (sd[:, None, :] * np.sqrt(h * MIN / 390))
        for k in ((1, 5, 20, 40) if h == 3 else (5, 20, 40)):
            f[f"{name}_{k}"] = prior_mean(fwd, k)
    # overnight / intraday decomposition (today's overnight move is the existing 'gap' feature)
    for k in (1, 5, 21):
        f[f"on_{k}"] = np.broadcast_to(prior_sum(r_on, k)[:, None, :] / np.sqrt(k), Cl.shape)
        f[f"id_{k}"] = np.broadcast_to(prior_sum(r_id, k)[:, None, :] / np.sqrt(k), Cl.shape)
    up_dn = ((r_on > 0) & (r_id < 0)).astype(np.float32); up_dn[~np.isfinite(r_on * r_id)] = np.nan
    dn_up = ((r_on < 0) & (r_id > 0)).astype(np.float32); dn_up[~np.isfinite(r_on * r_id)] = np.nan
    f["rev_up_dn"] = np.broadcast_to(prior_mean(up_dn, 21)[:, None, :] - 0.25, Cl.shape)
    f["rev_dn_up"] = np.broadcast_to(prior_mean(dn_up, 21)[:, None, :] - 0.25, Cl.shape)
    # first-30-minute move, known from the 10:00 bar end (slot 5) on
    c30 = Cl[:, 5]
    m30 = np.log(c30 / o_day) / sd
    after = (np.arange(S_) >= 5)[None, :, None]
    f["first30"] = np.where(after, m30[:, None, :], 0)
    f["spy_first30"] = np.where(after, m30[:, None, spy:spy + 1], 0) * np.ones((1, 1, N))
    out = np.stack([np.nan_to_num(np.clip(np.asarray(f[k], np.float32), -12, 12)) for k in FEATS], -1)
    return out


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    t0 = time.time()
    meta = np.load(OUT / "meta.npz")
    days = pd.DatetimeIndex(pd.to_datetime(meta["days"]))
    symbols = [str(s) for s in meta["symbols"]]
    sig = meta["sig"].astype(np.float32)
    D, N = len(days), len(symbols)
    spy = symbols.index("SPY")
    con = duckdb.connect(); con.execute("SET memory_limit='2GB'")
    out = np.lib.format.open_memmap(OUT / "extra_price.npy", mode="w+", dtype=np.float16,
                                    shape=(D, S, N, len(FEATS)))
    for c0 in range(0, D, CHUNK):
        c1 = min(D, c0 + CHUNK); w0 = max(0, c0 - WARM)
        g = load_grid(con, SRC, days[w0:c1], symbols)
        out[c0:c1] = features(g, sig[w0:c1], spy)[c0 - w0:].astype(np.float16)
        print(f"  {days[c0].date()}..{days[c1 - 1].date()}  {(time.time() - t0) / 60:.1f} min", flush=True)
    out.flush()
    tr = np.nonzero(days < pd.Timestamp(C.INTRA_VAL_START))[0]
    samp = np.concatenate([out[d].reshape(-1, len(FEATS)) for d in
                           np.random.default_rng(0).choice(tr, 150, replace=False)]).astype(np.float32)
    np.savez(OUT / "extra_price_meta.npz", names=np.array(FEATS), mu=samp.mean(0), sd=samp.std(0) + 1e-6)
    print(f"done {out.shape} in {(time.time() - t0) / 60:.1f} min; feature std "
          f"{dict(zip(FEATS, samp.std(0).round(2)))}", flush=True)


if __name__ == "__main__":
    main()
