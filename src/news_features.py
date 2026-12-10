"""News features on the 5-minute grid -> data/intra/news.npy [day, slot, symbol, 10] + news_meta.npz.

An article counts only from 1 minute after its *created_at* (never updated_at). Articles tagging many
symbols (market roundups, "top movers" lists) are down-weighted by 1/sqrt(#symbols tagged).
Articles published outside the session (after 16:00, overnight, weekends) form an "overnight"
bucket for the next session.

Per stock and bar (as of the bar's end):
  n_5m, n_30m, n_2h        log1p(weighted article count in the window)
  n_overnight              log1p(weighted count since the previous session's close)
  n_today                  log1p(overnight + today so far)
  abnormal                 log1p(today so far) - log1p(average full-day count over the previous 20 sessions)
  since_last               log1p(bars since the last article) / log(391)
  sent_2h, sent_today      weighted mean FinBERT sentiment (pos - neg) in the window (0 if no news)
  sent_last                sentiment of the latest article, decayed by exp(-bars since / 78)
Market-level [day, slot, 2]: log1p(universe-wide weighted count in the last 30 min), mean sentiment (2h).
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

S, MIN = 78, 5
NEWS_FEATS = ["n_5m", "n_30m", "n_2h", "n_overnight", "n_today", "abnormal", "since_last", "sent_2h",
              "sent_today", "sent_last"]
LAG = pd.Timedelta(minutes=1)


def load_events(symbols):
    news = pd.concat([pd.read_parquet(f) for f in sorted((C.RAW / "alpaca_news").glob("*.parquet"))])
    news = news.drop_duplicates("id")
    sent = pd.concat([pd.read_parquet(f) for f in sorted((C.RAW / "alpaca_news_sent").glob("*.parquet"))])
    news = news.merge(sent.drop_duplicates("id"), on="id", how="left")
    news["sent"] = news.sent.fillna(0.0)
    news["w"] = 1.0 / np.sqrt(news.symbols.apply(len).clip(lower=1))
    ev = news[["created_at", "symbols", "w", "sent"]].explode("symbols")
    ev = ev[ev.symbols.isin(set(symbols))]
    return ev.rename(columns={"symbols": "symbol"}), len(news)


def place(ev, days):
    """Map each event to (day index, slot); slot -1 = overnight bucket of that session."""
    v = (ev.created_at + LAG).dt.tz_convert("America/New_York")
    date = pd.DatetimeIndex(v.dt.tz_localize(None).dt.normalize())
    mins = (v.dt.hour * 60 + v.dt.minute + v.dt.second / 60).to_numpy() - (9 * 60 + 30)
    di = days.searchsorted(date)                                    # same date if a session, else next session
    is_session = (di < len(days)) & (days[np.minimum(di, len(days) - 1)] == date)
    after_close = is_session & (mins > S * MIN)
    di = np.where(after_close, di + 1, di)                          # after 16:00 -> next session's overnight
    in_sess = is_session & (mins > 0) & (mins <= S * MIN)
    slot = np.where(in_sess, np.ceil(mins / MIN).astype(int) - 1, -1)
    ok = di < len(days)
    return di[ok], slot[ok], ok


def roll(a, k):
    """Trailing sum over k steps along axis 0."""
    c = np.cumsum(a, 0)
    out = c.copy()
    out[k:] = c[k:] - c[:-k]
    return out


def build(ev, days, symbols, out, verbose=False, t0=None):
    """Write the per-stock news features for `days` into out [D, S, N, F]; return market features [D, S, 2]."""
    t0 = t0 or time.time()
    D, N = len(days), len(symbols)
    di, slot, ok = place(ev, days)
    ev = ev[ok]
    si = pd.Index(symbols).get_indexer(ev.symbol)
    w, sw = ev.w.to_numpy(np.float32), (ev.w * ev.sent).to_numpy(np.float32)
    di, slot = di.astype(np.int64), slot.astype(np.int64)
    sess = slot >= 0
    tot_E = np.zeros(D * S, np.float64); tot_SE = np.zeros(D * S, np.float64)
    has_news = 0.0
    CH = 32                                     # stocks per chunk: keeps peak RAM well under 1 GB
    for c0 in range(0, N, CH):
        c1 = min(N, c0 + CH); n = c1 - c0
        sel = (si >= c0) & (si < c1)
        j = si - c0
        E = np.zeros((D * S, n), np.float32); SE = np.zeros((D * S, n), np.float32)
        m_ = sel & sess
        np.add.at(E, (di[m_] * S + slot[m_], j[m_]), w[m_]); np.add.at(SE, (di[m_] * S + slot[m_], j[m_]), sw[m_])
        O = np.zeros((D, n), np.float32); SO = np.zeros((D, n), np.float32)
        m_ = sel & ~sess
        np.add.at(O, (di[m_], j[m_]), w[m_]); np.add.at(SO, (di[m_], j[m_]), sw[m_])

        cum_today = np.cumsum(E.reshape(D, S, n), 1) + O[:, None, :]
        prior = pd.DataFrame(cum_today[:, -1, :]).rolling(20, min_periods=5).mean().shift(1).fillna(0).to_numpy()
        Ev = E.reshape(D, S, n).copy(); Ev[:, 0, :] += O; Ev = Ev.reshape(D * S, n)
        SEv = SE.reshape(D, S, n).copy(); SEv[:, 0, :] += SO; SEv = SEv.reshape(D * S, n)
        tot_E += Ev.sum(1); tot_SE += SEv.sum(1)
        t_idx = np.arange(D * S, dtype=np.int32)[:, None]
        last = np.maximum.accumulate(np.where(Ev > 0, t_idx, -1), 0)
        since = np.where(last >= 0, t_idx - last, 10 ** 6).astype(np.float32)
        last_sent = pd.DataFrame(np.where(Ev > 0, SEv / np.maximum(Ev, 1e-6), np.nan)).ffill().fillna(0).to_numpy()
        e2h, s2h = roll(Ev, 24), roll(SEv, 24)
        feats = {
            "n_5m": np.log1p(E),
            "n_30m": np.log1p(roll(Ev, 6)),
            "n_2h": np.log1p(e2h),
            "n_overnight": np.log1p(np.broadcast_to(O[:, None, :], (D, S, n))).reshape(D * S, n),
            "n_today": np.log1p(cum_today).reshape(D * S, n),
            "abnormal": (np.log1p(cum_today) - np.log1p(prior[:, None, :])).reshape(D * S, n),
            "since_last": np.log1p(np.minimum(since, 390)) / np.log(391),
            "sent_2h": np.where(e2h > 0, s2h / np.maximum(e2h, 1e-6), 0),
            "sent_today": ((np.cumsum(SE.reshape(D, S, n), 1) + SO[:, None, :]) /
                           np.maximum(cum_today, 1e-6) * (cum_today > 0)).reshape(D * S, n),
            "sent_last": last_sent * np.exp(-np.minimum(since, 10 ** 4) / 78),
        }
        blk = np.stack([np.clip(feats[k], -12, 12) for k in NEWS_FEATS], -1).reshape(D, S, n, -1)
        out[:, :, c0:c1, :] = blk.astype(np.float16)
        has_news += (cum_today[:, -1] > 0).sum()
        if verbose:
            print(f"  stocks {c0}-{c1} done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    # market-level news intensity / tone
    tot30 = roll(tot_E, 6)
    mood = roll(tot_SE, 24) / np.maximum(roll(tot_E, 24), 1e-6)
    Mn = np.stack([np.log1p(tot30), mood], -1).reshape(D, S, 2).astype(np.float32)
    return Mn, has_news / (D * N)



def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    t0 = time.time()
    meta = np.load(C.DATA / "intra" / "meta.npz")
    days = pd.DatetimeIndex(pd.to_datetime(meta["days"]))
    symbols = [str(s) for s in meta["symbols"]]
    D, N = len(days), len(symbols)
    ev, n_articles = load_events(symbols)
    print(f"{n_articles:,} articles -> {len(ev):,} (article, stock) events in the universe", flush=True)
    out = np.lib.format.open_memmap(C.DATA / "intra" / "news.npy", mode="w+", dtype=np.float16,
                                    shape=(D, S, N, len(NEWS_FEATS)))
    Mn, has = build(ev, days, symbols, out, verbose=True, t0=t0)
    out.flush()
    tr = np.nonzero(days < pd.Timestamp(C.INTRA_VAL_START))[0]
    samp = np.concatenate([out[d].reshape(-1, len(NEWS_FEATS)) for d in
                           np.random.default_rng(0).choice(tr, min(200, len(tr)), replace=False)]).astype(np.float32)
    mu, sd = samp.mean(0), samp.std(0) + 1e-6
    mtr = Mn[tr].reshape(-1, 2)
    np.savez(C.DATA / "intra" / "news_meta.npz", names=np.array(NEWS_FEATS), mu=mu, sd=sd, Mn=Mn,
             mn_mu=mtr.mean(0), mn_sd=mtr.std(0) + 1e-6)
    print(f"news features {out.shape} in {(time.time() - t0) / 60:.1f} min | stock-days with news: {has:.1%} | "
          f"feature means {dict(zip(NEWS_FEATS, mu.round(3)))}", flush=True)


if __name__ == "__main__":
    main()
