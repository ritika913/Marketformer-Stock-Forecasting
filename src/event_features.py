"""Structured events parsed from Benzinga headlines -> data/intra/extra_events.npy [D, S, N, F].

Benzinga writes analyst actions and earnings results in fixed formats, e.g.
  "Jefferies Upgrades Wells Fargo to Buy, Raises Price Target to $38"
  "Barclays Maintains Equal-Weight on Netflix, Lowers Price Target to $475"
  "Lockheed Martin Q4 Adj. EPS $7.79 Beats $7.39 Estimate, Sales $19.00B Beat $18.27B Estimate"
Each event counts from 1 minute after publication (same placement as the news features).

Per stock and bar:
  an_up_today, an_dn_today        upgrades / downgrades since the previous close (incl. pre-market)
  an_net_5d                       net upgrades minus downgrades over the previous 5 sessions
  init_today                      initiations today, signed by the initial rating (+1 buy, 0 hold, -1 sell)
  pt_up_today, pt_dn_today        price-target raises / cuts today
  pt_gap                          latest price target / price at that time - 1 (last 20 sessions, decaying)
  eps_surprise, sales_surprise    latest reported EPS / sales vs the estimate (decaying over ~60 sessions)
  earn_today                      an earnings result was published since the previous close
  days_since_earn                 sessions since the last earnings headline (log scale, capped)
  days_to_next_earn               ~63 sessions after the last earnings minus elapsed (estimated from past only)
  guide_today, guide_tone         guidance headlines today and their mean FinBERT tone
"""
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.news_features import place

S = 78
OUT = C.DATA / "intra"
FEATS = ["an_up_today", "an_dn_today", "an_net_5d", "init_today", "pt_up_today", "pt_dn_today", "pt_gap",
         "eps_surprise", "sales_surprise", "earn_today", "days_since_earn", "days_to_next_earn",
         "guide_today", "guide_tone"]
BUY = r"(Strong Buy|Buy|Outperform|Overweight|Positive|Accumulate|Add|Market Outperform|Sector Outperform|Top Pick)"
HOLD = r"(Neutral|Hold|Equal[- ]Weight|Market Perform|Sector Perform|In-Line|Peer Perform|Sector Weight|Mixed)"
SELL = r"(Sell|Underperform|Underweight|Negative|Reduce|Market Underperform|Sector Underperform|Strong Sell)"
NUM = r"\$?(-?\(?[\d,]*\.?\d+\)?)\s*([KMB])?"


def money(s, unit):
    v = float(s.replace(",", "").replace("(", "-").replace(")", ""))
    return v * {"K": 1e3, "M": 1e6, "B": 1e9}.get(unit or "", 1)


def rating_sign(text):
    if re.search(BUY, text, re.I):
        return 1
    if re.search(SELL, text, re.I):
        return -1
    return 0


def parse(h):
    """One headline -> dict of event fields (empty if nothing structured)."""
    e = {}
    if re.search(r"\bUpgrades?\b", h):
        e["up"] = 1
    if re.search(r"\bDowngrades?\b", h):
        e["dn"] = 1
    m = re.search(r"\b(Initiates|Assumes|Resumes)\b.*?with (.+?) Rating", h)
    if m:
        e["init"] = rating_sign(m.group(2))
    if "Raises Price Target" in h:
        e["pt_up"] = 1
    if "Lowers Price Target" in h:
        e["pt_dn"] = 1
    m = re.search(r"Price Target (?:to|of) \$([\d,]+\.?\d*)", h) or re.search(r"Maintains \$([\d,]+\.?\d*) Price Target", h)
    if m:
        e["pt"] = float(m.group(1).replace(",", ""))
    m = re.search(r"EPS " + NUM + r"\s+(Beats|Misses|In-Line|In Line|Up|Down)[^$]*?" + NUM + r"\s+Est", h)
    if m:
        a, est = money(m.group(1), None), money(m.group(4), None)
        e["eps"] = np.clip((a - est) / max(abs(est), 0.05), -2, 2)
    m = re.search(r"Sales " + NUM + r"\s+(Beat|Miss|In-Line|In Line|Up|Down)[^$]*?" + NUM + r"\s+Est", h)
    if m:
        a, est = money(m.group(1), m.group(2)), money(m.group(4), m.group(5))
        if est:
            e["sales"] = np.clip(a / est - 1, -0.5, 0.5)
    if "eps" in e or "sales" in e or re.search(r"\bQ[1-4]\b.*\b(EPS|Earnings|Results)\b", h):
        e["earn"] = 1
    if re.search(r"\bGuidance\b|\b(Sees|Raises|Lowers|Cuts|Reaffirms)\b.*\b(EPS|Sales|Revenue|Outlook|Guidance)\b", h):
        e["guide"] = 1
    return e


def load_events(symbols):
    news = pd.concat([pd.read_parquet(f, columns=["id", "created_at", "headline", "symbols"])
                      for f in sorted((C.RAW / "alpaca_news").glob("*.parquet"))]).drop_duplicates("id")
    sent = pd.concat([pd.read_parquet(f) for f in sorted((C.RAW / "alpaca_news_sent").glob("*.parquet"))])
    news = news.merge(sent.drop_duplicates("id")[["id", "sent"]], on="id", how="left")
    return events_from_articles(news, symbols)


def events_from_articles(news, symbols):
    news = news[news.symbols.apply(len).between(1, 2)].copy()          # structured events tag 1-2 stocks
    parsed = news.headline.fillna("").map(parse)
    keep = parsed.map(bool)
    news, parsed = news[keep], parsed[keep]
    ev = pd.concat([news[["created_at", "symbols", "sent"]].reset_index(drop=True),
                    pd.DataFrame(list(parsed)).reset_index(drop=True)], axis=1)
    ev = ev.explode("symbols").rename(columns={"symbols": "symbol"})
    return ev[ev.symbol.isin(set(symbols))].reset_index(drop=True)


def build(ev, days, symbols, close, sig, out):
    """Fill out[D, S, N, F] from parsed events. close: [D, S, N] prices, sig: [D, N] daily vol."""
    D, N = len(days), len(symbols)
    di, slot, ok = place(ev[["created_at"]], days)
    ev = ev[ok].reset_index(drop=True)
    di, slot = di.astype(np.int64), slot.astype(np.int64)
    si = pd.Index(symbols).get_indexer(ev.symbol)
    col = lambda c: ev[c].to_numpy(np.float32) if c in ev else np.full(len(ev), np.nan, np.float32)  # noqa: E731
    present = np.isfinite(close)
    last = np.where(present.any(1), S - 1 - np.argmax(present[:, ::-1], 1), 0)
    day_close = np.take_along_axis(close, last[:, None, :], 1)[:, 0]
    p0 = np.where(slot >= 0, close[di, np.maximum(slot, 0), si],
                  day_close[np.maximum(di - 1, 0), si])                   # price when the event became visible
    slot0 = np.maximum(slot, 0)                                          # overnight events visible from bar 0

    def grid(values, how="sum"):
        """Event values -> [D*S, N] at the bar they become visible (sum, or last value)."""
        g = np.zeros((D * S, N), np.float32) if how == "sum" else np.full((D * S, N), np.nan, np.float32)
        m = np.isfinite(values)
        idx = di[m] * S + slot0[m]
        if how == "sum":
            np.add.at(g, (idx, si[m]), values[m])
        else:
            order = np.argsort(idx, kind="stable")
            g[idx[order], si[m][order]] = values[m][order]
        return g

    def today_cum(g):
        return np.cumsum(g.reshape(D, S, N), 1).reshape(D * S, N)

    def ffill_decay(g, half_life_bars):
        """Latest value carried forward, decaying with time since it was set."""
        df = pd.DataFrame(g)
        val = df.ffill().to_numpy()
        t = np.where(np.isfinite(g), np.arange(D * S)[:, None], np.nan)
        age = np.arange(D * S)[:, None] - pd.DataFrame(t).ffill().to_numpy()
        return np.nan_to_num(val * np.exp(-np.log(2) * age / half_life_bars))

    up, dn = grid(col("up")), grid(col("dn"))
    net = (up - dn).reshape(D, S, N).sum(1)                               # per day
    net5 = pd.DataFrame(net).rolling(5, min_periods=1).sum().shift(1).fillna(0).to_numpy()
    pt_gap = np.log(np.clip(col("pt") / p0, 0.2, 5))
    earn = grid(col("earn"))
    earn_day = (earn.reshape(D, S, N).sum(1) > 0)
    # sessions since the last earnings headline (as of each bar: today counts once it is visible)
    t_earn = np.where(earn > 0, np.arange(D * S)[:, None] // S, np.nan)
    last_earn = pd.DataFrame(t_earn).ffill().to_numpy()
    since = (np.arange(D * S)[:, None] // S) - last_earn
    guide = grid(col("guide"))
    tone = grid(np.where(np.isfinite(col("guide")), col("sent"), np.nan))
    f = {
        "an_up_today": np.log1p(today_cum(up)), "an_dn_today": np.log1p(today_cum(dn)),
        "an_net_5d": np.repeat(np.clip(net5, -5, 5), S, axis=0),
        "init_today": today_cum(grid(col("init"))),
        "pt_up_today": np.log1p(today_cum(grid(col("pt_up")))), "pt_dn_today": np.log1p(today_cum(grid(col("pt_dn")))),
        "pt_gap": ffill_decay(grid(pt_gap, "last"), 20 * S),
        "eps_surprise": ffill_decay(grid(col("eps"), "last"), 60 * S),
        "sales_surprise": ffill_decay(grid(col("sales"), "last"), 60 * S) * 4,
        "earn_today": np.log1p(today_cum(earn)),
        "days_since_earn": np.where(np.isfinite(since), np.log1p(np.minimum(since, 120)) / np.log(121), 1.0),
        "days_to_next_earn": np.where(np.isfinite(since), np.clip(63 - since, -20, 63) / 63, 0.0),
        "guide_today": np.log1p(today_cum(guide)),
        "guide_tone": np.where(today_cum(guide) > 0, today_cum(np.nan_to_num(tone)) / np.maximum(today_cum(guide), 1), 0),
    }
    del earn_day
    for k, name in enumerate(FEATS):
        out[..., k] = np.nan_to_num(np.clip(f[name], -12, 12)).reshape(D, S, N).astype(out.dtype)
    return ev


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    t0 = time.time()
    meta = np.load(OUT / "meta.npz")
    days = pd.DatetimeIndex(pd.to_datetime(meta["days"]))
    symbols = [str(s) for s in meta["symbols"]]
    close = np.asarray(np.load(OUT / "close.npy", mmap_mode="r"), dtype=np.float32)
    ev = load_events(symbols)
    counts = {k: int(ev[k].notna().sum()) for k in ["up", "dn", "init", "pt_up", "pt_dn", "pt", "eps", "sales", "earn", "guide"] if k in ev}
    print(f"{len(ev):,} structured (event, stock) rows: {counts}", flush=True)
    D, N = len(days), len(symbols)
    out = np.lib.format.open_memmap(OUT / "extra_events.npy", mode="w+", dtype=np.float16, shape=(D, S, N, len(FEATS)))
    CH = 64                                   # stocks per chunk (each feature is [D*S, chunk])
    for c0 in range(0, N, CH):
        c1 = min(N, c0 + CH)
        sub = ev[ev.symbol.isin(symbols[c0:c1])]
        blk = np.zeros((D, S, c1 - c0, len(FEATS)), np.float32)
        build(sub, days, symbols[c0:c1], close[:, :, c0:c1], meta["sig"][:, c0:c1], blk)
        out[:, :, c0:c1] = blk.astype(np.float16)
    out.flush()
    tr = np.nonzero(days < pd.Timestamp(C.INTRA_VAL_START))[0]
    samp = np.concatenate([out[d].reshape(-1, len(FEATS)) for d in
                           np.random.default_rng(0).choice(tr, 150, replace=False)]).astype(np.float32)
    np.savez(OUT / "extra_events_meta.npz", names=np.array(FEATS), mu=samp.mean(0), sd=samp.std(0) + 1e-6)
    print(f"done {out.shape} in {(time.time() - t0) / 60:.1f} min | nonzero share "
          f"{dict(zip(FEATS, (samp != 0).mean(0).round(3)))}", flush=True)


if __name__ == "__main__":
    main()
