"""Training pairs for the news-reading model: (article, stock) -> what the stock did *after* the article.

For each article tagging <= 9 universe stocks (roundups dropped), one row per tagged stock (ETFs excluded):
  visible at   the first 5-min bar end >= created_at + 1 min (overnight/weekend articles: the next open)
  inputs       text = "TICKER. headline. summary"
               pre30   stock's last-30-min move before the article (vs SPY, in normal-move units)
               preday  move since the previous close (in-session) / previous day's move (overnight)
               tod, overnight flag, log #stocks tagged, log daily volatility, day of week
  labels       (all relative to SPY, divided by the stock's normal move over that window, clipped at +-8)
               imm     in-session: next 30 min.  overnight: previous close -> 09:35 (the gap reaction)
               drift   from the end of `imm` to today's close (does the reaction keep going or fade?)
               nextday next session's close vs today's close
Split by article date: train < 2024, val 2024, test >= 2025 (same as the intraday model).
Output: data/news_model/pairs.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.news_features import place

S = 78
OUT = C.DATA / "news_model"
MAX_TAGS = 9


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    meta = np.load(C.DATA / "intra" / "meta.npz")
    days = pd.DatetimeIndex(pd.to_datetime(meta["days"]))
    symbols = [str(s) for s in meta["symbols"]]
    sig = meta["sig"].astype(np.float32)                                  # [D, N] daily vol at previous close
    close = np.load(C.DATA / "intra" / "close.npy", mmap_mode="r")
    D, N = sig.shape
    is_target = np.load(C.DATA / "panel.npz")["is_target"]
    spy = symbols.index("SPY")

    news = pd.concat([pd.read_parquet(f, columns=["id", "created_at", "headline", "summary", "symbols"])
                      for f in sorted((C.RAW / "alpaca_news").glob("*.parquet"))]).drop_duplicates("id")
    sent = pd.concat([pd.read_parquet(f) for f in sorted((C.RAW / "alpaca_news_sent").glob("*.parquet"))])
    news = news.merge(sent.drop_duplicates("id")[["id", "sent"]], on="id", how="left")
    news["ntags"] = news.symbols.apply(len)
    news = news[(news.ntags >= 1) & (news.ntags <= MAX_TAGS)]
    ev = news.explode("symbols").rename(columns={"symbols": "symbol"})
    si_all = pd.Index(symbols).get_indexer(ev.symbol)
    ev = ev[(si_all >= 0)]
    ev = ev[is_target[pd.Index(symbols).get_indexer(ev.symbol)]]
    di, slot, ok = place(ev[["created_at"]], days)
    ev = ev[ok].copy()
    ev["di"], ev["slot"] = di, slot
    ev = ev[(ev.di >= 2) & (ev.di < D - 1)]                                 # need two previous and a next session
    si = pd.Index(symbols).get_indexer(ev.symbol)
    d = ev.di.to_numpy(); s = ev.slot.to_numpy()
    print(f"{len(news):,} articles (<= {MAX_TAGS} tags) -> {len(ev):,} (article, stock) pairs", flush=True)

    # per-day helpers: last valid bar close per (day, stock)
    C3 = np.asarray(close, dtype=np.float32)                               # [D, S, N]  (~0.45 GB)
    present = np.isfinite(C3)
    last_slot = np.where(present.any(1), S - 1 - np.argmax(present[:, ::-1], 1), -1)       # [D, N]
    day_close = np.take_along_axis(C3, np.clip(last_slot, 0, S - 1)[:, None, :], 1)[:, 0]  # [D, N]
    day_close[last_slot < 0] = np.nan

    def px(dd, ss, nn):
        return C3[dd, np.clip(ss, 0, S - 1), nn]

    def rel(d0, d1, ss0, ss1, nn):
        """Stock log return minus SPY's, from (day d0, slot ss0) to (day d1, slot ss1).
        Slot -1 means the previous session's close."""
        def p(dd_, ss_, n_):
            return np.where(ss_ < 0, day_close[dd_ - 1, n_], px(dd_, ss_, n_))
        m = np.full_like(nn, spy)
        return np.log(p(d1, ss1, nn) / p(d0, ss0, nn)) - np.log(p(d1, ss1, m) / p(d0, ss0, m))

    ls = last_slot[d, si]
    sd = sig[d, si]
    overnight = s < 0
    # immediate reaction
    end_imm = np.where(overnight, 0, np.minimum(s + 6, ls))
    imm_mins = np.where(overnight, 0, (end_imm - s) * 5)
    imm_raw = rel(d, d, np.where(overnight, -1, s), end_imm, si)
    imm_scale = np.where(overnight, sd * np.sqrt(0.5), sd * np.sqrt(np.maximum(imm_mins, 5) / 390))
    # drift: end of imm -> today's close
    drift_raw = rel(d, d, end_imm, ls, si)
    drift_scale = sd * np.sqrt(np.maximum((ls - end_imm) * 5, 5) / 390)
    # next day: today's close -> next session's close
    nxt_raw = (np.log(day_close[d + 1, si] / day_close[d, si])
               - np.log(day_close[d + 1, spy] / day_close[d, spy]))
    # context before the article
    lp = last_slot[d - 1, si]
    pre30 = np.where(overnight,
                     rel(d - 1, d - 1, np.maximum(lp - 6, 0), lp, si),          # last 30 min of the previous session
                     rel(d, d, np.maximum(s - 6, 0), s, si)) / (sd * np.sqrt(30 / 390))
    prev_day = (np.log(day_close[d - 1, si] / day_close[d - 2, si])
                - np.log(day_close[d - 1, spy] / day_close[d - 2, spy]))
    preday = np.where(overnight, prev_day, rel(d, d, -1, s, si)) / sd

    lab = lambda r, k: np.clip(r / k, -8, 8)  # noqa: E731
    df = pd.DataFrame({
        "id": ev.id.to_numpy(), "symbol": ev.symbol.to_numpy(), "created_at": ev.created_at.to_numpy(),
        "day": days[d].to_numpy(), "slot": s,
        "text": (ev.symbol + ". " + ev.headline.fillna("").str.strip()
                 + np.where(ev.summary.fillna("").str.len() > 0, ". " + ev.summary.fillna("").str.strip(), "")).to_numpy(),
        "pre30": np.clip(pre30, -8, 8), "preday": np.clip(preday, -8, 8),
        "tod": np.where(overnight, 0.0, (s + 1) / S), "overnight": overnight.astype(np.float32),
        "log_tags": np.log(ev.ntags.to_numpy().astype(np.float32)), "log_sig": np.log(sd),
        "dow": days[d].dayofweek.to_numpy(), "finbert": ev.sent.fillna(0).to_numpy(np.float32),
        "w": 1 / np.sqrt(ev.ntags.to_numpy().astype(np.float32)),
        "imm": lab(imm_raw, imm_scale), "drift": lab(drift_raw, drift_scale), "nextday": lab(nxt_raw, sd),
    })
    df["split"] = np.where(df.day < pd.Timestamp(C.INTRA_VAL_START), "train",
                           np.where(df.day < pd.Timestamp(C.INTRA_TEST_START), "val", "test"))
    ok = np.isfinite(df[["imm", "drift", "nextday", "pre30", "preday", "log_sig"]]).all(1)
    print(f"dropped {int((~ok).sum()):,} pairs with missing prices", flush=True)
    df = df[ok].reset_index(drop=True)
    df.to_parquet(OUT / "pairs.parquet", index=False)
    print(df.split.value_counts().to_dict(), f"| {(time.time() - t0) / 60:.1f} min", flush=True)
    print("label std:", df[["imm", "drift", "nextday"]].std().round(3).to_dict(),
          "| FinBERT-sentiment IC (train):",
          {k: round(df[df.split == "train"][["finbert", k]].corr(method="spearman").iloc[0, 1], 4)
           for k in ["imm", "drift", "nextday"]})


if __name__ == "__main__":
    main()
