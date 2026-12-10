"""Live intraday forecast from the 5-minute model.

  python src/intra_predict.py NVDA AMD             # market open: forecast from the latest 5-min bar
  python src/intra_predict.py --top 10             # most stretched / biggest predicted moves right now
  python src/intra_predict.py --at "2026-10-02 11:00" NVDA   # replay a past moment, with what actually happened

Data: Alpaca SIP bars (free plan: >15 min old) + real-time IEX bars for the last 15 minutes, with IEX
volume rescaled to consolidated volume using each stock's SIP/IEX ratio earlier in the day.
When the market is closed it replays the last session at 14:00 ET and shows the actual outcome.
"""
import argparse
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src import alpaca_fetch as AF
from src.data import device
from src.intra_build import EXTRA, MIN, S, bar_features, grid_from_df, market_features
from src.intra_data import HORIZON_NAMES, daily_context
from src.intra_model import IntradayFormer
from src.intra_train import load_cfg
from src import news_features as NF
from src import event_features as EV
from src.extra_intra import features as price_extra
from src import extra_daily as XD

ET = "America/New_York"
HMIN = [15, 30, 60, 120, None]
Q = np.array(C.QUANTILES)
MID = len(Q) // 2
COLS = ["symbol", "ts", "open", "high", "low", "close", "volume", "vwap", "trades"]


def sessions_upto(day, n):
    d = pd.DatetimeIndex(pd.to_datetime(np.load(C.DATA / "panel.npz")["dates"]))
    d = d.append(pd.bdate_range(d[-1] + pd.Timedelta(days=1), day))
    return d[d <= day][-n:]


def bars(days, symbols, end_cap, store):
    """5-min SIP bars for `days`: from the local monthly store when complete, else from the API."""
    import duckdb
    hdr, rl = AF.keys(), AF.RateLimiter(AF.REQ_PER_MIN)
    this_month = pd.Timestamp.now(tz=ET).strftime("%Y-%m")
    stored = [d for d in days if d.strftime("%Y-%m") != this_month and (store / f"{d:%Y-%m}.parquet").exists()]
    fetch = [d for d in days if d not in stored]
    frames = []
    if stored:
        lo = stored[0].tz_localize(ET).tz_convert("UTC"); hi = (stored[-1] + pd.Timedelta(days=1)).tz_localize(ET)
        frames.append(duckdb.sql(f"SELECT {', '.join(COLS)} FROM read_parquet('{store}/*.parquet') WHERE ts >= "
                                 f"'{lo.isoformat()}' AND ts < '{hi.tz_convert('UTC').isoformat()}' AND symbol IN "
                                 f"({','.join("'" + str(s) + "'" for s in symbols)})").df())
    if fetch:
        with ThreadPoolExecutor(8) as ex:
            rows = [r for rr in ex.map(lambda d: AF.fetch_day(d, symbols, hdr, rl, end_cap), fetch) for r in rr]
        frames.append(pd.DataFrame(rows, columns=COLS))
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    return df


def iex_topup(df, day, symbols, now):
    """Append the last ~15 min (missing from delayed SIP) from IEX, volume rescaled to SIP scale."""
    hdr, rl = AF.keys(), AF.RateLimiter(AF.REQ_PER_MIN)
    start = pd.Timestamp(now) - pd.Timedelta(minutes=90)
    iex = pd.DataFrame(AF.fetch_day(day, symbols, hdr, rl, pd.Timestamp(now), feed="iex", start_cap=start), columns=COLS)
    if iex.empty:
        return df, 0
    iex["ts"] = pd.to_datetime(iex.ts, utc=True)
    ov = iex.merge(df[["symbol", "ts", "volume", "trades"]], on=["symbol", "ts"], suffixes=("", "_sip"))
    ratio = (ov.assign(rv=ov.volume_sip / ov.volume.clip(lower=1), rt=ov.trades_sip / ov.trades.clip(lower=1))
             .groupby("symbol")[["rv", "rt"]].median())
    have = set(zip(df.symbol, df.ts))
    new = iex[[(s, t) not in have for s, t in zip(iex.symbol, iex.ts)]].copy()
    new = new.join(ratio, on="symbol")
    med = ratio.median()
    new["volume"] = new.volume * new.rv.fillna(med.rv)
    new["trades"] = (new.trades * new.rt.fillna(med.rt)).round()
    return pd.concat([df, new[COLS]], ignore_index=True), len(new)


NEWS_CACHE = C.DATA / "live_cache" / "news_live.parquet"
ART_COLS = ["id", "created_at", "headline", "summary", "symbols", "sent"]


def recent_articles(start, now, symbols):
    """Articles (with FinBERT sentiment) from start..now: local archive + live cache, fetching only the gap."""
    import glob
    frames = []
    months = sorted(set(pd.date_range(start.tz_convert(None).normalize(), pd.Timestamp(now).tz_convert(None), freq="D")
                        .strftime("%Y-%m")))
    for m in months:
        f, sf = C.RAW / "alpaca_news" / f"{m}.parquet", C.RAW / "alpaca_news_sent" / f"{m}.parquet"
        if f.exists() and sf.exists():
            a = pd.read_parquet(f, columns=["id", "created_at", "headline", "summary", "symbols"])
            frames.append(a.merge(pd.read_parquet(sf)[["id", "sent"]], on="id", how="left"))
    if NEWS_CACHE.exists():
        c = pd.read_parquet(NEWS_CACHE)
        frames.append(c if "summary" in c else c.assign(summary=""))
    have = pd.concat(frames, ignore_index=True).drop_duplicates("id") if frames else pd.DataFrame(columns=ART_COLS)
    have["created_at"] = pd.to_datetime(have.created_at, utc=True)
    newest = have.created_at.max() if len(have) else start
    fetch_from = max(start, newest - pd.Timedelta(hours=6))
    if pd.Timestamp(now) > fetch_from:
        from src.news_fetch import fetch_range
        rows = fetch_range(fetch_from, pd.Timestamp(now), symbols, AF.keys(), AF.RateLimiter(AF.REQ_PER_MIN))
        new = pd.DataFrame(rows, columns=["id", "created_at", "updated_at", "headline", "summary", "symbols", "author"])
        new = new[~new.id.isin(set(have.id))].drop_duplicates("id")
        if len(new):
            from src.news_sentiment import Scorer
            new["created_at"] = pd.to_datetime(new.created_at, utc=True)
            new["sent"] = Scorer()(new.headline.fillna("").str.slice(0, 300).tolist())[0]
            old = [pd.read_parquet(NEWS_CACHE)] if NEWS_CACHE.exists() else []
            cache = pd.concat(old + [new[ART_COLS]], ignore_index=True).drop_duplicates("id")
            NEWS_CACHE.parent.mkdir(exist_ok=True)
            cache.to_parquet(NEWS_CACHE, index=False)
            have = pd.concat([have, new[ART_COLS]], ignore_index=True)
        print(f"news: {len(new):,} new article(s) fetched and scored", flush=True)
    have = have[(have.created_at >= start) & (have.created_at < pd.Timestamp(now))]
    have["sent"] = have.sent.fillna(0.0)
    return have.reset_index(drop=True)


def live_news(days, symbols, now):
    """News features for `days` (same construction as training) + the underlying articles."""
    ndays = sessions_upto(days[-1], len(days) + 22)                 # extra sessions for the 20-day news baseline
    start = (ndays[0] - pd.Timedelta(days=4)).tz_localize(ET).tz_convert("UTC")
    end = min(pd.Timestamp(now), (days[-1] + pd.Timedelta(days=1)).tz_localize(ET).tz_convert("UTC"))
    df = recent_articles(start, end, symbols)
    df["w"] = 1.0 / np.sqrt(df.symbols.apply(len).clip(lower=1))
    ev = df[["created_at", "symbols", "w", "sent"]].explode("symbols").rename(columns={"symbols": "symbol"})
    ev = ev[ev.symbol.isin(set(symbols))]
    out = np.zeros((len(ndays), S, len(symbols), len(NF.NEWS_FEATS)), np.float32)
    Mn, _ = NF.build(ev, ndays, symbols, out)
    k = len(days)
    return out[-k:], Mn[-k:], df


def decide_time(at_arg, now):
    """Decision time: a requested replay moment, the last closed bar (market open), or a replay of the last
    session at 14:00 when the market is closed. Returns (at, replay)."""
    now_et = pd.Timestamp(now).tz_convert(ET)
    if at_arg:
        return pd.Timestamp(at_arg).tz_localize(ET), True
    open_ = now_et.normalize() + pd.Timedelta(hours=9, minutes=35)
    close_ = now_et.normalize() + pd.Timedelta(hours=16)
    if now_et.dayofweek < 5 and open_ <= now_et < close_:
        return (now_et - pd.Timedelta(minutes=1)).floor("5min"), False      # last bar that has closed
    last = sessions_upto(now_et.tz_localize(None).normalize() - pd.Timedelta(days=0 if now_et >= close_ else 1), 1)[-1]
    return last.tz_localize(ET) + pd.Timedelta(hours=14), True


def load_session(at, replay, now, n_sessions, need_news=True, extra_blocks=(), verbose=True):
    """Everything the intraday (and daily-extra) features need, for the n_sessions ending at `at`'s session.
    Returns a dict of raw (unstandardised) grids; nothing after `at` is visible when replaying."""
    say = print if verbose else (lambda *a, **k: None)
    slot = int((at - at.normalize() - pd.Timedelta(hours=9, minutes=30)) / pd.Timedelta(minutes=MIN)) - 1
    day = at.tz_localize(None).normalize()
    days = sessions_upto(day, n_sessions)
    symbols = [str(s) for s in np.load(C.DATA / "panel.npz")["symbols"]]
    end_cap = pd.Timestamp(now - timedelta(minutes=16))
    say(f"loading 5-min bars for {len(days)} sessions ({days[0].date()} .. {days[-1].date()})...", flush=True)
    df = bars(days, symbols, end_cap, AF.OUT)
    ex = bars(days, EXTRA, end_cap, C.RAW / "alpaca_5m_extra")
    n_iex = 0
    if not replay:
        df, n_iex = iex_topup(df, day, symbols, now)
    g = grid_from_df(df, days, symbols)
    gx = grid_from_df(ex, days, EXTRA)["Close"]
    truth = None
    if replay and 0 <= slot < S - 1:     # hide everything after the decision time (keep a copy for the outcome)
        truth = {k: v.copy() for k, v in g.items()}
        for k in g:
            g[k][-1, slot + 1:] = np.nan
        gx[-1, slot + 1:] = np.nan
    ctx, dM, sig, _ = daily_context(days, symbols)
    d = dict(at=at, replay=replay, now=now, slot=slot, day=day, days=days, symbols=symbols, g=g, gx=gx,
             truth=truth, ctx=ctx, dM=dM, sig=sig, n_iex=n_iex, Fb=bar_features(g, sig),
             Mk=market_features(g, gx, sig, days), arts=None)
    cut = now if not replay else at.tz_convert("UTC")
    if need_news:
        say("fetching and scoring recent news...", flush=True)
        nd = min(len(days), 15)
        Nw, Mn, arts = live_news(days[-nd:], symbols, cut)
        d.update(news=Nw, news_mkt=Mn, news_days=nd, arts=arts)
    if "extra_price" in extra_blocks:
        d["xp"] = price_extra(g, sig, symbols.index("SPY"))
    if "extra_events" in extra_blocks:
        say("parsing analyst / earnings events...", flush=True)
        ev_days = sessions_upto(day, 200)         # earnings recur every ~63 sessions: give events long memory
        ev_start = (ev_days[0] - pd.Timedelta(days=5)).tz_localize(ET).tz_convert("UTC")
        ev = EV.events_from_articles(recent_articles(ev_start, cut, symbols), symbols)
        # prices for the extended window: archived 5-min closes for older sessions, live bars for the recent ones
        meta = np.load(C.DATA / "intra" / "meta.npz")
        adays = pd.DatetimeIndex(pd.to_datetime(meta["days"]))
        aclose = np.load(C.DATA / "intra" / "close.npy", mmap_mode="r")
        close_ext = np.full((len(ev_days), S, len(symbols)), np.nan, np.float32)
        sig_ext = np.full((len(ev_days), len(symbols)), 0.02, np.float32)
        ai = adays.get_indexer(ev_days)
        close_ext[ai >= 0] = np.asarray(aclose[ai[ai >= 0]], np.float32)
        sig_ext[ai >= 0] = meta["sig"][ai[ai >= 0]]
        li = ev_days.get_indexer(days)
        close_ext[li] = g["Close"]
        sig_ext[li] = sig
        xe = np.zeros((len(ev_days), S, len(symbols), len(EV.FEATS)), np.float32)
        EV.build(ev, ev_days, symbols, close_ext, sig_ext, xe)
        d["xe"] = xe[li]
    if "extra_daily" in extra_blocks:      # short volume/interest, Wikipedia, CBOE, calendar (refresh: make alt-data)
        d["xd_parts"] = XD.build_daily(days, symbols)
    return d


def intraday_predict(d, runs):
    """Ensemble forecast at d['slot'] of the last session -> ret [N,H,Q], exc [N,2,Q], tim [N,2,12], live [N]."""
    meta = np.load(C.DATA / "intra" / "meta.npz")
    symbols, days, slot, L = d["symbols"], d["days"], d["slot"], 156
    t = (len(days) - 1) * S + slot
    Fb, Mk = d["Fb"], d["Mk"]
    x = Fb.reshape(-1, len(symbols), Fb.shape[-1])[t - L + 1:t + 1].transpose(1, 0, 2).astype(np.float32)
    pi = list(meta["bar_feats"]).index("present")
    x_present = x[..., pi:pi + 1]
    x = (x - meta["feat_mu"]) / meta["feat_sd"] * x_present
    mk = np.clip((Mk.reshape(-1, Mk.shape[-1])[t - L + 1:t + 1] - meta["mk_mu"]) / meta["mk_sd"], -8, 8)
    live = np.isfinite(d["g"]["Close"][-1, slot])

    def win(a, nd):
        return a.reshape(-1, len(symbols), a.shape[-1])[(nd - 1) * S + slot - L + 1:(nd - 1) * S + slot + 1]

    def norm(block, meta_file):
        em = np.load(C.DATA / "intra" / meta_file)
        return (block.transpose(1, 0, 2) - em["mu"]) / em["sd"] * x_present
    blocks, mk_news = {}, None
    if "news" in d:
        nd = d["news_days"]
        blocks["news"] = norm(win(d["news"], nd), "news_meta.npz")
        nm = np.load(C.DATA / "intra" / "news_meta.npz")
        mn = np.clip((d["news_mkt"].reshape(-1, 2)[(nd - 1) * S + slot - L + 1:(nd - 1) * S + slot + 1]
                      - nm["mn_mu"]) / nm["mn_sd"], -8, 8)
        mk_news = np.concatenate([mk, mn], -1)
    if "xp" in d:
        blocks["extra_price"] = norm(win(d["xp"], len(days)), "extra_price_meta.npz")
    if "xe" in d:
        blocks["extra_events"] = norm(win(d["xe"], len(days)), "extra_events_meta.npz")
    if "xd_parts" in d:
        blocks["extra_daily"] = norm(win(XD.to_grid(*d["xd_parts"]).astype(np.float32), len(days)), "extra_daily_meta.npz")
    is_target = np.load(C.DATA / "panel.npz")["is_target"]
    dev = device()
    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)[None]  # noqa: E731
    preds = []
    for name in runs:
        st = torch.load(C.RUNS / name / "best.pt", map_location="cpu", weights_only=False)
        tc = load_cfg(st["train_cfg"])
        parts = [x] + ([blocks["news"]] + [blocks[b] for b in tc.extra.split(",") if b] if tc.news else [])
        xi, mi = np.concatenate(parts, -1), (mk_news if tc.news else mk)
        model = IntradayFormer(xi.shape[-1], mi.shape[-1], d["ctx"].shape[-1], d["dM"].shape[-1], len(symbols),
                               len(HORIZON_NAMES), len(Q), 12, tc.model).to(dev).eval()
        model.load_state_dict(st["model"])
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type != "cpu"):
            r, e, tm = model(T(xi), T(mi), T(d["ctx"][-1].astype(np.float32)), T(d["dM"][-1]),
                             T(np.arange(len(symbols)), torch.long), T(~is_target, torch.bool), T(~live, torch.bool))
        preds.append((r.float()[0].cpu().numpy(), e.float()[0].cpu().numpy(),
                      torch.softmax(tm.float(), -1)[0].cpu().numpy()))
    return (np.mean([p[0] for p in preds], 0), np.mean([p[1] for p in preds], 0),
            np.mean([p[2] for p in preds], 0), live)


def needs(runs):
    tcs = [load_cfg(torch.load(C.RUNS / n / "best.pt", map_location="cpu", weights_only=False)["train_cfg"]) for n in runs]
    extra = max(([b for b in tc.extra.split(",") if b] for tc in tcs), key=len)
    return any(tc.news for tc in tcs), extra


def intraday_rows(d, ret, exc, tim, live, pick):
    symbols, slot, sd, at = d["symbols"], d["slot"], d["sig"][-1], d["at"]
    c0 = d["g"]["Close"][-1, slot]
    mins = [h if h else (S - 1 - slot) * MIN for h in HMIN]
    r30 = d["Fb"][-1, max(0, slot - 5):slot + 1, :, 0].sum(0) / np.sqrt(6)
    rows = []
    for i in pick:
        if not live[i]:
            print(f"{symbols[i]}: no bar at this time, skipped"); continue
        row = {"symbol": symbols[i], "price": c0[i], "last30m σ": r30[i]}
        for j, (h, mn) in enumerate(zip(HORIZON_NAMES, mins)):
            if mn <= 0:
                continue
            q = ret[i, j] * sd[i] * np.sqrt(mn / 390)
            row[f"{h}"] = c0[i] * np.exp(q[MID])
            row[f"{h} 80%"] = f"{c0[i] * np.exp(q[0]):.2f}-{c0[i] * np.exp(q[-1]):.2f}"
            row[f"{h} P(up)"] = float(1 - np.interp(0.0, q, Q, left=0.0, right=1.0))
        k = sd[i] * np.sqrt(60 / 390)
        row["next-hr high"] = c0[i] * np.exp(exc[i, 0, MID] * k)
        row["high @"] = (at + pd.Timedelta(minutes=5 * (int(tim[i, 0].argmax()) + 1))).strftime("%H:%M")
        row["next-hr low"] = c0[i] * np.exp(exc[i, 1, MID] * k)
        row["low @"] = (at + pd.Timedelta(minutes=5 * (int(tim[i, 1].argmax()) + 1))).strftime("%H:%M")
        if d["truth"] is not None:
            tc_ = d["truth"]["Close"][-1]
            for h, mn in zip(HORIZON_NAMES, mins):
                if mn > 0 and h in ("30m", "1h", "close"):
                    row[f"actual {h}"] = tc_[min(S - 1, slot + mn // MIN), i]
            w = slice(slot + 1, min(S, slot + 13))
            row["actual hi"] = np.nanmax(d["truth"]["High"][-1, w, i])
            row["actual lo"] = np.nanmin(d["truth"]["Low"][-1, w, i])
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--run", default="intra_news2", help="run name, or comma-separated runs to ensemble")
    ap.add_argument("--at", default=None, help='replay a past moment, e.g. "2026-10-02 11:00" (ET)')
    ap.add_argument("--top", type=int, default=0)
    args = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    now = datetime.now(timezone.utc)
    at, replay = decide_time(args.at, now)
    if replay and not args.at:
        print(f"market closed: replaying the last session at {at:%Y-%m-%d %H:%M} ET (actual outcome shown)")
    runs = args.run.split(",")
    need_news, extra = needs(runs)
    d = load_session(at, replay, now, 62 if extra else 15, need_news, extra)
    if not 0 <= d["slot"] < S - 1:
        sys.exit("pick a time between 09:35 and 15:55 ET")
    ret, exc, tim, live = intraday_predict(d, runs)
    panel = np.load(C.DATA / "panel.npz")
    symbols = d["symbols"]
    if args.tickers:
        pick = [symbols.index(s.upper()) for s in args.tickers if s.upper() in symbols]
    elif args.top:
        ok = np.nonzero(live & panel["is_target"])[0]
        order = ok[np.argsort(ret[ok, HORIZON_NAMES.index("1h"), MID])]
        pick = list(order[-args.top:][::-1]) + list(order[:args.top])
    else:
        pick = [i for i in np.nonzero(live & panel["is_trended"])[0]][:25]
    rows = intraday_rows(d, ret, exc, tim, live, pick)
    print(f"\nIntraday forecast at {at:%Y-%m-%d %H:%M} ET{' (REPLAY)' if replay else ''} | model: {args.run}"
          + (f" | {d['n_iex']} latest bars from IEX (volume rescaled)" if d["n_iex"] else "")
          + (f" | {len(d['arts']):,} news articles" if d.get("arts") is not None else ""))
    print("'last30m σ' = how stretched the last 30 minutes were, in units of the stock's normal 30-min move.\n")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nProbabilistic estimates, not trading advice. The 15-minute SIP delay is bridged with IEX prices.")


if __name__ == "__main__":
    main()
