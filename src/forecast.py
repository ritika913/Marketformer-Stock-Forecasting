"""One forecast that does it all, for any tickers in the 527-symbol universe.

  python src/forecast.py NVDA AMD AAPL
  python src/forecast.py --top 15                 # strongest 5-day calls (up and down) across the universe
  python src/forecast.py --at "2026-10-02 11:00" NVDA   # replay: the intraday part at a past moment

Three models, each used where it has a measured edge (2025-26 test, never used for training or selection):
  intraday   next 15 min .. close, next-hour high/low     (intra_news2: rank IC 0.035 at 15 min)
  news       overnight news -> the next opening move      (news_model: IC 0.165, 64% direction on strong calls)
  daily      next 1 / 5 / 20 trading days                 (daily ensemble: rank IC 0.036 / 0.070 / 0.12)
Numbers are % moves with 80% ranges. They are probabilistic estimates with a small statistical edge.
"""
import argparse
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src import daily_extra as DX
from src import intra_predict as IP
from src.data import device
from src.intra_build import S
from src.live import build_inputs
from src.model import MarketFormer
from src.train import load_tc

ET = "America/New_York"
IP_GAP = None   # index of the 'gap' bar feature (set in main)
Q = np.array(C.QUANTILES)
MID = len(Q) // 2
H_DAILY = np.array(C.HORIZONS)


def p_up(q):
    return float(1 - np.interp(0.0, q, Q, left=0.0, right=1.0))


# ---------------------------------------------------------------- daily part
def daily_extra_window(dates, d, symbols):
    """Standardised daily-extra rows for `dates`: stored archive rows, plus rows rebuilt from the live session
    grids (same construction as the archive, via daily_extra.rows_from_blocks) for days after the archive."""
    arc = np.load(C.DATA / "daily_extra.npz")
    fdates = pd.DatetimeIndex(pd.to_datetime(np.load(C.DATA / "features.npz")["dates"]))
    out = np.zeros((len(dates), len(symbols), arc["Xe"].shape[-1]), np.float32)
    idx = fdates.get_indexer(dates)
    have = idx >= 0
    out[have] = arc["Xe"][idx[have]].astype(np.float32)
    meta = np.load(C.DATA / "intra" / "meta.npz")
    bf = list(meta["bar_feats"])
    pnames = list(np.load(C.DATA / "intra" / "extra_price_meta.npz")["names"])
    pidx = [pnames.index(k) for k in DX.PRICE_KEEP]
    st, mk, cal = d["xd_parts"]
    nd = d["news_days"]
    cal_ev = pd.read_parquet(C.RAW / "alt" / "calendar.parquet")
    macro = set(cal_ev[cal_ev.event != "fomc"].date); fomc = set(cal_ev[cal_ev.event == "fomc"].date)
    rebuilt = 0
    for k, day in enumerate(dates):
        if have[k] and day <= fdates[-1]:
            continue
        i = d["days"].get_indexer([day])[0]
        ni = i - (len(d["days"]) - nd)
        # days up to the daily model's last close are complete; only a replayed day is cut off mid-session
        if i < 0 or ni < 0 or (d["replay"] and day == d["day"]):
            continue
        nxt = IP.sessions_upto(day + pd.Timedelta(days=10), 30)
        nxt = nxt[nxt > day][0]
        raw = DX.rows_from_blocks(st[i:i + 1], mk[i:i + 1], cal[i:i + 1], d["xe"][i:i + 1, DX.LAST],
                                  d["news"][ni:ni + 1, DX.LAST], d["xp"][i:i + 1, DX.LAST][..., pidx],
                                  d["Fb"][i:i + 1].astype(np.float32), bf,
                                  np.array([[nxt in macro, nxt in fomc]], np.float32))
        out[k] = DX.standardize(raw, arc["mu"], arc["sd"])[0]
        rebuilt += 1
    return out, rebuilt


def daily_forecast(runs, d, symbols, dev):
    tcs = {r: load_tc(torch.load(C.RUNS / r / "best.pt", map_location="cpu", weights_only=False)["train_cfg"]) for r in runs}
    lookback = next(iter(tcs.values())).model.lookback
    inp = build_inputs(lookback, live=True)
    X = np.asarray(inp["X"], np.float32)
    rebuilt = 0
    if any(tc.extra for tc in tcs.values()):
        Xe, rebuilt = daily_extra_window(inp["dates"], d, symbols)
        X = np.concatenate([X, Xe], -1)
    is_target = np.load(C.DATA / "panel.npz")["is_target"]
    N = len(symbols)
    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)[None]  # noqa: E731
    preds = []
    for r, tc in tcs.items():
        st = torch.load(C.RUNS / r / "best.pt", map_location="cpu", weights_only=False)
        nf = X.shape[-1] if tc.extra else inp["X"].shape[-1]
        m = MarketFormer(nf, inp["M"].shape[-1], inp["A"].shape[-1], N, len(H_DAILY), len(Q), tc.model, ckpt=False)
        m.load_state_dict(st["model"]); m = m.to(dev).eval()
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type != "cpu"):
            p = m(T(X[..., :nf]).permute(0, 2, 1, 3), T(inp["M"]), T(inp["A"]), T(np.arange(N), torch.long),
                  T(~is_target, torch.bool), T(~inp["token"], torch.bool))
        preds.append(p.float()[0].cpu().numpy())
    q = np.mean(preds, 0) * (inp["vol"][:, None] * np.sqrt(H_DAILY))[..., None]     # log-return quantiles
    return q, inp, rebuilt


# ---------------------------------------------------------------- overnight news -> next open
def news_gap(d, symbols, now, dev):
    """Fine-tuned news model on articles published since the last close: expected opening move per stock."""
    from transformers import AutoTokenizer
    from src.news_model import BASE, MAXLEN, NUM, TARGETS, NewsModel
    now_et = pd.Timestamp(now).tz_convert(ET)
    days = d["days"]
    # the open this news is "for": today's if before the close of a trading day, else the next session
    target = IP.sessions_upto(now_et.tz_localize(None).normalize() + pd.Timedelta(days=10), 30)
    target = target[target >= now_et.tz_localize(None).normalize()]
    if now_et.hour * 60 + now_et.minute >= 16 * 60 or now_et.dayofweek >= 5:
        target = target[target > now_et.tz_localize(None).normalize()]
    target = target[0]
    prev = days[days < target][-1]
    lo = (prev + pd.Timedelta(hours=16)).tz_localize(ET)
    hi = (target + pd.Timedelta(hours=9, minutes=30)).tz_localize(ET)
    arts = d["arts"]
    if arts is None or arts.empty:
        return None
    a = arts[(arts.created_at > lo) & (arts.created_at < hi) & (arts.symbols.apply(len).between(1, 9))].copy()
    a = a.explode("symbols").rename(columns={"symbols": "symbol"})
    is_target = dict(zip(symbols, np.load(C.DATA / "panel.npz")["is_target"]))
    a = a[a.symbol.map(lambda s: is_target.get(s, False))]
    if a.empty:
        return dict(target=target, per_stock={}, n=0)
    pi = days.get_loc(prev)
    Cl = d["g"]["Close"]
    present = np.isfinite(Cl)
    last = np.where(present.any(1), S - 1 - np.argmax(present[:, ::-1], 1), 0)
    dc = np.take_along_axis(Cl, last[:, None, :], 1)[:, 0]                        # [days, N]
    spy = symbols.index("SPY")
    sd = d["sig"][min(pi + 1, len(days) - 1)]
    si = np.array([symbols.index(s) for s in a.symbol])
    l = last[pi]
    c_now, c_30 = Cl[pi, l[si], si], Cl[pi, np.maximum(l[si] - 6, 0), si]
    s_now, s_30 = Cl[pi, l[spy], spy], Cl[pi, max(l[spy] - 6, 0), spy]
    pre30 = (np.log(c_now / c_30) - np.log(s_now / s_30)) / (sd[si] * np.sqrt(30 / 390))
    preday = (np.log(dc[pi, si] / dc[pi - 1, si]) - np.log(dc[pi, spy] / dc[pi - 1, spy])) / sd[si]
    ntags = arts.set_index("id").symbols.apply(len).reindex(a.id).to_numpy()
    num = np.stack([np.clip(pre30, -8, 8), np.clip(preday, -8, 8), np.zeros(len(a)), np.ones(len(a)),
                    np.log(ntags.astype(np.float32)), np.log(sd[si])], 1).astype(np.float32)
    pairs = pd.read_parquet(C.DATA / "news_model" / "pairs.parquet", columns=NUM + ["split"])
    tr = pairs[pairs.split == "train"][NUM].to_numpy(np.float32)
    num = (num - tr.mean(0)) / (tr.std(0) + 1e-6)
    num = np.concatenate([np.nan_to_num(num), np.eye(5, dtype=np.float32)[[min(target.dayofweek, 4)] * len(a)]], 1)
    summ = a["summary"].fillna("") if "summary" in a else pd.Series([""] * len(a), index=a.index)
    text = (a.symbol + ". " + a.headline.fillna("").str.strip() + np.where(summ.str.len() > 0, ". " + summ.str.strip(), "")).tolist()
    tok = AutoTokenizer.from_pretrained(BASE)
    st = torch.load(C.RUNS / "news_model" / "best.pt", map_location="cpu", weights_only=False)
    model = NewsModel(st["n_num"]); model.load_state_dict(st["model"]); model = model.to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(text), 128):
            b = tok(text[i:i + 128], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
            out.append(model(b["input_ids"], b["attention_mask"], torch.from_numpy(num[i:i + 128]).to(dev)).float().cpu().numpy())
    pr = np.concatenate(out)[:, TARGETS.index("imm"), :]                                  # gap, in normal-move units
    w = 1 / np.sqrt(ntags)
    per = {}
    for s in np.unique(a.symbol):
        k = (a.symbol == s).to_numpy()
        qq = (pr[k] * w[k, None]).sum(0) / w[k].sum() * sd[symbols.index(s)] * np.sqrt(0.5)
        per[s] = dict(q=qq, n=int(k.sum()), top=a[k].sort_values("created_at").headline.iloc[-1][:70])
    return dict(target=target, per_stock=per, n=len(a))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--intra", default="intra_news2")
    ap.add_argument("--daily", default="daily_full,daily_full_s1")
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--at", default=None, help='replay the intraday part at a past moment, e.g. "2026-10-02 11:00"')
    ap.add_argument("--no-news", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    now = datetime.now(timezone.utc)
    dev = device()
    at, replay = IP.decide_time(args.at, now)
    intra_runs, daily_runs = args.intra.split(","), args.daily.split(",")
    need_news, intra_extra = IP.needs(intra_runs)
    daily_extra = any(load_tc(torch.load(C.RUNS / r / "best.pt", map_location="cpu", weights_only=False)["train_cfg"]).extra
                      for r in daily_runs)
    blocks = sorted(set(intra_extra) | ({"extra_price", "extra_events", "extra_daily"} if daily_extra else set()))
    d = IP.load_session(at, replay, now, 62 if blocks else 15, True, blocks)
    global IP_GAP
    IP_GAP = list(np.load(C.DATA / "intra" / "meta.npz")["bar_feats"]).index("gap")
    symbols = d["symbols"]
    intraday_ok = 0 <= d["slot"] < S - 1
    if intraday_ok:
        ret, exc, tim, live = IP.intraday_predict(d, intra_runs)
    print("daily model inputs (Yahoo + archive)...", flush=True)
    qd, inp, rebuilt = daily_forecast(daily_runs, d, symbols, dev)
    gap = None if args.no_news else news_gap(d, symbols, now, dev)

    panel = np.load(C.DATA / "panel.npz")
    if args.tickers:
        pick = [symbols.index(s.upper()) for s in args.tickers if s.upper() in symbols]
    elif args.top:
        ok = np.nonzero(inp["token"] & panel["is_target"])[0]
        order = ok[np.argsort(qd[ok, 1, MID])]
        pick = list(order[-args.top:][::-1]) + list(order[:args.top])
    else:
        pick = [i for i in np.nonzero(inp["token"] & panel["is_trended"])[0]][:25]

    rows = []
    for i in pick:
        s = symbols[i]
        row = {"symbol": s}
        if intraday_ok and live[i]:
            c0 = d["g"]["Close"][-1, d["slot"], i]
            sd = d["sig"][-1, i]
            row["price"] = c0
            mins = {"15m": 15, "1h": 60, "close": (S - 1 - d["slot"]) * 5}
            for h, mn in mins.items():
                j = IP.HORIZON_NAMES.index(h)
                q = ret[i, j] * sd * np.sqrt(max(mn, 1) / 390)
                row[f"{h} %"] = 100 * np.expm1(q[MID])
            row["close P(up)"] = f"{100 * p_up(ret[i, IP.HORIZON_NAMES.index('close')] * sd):.0f}%"
            k = sd * np.sqrt(60 / 390)
            row["next-hr hi/lo %"] = f"{100 * np.expm1(exc[i, 0, MID] * k):+.2f}/{100 * np.expm1(exc[i, 1, MID] * k):+.2f}"
        else:
            row["price"] = inp["close"][i]
        if gap is not None:
            g_ = gap["per_stock"].get(s)
            row["news→open"] = (f"{100 * np.expm1(g_['q'][MID]):+.2f}% [{100 * np.expm1(g_['q'][0]):+.1f},"
                                f"{100 * np.expm1(g_['q'][-1]):+.1f}] ({g_['n']})") if g_ else ""
            ti = d["days"].get_indexer([gap["target"]])[0]
            if ti >= 0 and ti >= 1:              # that open has happened: show what it actually did
                o = d["Fb"][ti, :, i, 0]         # r_bar includes the overnight move on the first bar
                first = np.argmax(d["Fb"][ti, :, i, -1] > 0)
                gap_sig = d["Fb"][ti, first, i, IP_GAP] if IP_GAP is not None else np.nan
                row["actual open"] = f"{100 * np.expm1(gap_sig * d['sig'][ti, i]):+.2f}%"
        for j, h in enumerate(H_DAILY):
            row[f"{h}d %"] = 100 * np.expm1(qd[i, j, MID])
        row["5d 80%"] = f"{100 * np.expm1(qd[i, 1, 0]):+.1f}..{100 * np.expm1(qd[i, 1, -1]):+.1f}"
        row["5d P(up)"] = f"{100 * p_up(qd[i, 1]):.0f}%"
        row["20d P(up)"] = f"{100 * p_up(qd[i, 2]):.0f}%"
        rows.append(row)

    when = f"{at:%Y-%m-%d %H:%M} ET" + (" (REPLAY)" if replay else "")
    print(f"\n=== Forecast | intraday at {when if intraday_ok else 'n/a (market closed)'} | daily as of close "
          f"{inp['date']} | news for the {gap['target'].date() if gap else '-'} open")
    print(f"models: intraday={args.intra}  daily={args.daily}  news=news_model"
          + (f" | {rebuilt} day(s) of daily-extra inputs rebuilt live" if rebuilt else ""))
    if gap is not None:
        print(f"overnight/pre-market articles for the next open: {gap['n']} (article, stock) pairs")
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.2f}" if abs(v) < 50 else f"{v:.2f}"))
    if gap is not None and args.tickers:
        for s in [symbols[i] for i in pick]:
            if s in gap["per_stock"]:
                print(f"  {s} latest overnight headline: {gap['per_stock'][s]['top']}")
    print("\n% = expected move (median); P(up) = probability of a rise. Edges are statistical (rank IC 0.03-0.12), "
          "so treat single-stock calls as tilted coin flips, not predictions. Not trading advice.")


if __name__ == "__main__":
    main()
