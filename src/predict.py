"""Forecast prices with a trained run.

  python src/predict.py                     # live: fetch latest Yahoo bars, forecast the 100 trended stocks
  python src/predict.py NVDA AMD AAPL       # live, chosen tickers
  python src/predict.py --top 20            # strongest predicted 5-day moves in the universe
  python src/predict.py --intraday NVDA     # during market hours: treat the live price as today's close
  python src/predict.py --offline           # no download: as of the dataset's last day
  python src/predict.py --date 2025-04-07 NVDA   # historical as-of date (uses the stored dataset)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pandas.tseries.holiday import USFederalHolidayCalendar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src import features as FE
from src.data import device
from src.live import build_inputs
from src.model import MarketFormer

H = np.array(C.HORIZONS)
Q = np.array(C.QUANTILES)


def prob_up(qs):
    """P(return > 0) by linear interpolation of the predicted quantile function."""
    return float(1 - np.interp(0.0, qs, Q, left=0.0, right=1.0))


def load_model(run, ckpt, n_feat, n_mkt, n_analog, n_assets, dev):
    state = torch.load(C.RUNS / run / f"{ckpt}.pt", map_location="cpu", weights_only=False)
    tcd = state["train_cfg"]
    tc = C.TrainConfig(**{k: v for k, v in tcd.items() if k != "model"}, model=C.ModelConfig(**tcd["model"]))
    model = MarketFormer(n_feat, n_mkt, n_analog, n_assets, len(H), len(Q), tc.model, ckpt=False)
    model.load_state_dict(state["model"])
    return model.to(dev).eval(), tc, state


def historical_inputs(date, lookback):
    """As-of a past date, straight from the stored training arrays (analogs leak-free as built)."""
    f = np.load(C.DATA / "features.npz")
    dates = f["dates"].astype("datetime64[D]")
    t = int(np.searchsorted(dates, np.datetime64(date), "right") - 1)
    X = f["X"][t - lookback + 1:t + 1]
    A = np.load(C.DATA / "analogs.npz")["A"][t].astype(np.float32)
    return dict(X=X, M=f["M"][t - lookback + 1:t + 1], A=A, token=f["token"][t], close=f["close"][t],
                vol=f["vol"][t], date=dates[t], info=dict(snapshot_end=dates[-1], new_days=[], provisional=False,
                                                         missing=[], mismatched=[], jumps=[]))


@torch.no_grad()
def forecast(model, inp, is_target, dev, amp):
    N = len(is_target)
    x = torch.from_numpy(np.asarray(inp["X"], np.float32)).permute(1, 0, 2)[None].to(dev)
    mkt = torch.from_numpy(np.asarray(inp["M"], np.float32))[None].to(dev)
    an = torch.from_numpy(np.asarray(inp["A"], np.float32))[None].to(dev)
    ids = torch.arange(N, device=dev)[None]
    etf = torch.from_numpy(~is_target)[None].to(dev)
    pad = torch.from_numpy(~inp["token"])[None].to(dev)
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp and dev.type != "cpu"):
        pred = model(x, mkt, an, ids, etf, pad)
    return pred.float()[0].cpu().numpy()                       # [N, H, Q] vol-scaled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--run", default="main", help="run name, or comma-separated runs to ensemble")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--offline", action="store_true", help="don't download; use the dataset's last day")
    ap.add_argument("--intraday", action="store_true", help="include today's unfinished bar during market hours")
    ap.add_argument("--date", default=None, help="historical as-of date (YYYY-MM-DD)")
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--csv", default=None, help="also write the table to this CSV file")
    args = ap.parse_args()

    runs = args.run.split(",")
    if not (C.RUNS / runs[0] / f"{args.ckpt}.pt").exists() and (C.RUNS / runs[0] / "last.pt").exists():
        print(f"no {args.ckpt}.pt yet (written after the first validation), using last.pt")
        args.ckpt = "last"
    meta = np.load(C.DATA / "panel.npz")
    syms, is_target, is_trended = list(meta["symbols"]), meta["is_target"], meta["is_trended"]
    lookback = C.ModelConfig().lookback
    if args.date:
        inp = historical_inputs(args.date, lookback)
    else:
        inp = build_inputs(lookback, live=not args.offline, intraday=args.intraday)
    dev = device()
    stats = FE.load_stats()
    model, tc, state = load_model(runs[0], args.ckpt, len(stats["feat_names"]), len(stats["market_names"]),
                                  inp["A"].shape[1], len(syms), dev)
    pred = forecast(model, inp, is_target, dev, tc.amp)
    for extra in runs[1:]:   # ensemble: average predicted quantiles across runs
        m2, tc2, _ = load_model(extra, args.ckpt, len(stats["feat_names"]), len(stats["market_names"]),
                                inp["A"].shape[1], len(syms), dev)
        pred = pred + forecast(m2, inp, is_target, dev, tc2.amp)
    pred = pred / len(runs)
    scale = inp["vol"][:, None] * np.sqrt(H)
    q_ret = pred * scale[..., None]
    close = inp["close"]

    live = np.nonzero(inp["token"] & is_target)[0]
    if args.tickers:
        pick = [syms.index(s.upper()) for s in args.tickers if s.upper() in syms]
        missing = [s for s in args.tickers if s.upper() not in syms]
        if missing:
            print("not in the model's universe:", ", ".join(missing))
    elif args.top:
        j = list(H).index(5)
        jumps = set(inp["info"].get("jumps", []))
        order = sorted((i for i in live if syms[i] not in jumps), key=lambda i: q_ret[i, j, len(Q) // 2])
        pick = order[-args.top:][::-1] + order[:args.top]
    else:
        pick = [i for i in live if is_trended[i]]

    bday = pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar())
    asof = pd.Timestamp(inp["date"])
    rows = []
    for i in pick:
        if not inp["token"][i]:
            print(f"{syms[i]}: no recent price data, skipped")
            continue
        r = {"symbol": syms[i], "close": close[i]}
        for j, hz in enumerate(H):
            q = q_ret[i, j]
            r[f"{hz}d median"] = close[i] * np.exp(q[len(Q) // 2])
            r[f"{hz}d %"] = 100 * np.expm1(q[len(Q) // 2])
            r[f"{hz}d 80% range"] = f"{close[i] * np.exp(q[0]):.2f}-{close[i] * np.exp(q[-1]):.2f}"
            r[f"{hz}d P(up)"] = prob_up(q)
        rows.append(r)
    df = pd.DataFrame(rows)

    info = inp["info"]
    print(f"\nForecast as of {'LIVE (unfinished) bar ' if info['provisional'] else 'close '}{inp['date']}  "
          f"| run '{args.run}' {args.ckpt} checkpoint (epoch {state['epoch']}, step {state['step']})")
    print(f"data: HF snapshot to {info['snapshot_end']}"
          + (f" + {len(info['new_days'])} live day(s) from Yahoo ({info['new_days'][0]} .. {info['new_days'][-1]})"
             if info["new_days"] else (" (offline)" if args.offline or args.date else " (no newer bars on Yahoo yet)")))
    print("horizons end ~ " + ", ".join(f"{hz}d: {(asof + hz * bday).date()}" for hz in H))
    if info["provisional"]:
        print(f"note: today's bar is {info['session_frac']:.0%} through the session; volume extrapolated, "
              "range still incomplete. Rerun after the close for the real forecast.")
    if info["missing"]:
        print(f"warning: Yahoo returned nothing for {len(info['missing'])} symbol(s): {', '.join(info['missing'][:15])}")
    if info.get("jumps"):
        print(f"warning: >40% one-day move in the new bars (likely spin-off/corporate action Yahoo didn't adjust; "
              f"forecasts unreliable, excluded from --top): {', '.join(info['jumps'])}")
    if info["mismatched"]:
        print(f"warning: Yahoo history disagrees with the snapshot (>1% on a day) for: {', '.join(info['mismatched'][:15])}")
    if info.get("trends_stale"):
        print("warning: Google Trends in the snapshot are >3 weeks old, so the model sees them as unavailable. "
              "Refresh the HF dataset (make refresh) to restore them.")
    print()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if args.csv:
        df.to_csv(args.csv, index=False)
    print("\nThese are probabilistic estimates with a small statistical edge, not trading advice.")


if __name__ == "__main__":
    main()
