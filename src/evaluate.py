"""Evaluate a trained run on the validation (2019-2021) and untouched test (2022-now) periods.

  python src/evaluate.py                # run "main", best checkpoint
  python src/evaluate.py --run big --ckpt last
  python src/evaluate.py --run v2,v2s1,main     # ensemble: averages the runs' predicted quantiles

Compares against baselines that any stock model must beat:
  * random walk (tomorrow's price = today's)  -> price-error baseline
  * ridge regression on the same day-t features + analog features
  * 20-day momentum / 1-day reversal ranking rules
Writes runs/<run>/report.md, metrics.json, test_predictions.parquet and plots.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.data import Panel
from src.train import build_model, load_tc, predict_dates
from src.data import Panel

H = np.array(C.HORIZONS)
MID = len(C.QUANTILES) // 2


def spearman_rows(a, b, m):
    """Per-row Spearman correlation of a vs b on mask m ([D, N] arrays)."""
    out = np.full(a.shape[0], np.nan)
    for d in range(a.shape[0]):
        k = m[d]
        if k.sum() >= 20:
            out[d] = np.corrcoef(pd.Series(a[d, k]).rank(), pd.Series(b[d, k]).rank())[0, 1]
    return out


def long_short(score, ret, m, hz, frac=0.1, cost_bps=5):
    """Top-minus-bottom decile, equal weight, rebalanced every hz days (non-overlapping)."""
    rows = np.arange(0, score.shape[0], hz)
    pnl, turn, prev = [], [], None
    for d in rows:
        k = np.nonzero(m[d])[0]
        if len(k) < 50:
            continue
        n = max(1, int(len(k) * frac))
        o = k[np.argsort(score[d, k])]
        lo, hi = o[:n], o[-n:]
        pnl.append(np.expm1(ret[d, hi]).mean() - np.expm1(ret[d, lo]).mean())
        cur = set(hi) | {-1 - x for x in lo}
        turn.append(1.0 if prev is None else 1 - len(cur & prev) / len(cur))
        prev = cur
    pnl, turn = np.array(pnl), np.array(turn)
    net = pnl - 2 * 2 * turn * cost_bps / 1e4   # both legs, in and out
    per_year = 252 / hz
    stat = lambda x: dict(ann_return=float(x.mean() * per_year), ann_vol=float(x.std() * np.sqrt(per_year)),  # noqa
                          sharpe=float(x.mean() / (x.std() + 1e-12) * np.sqrt(per_year)))
    return dict(gross=stat(pnl), net_5bps=stat(net), periods=len(pnl), turnover=float(turn.mean())), pnl


def metrics(score_ret, q_ret, fwd, m, label):
    """score_ret: [D,N,H] predicted median log return; q_ret: [D,N,H,Q] or None; fwd: realised log returns."""
    res = {"model": label}
    for j, hz in enumerate(H):
        mm = m[..., j]
        p, y = score_ret[..., j], fwd[..., j]
        ic = spearman_rows(p, y, mm)
        ic_ok = ic[np.isfinite(ic)]
        eff_n = len(ic_ok) / hz
        r = dict(
            rank_ic=float(ic_ok.mean()),
            ic_tstat=float(ic_ok.mean() / (ic_ok.std() + 1e-12) * np.sqrt(eff_n)),
            ic_positive_days=float((ic_ok > 0).mean()),
            hit_rate=float(((np.sign(p) == np.sign(y)) & mm & (y != 0)).sum() / (mm & (y != 0)).sum()),
            mae_logret=float(np.abs(p - y)[mm].mean()),
            mae_random_walk=float(np.abs(y)[mm].mean()),
        )
        r["mae_skill_vs_rw_pct"] = 100 * (1 - r["mae_logret"] / r["mae_random_walk"])
        # % error of the predicted price vs the actual price (and of the "no change" forecast)
        r["price_err_pct"] = float((100 * np.abs(np.expm1(p - y)))[mm].mean())
        r["price_err_nochange_pct"] = float((100 * np.abs(np.expm1(-y)))[mm].mean())
        # hit rate on the most confident 10% of calls
        conf = np.abs(p) >= np.nanquantile(np.where(mm, np.abs(p), np.nan), 0.9)
        cm = mm & conf & (y != 0)
        r["hit_rate_top10pct_conf"] = float(((np.sign(p) == np.sign(y)) & cm).sum() / max(cm.sum(), 1))
        if q_ret is not None:
            q = q_ret[..., j, :]
            r["coverage_80"] = float(((y >= q[..., 0]) & (y <= q[..., -1]))[mm].mean())
            r["coverage_50"] = float(((y >= q[..., 1]) & (y <= q[..., -2]))[mm].mean())
        ls, _ = long_short(p, y, mm, hz)
        r["long_short_decile"] = ls
        res[f"h{hz}"] = r
    return res


def ridge_baseline(panel, train_ts, ts, alpha=10.0):
    """Ridge on the day-t feature vector (stock features + analogs + market) per horizon."""
    X = panel.X.float().cpu().numpy() if hasattr(panel.X, "cpu") else panel.X
    A = panel.A.float().cpu().numpy()
    M = panel.M.cpu().numpy()
    y = panel.y.cpu().numpy(); ym = panel.ymask.cpu().numpy()

    def design(tlist):
        rows, ys, ms, ti, ni = [], [], [], [], []
        for t in tlist:
            n = np.nonzero(panel.token[t] & panel.is_target)[0]
            rows.append(np.concatenate([X[t, n], A[t, n], np.repeat(M[t][None], len(n), 0)], 1))
            ys.append(y[t, n]); ms.append(ym[t, n]); ti.append(np.full(len(n), t)); ni.append(n)
        return np.concatenate(rows), np.concatenate(ys), np.concatenate(ms), np.concatenate(ti), np.concatenate(ni)

    Xtr, ytr, mtr, _, _ = design(train_ts[::3])
    Xtr = np.c_[Xtr, np.ones(len(Xtr))]
    W = []
    for j in range(len(H)):
        k = mtr[:, j]
        a = Xtr[k]
        W.append(np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ ytr[k, j]))
    W = np.stack(W, 1)
    Xte, _, _, ti, ni = design(ts)
    pred = np.c_[Xte, np.ones(len(Xte))] @ W
    out = np.zeros((len(ts), panel.N, len(H)), np.float32)
    pos = {t: i for i, t in enumerate(ts)}
    out[[pos[t] for t in ti], ni] = pred
    return out


def evaluate_split(panel, models, split, train_ts):
    ts = panel.split_dates(split)
    scale = panel.vol[ts][..., None] * np.sqrt(H)                     # [D,N,H]
    fwd = panel.fwd[ts]
    m = panel.ymask[torch.as_tensor(ts, device=panel.dev)].cpu().numpy() & np.isfinite(fwd)
    fwd = np.nan_to_num(fwd)
    results, preds = {}, []
    for name, model, tc in models:
        pred = predict_dates(model, panel, ts, tc.amp)[0].numpy()      # [D,N,H,Q] vol-scaled
        preds.append(pred)
        if len(models) > 1:
            q = pred * scale[..., None]
            results[f"run {name}"] = metrics(q[..., MID], q, fwd, m, f"MarketFormer [{name}]")
    q_ret = np.mean(preds, 0) * scale[..., None]   # quantile averaging keeps quantiles ordered
    label = "MarketFormer" if len(models) == 1 else f"Ensemble of {len(models)}"
    results = {"MarketFormer": metrics(q_ret[..., MID], q_ret, fwd, m, label), **results}
    ridge = ridge_baseline(panel, train_ts, ts) * scale
    results["ridge"] = metrics(ridge, None, fwd, m, "ridge")
    fi = panel.feat_names
    X = panel.X[torch.as_tensor(ts, device=panel.dev)].float().cpu().numpy()
    mom = np.repeat(X[..., fi.index("mom20")][..., None], len(H), -1) * scale * 1e-3
    results["momentum20"] = metrics(mom, None, fwd, m, "momentum20")
    rev = -np.repeat(X[..., fi.index("r1")][..., None], len(H), -1) * scale * 1e-3
    results["reversal1d"] = metrics(rev, None, fwd, m, "reversal1d")
    trended = panel.is_trended[None, :, None]
    results["MarketFormer_trended100"] = metrics(q_ret[..., MID], q_ret, fwd, m & trended, f"{label} (100 trended)")
    return ts, q_ret, fwd, m, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--val-start", default=None, help="override the validation start (compare runs on one window)")
    ap.add_argument("--test-start", default=None, help="override the test start, e.g. 2025-01-01")
    ap.add_argument("--extra-mode", default="normal", choices=["normal", "zero", "lag1"],
                    help="leak/ablation checks on the extra block: blank it, or use the previous day's values")
    ap.add_argument("--tag", default="", help="suffix for the output folder")
    args = ap.parse_args()
    names = args.run.split(",")
    run = C.RUNS / ((names[0] if len(names) == 1 else "ens_" + "+".join(names)) + (f"_{args.tag}" if args.tag else ""))
    run.mkdir(exist_ok=True)
    states = {n: torch.load(C.RUNS / n / f"{args.ckpt}.pt", map_location="cpu", weights_only=False) for n in names}
    tcs = {n: load_tc(st["train_cfg"]) for n, st in states.items()}
    t0 = tcs[names[0]]
    splits = (t0.train_start, args.val_start or t0.val_start, args.test_start or t0.test_start)
    panel = Panel(t0.model.lookback, extra=any(t.extra for t in tcs.values()), splits=splits)
    if args.extra_mode != "normal" and panel.F > panel.F_base:
        ex = slice(panel.F_base, panel.F - 1)                 # keep the trailing has_extra flag as is
        if args.extra_mode == "zero":
            panel.X[:, :, ex] = 0
        else:                                                 # decision at t sees the extra values of t-1
            panel.X[1:, :, ex] = panel.X[:-1, :, ex].clone()
        print(f"extra block mode: {args.extra_mode}", flush=True)
    models = []
    for name in names:
        state, tc = states[name], tcs[name]
        model = build_model(panel, tc)
        model.load_state_dict(state["model"])
        models.append((name, model, tc))
    train_ts = panel.split_dates("train")

    report, allres = [], {}
    for split in ("val", "test"):
        ts, q_ret, fwd, m, res = evaluate_split(panel, models, split, train_ts)
        allres[split] = res
        d0, d1 = panel.dates[ts[0]], panel.dates[ts[-1]]
        report.append(f"\n## {split.upper()}  {d0} -> {d1}  ({len(ts)} days)\n")
        for hz in H:
            report.append(f"\n### horizon {hz} day(s)\n")
            report.append("| model | rank IC | IC t-stat | hit rate | hit (top10% conf) | price err % (no-change) | "
                          "MAE skill vs RW | 80% cov | L/S Sharpe gross | L/S Sharpe net 5bps |")
            report.append("|---|---|---|---|---|---|---|---|---|---|")
            for r in res.values():
                x = r[f"h{hz}"]
                report.append(
                    f"| {r['model']} | {x['rank_ic']:+.4f} | {x['ic_tstat']:+.2f} | {x['hit_rate']:.3f} | "
                    f"{x['hit_rate_top10pct_conf']:.3f} | {x['price_err_pct']:.2f}% ({x['price_err_nochange_pct']:.2f}%) | "
                    f"{x['mae_skill_vs_rw_pct']:+.2f}% | "
                    f"{x.get('coverage_80', float('nan')):.3f} | {x['long_short_decile']['gross']['sharpe']:+.2f} | "
                    f"{x['long_short_decile']['net_5bps']['sharpe']:+.2f} |")
        if split == "test":
            save_predictions(panel, ts, q_ret, fwd, m, run)
            plot(panel, ts, q_ret, fwd, m, run)

    head = (f"# Evaluation: run `{args.run}` ({args.ckpt} checkpoint{'s, averaged' if len(names) > 1 else ''})\n\n"
            "Rank IC = daily cross-sectional Spearman correlation between predicted and realised returns "
            "(0 = no skill; 0.02-0.05 is considered useful in practice). Hit rate = direction accuracy. "
            "MAE skill = % reduction in absolute return error vs the random-walk forecast. "
            "L/S = long top-decile / short bottom-decile, equal weight, no leverage.\n\n"
            "Caveat: the universe is today's most liquid stocks (survivorship bias), so absolute "
            "backtest returns are flattering; relative metrics (IC, model vs baselines) are the fair comparison.\n")
    (run / "report.md").write_text(head + "\n".join(report) + "\n")
    json.dump(allres, open(run / "metrics.json", "w"), indent=2)
    print(head + "\n".join(report))


def save_predictions(panel, ts, q_ret, fwd, m, run):
    rows = []
    close = panel.close[ts]
    for j, hz in enumerate(H):
        d, n = np.nonzero(m[..., j])
        df = pd.DataFrame({"date": panel.dates[ts][d], "symbol": panel.symbols[n], "horizon": hz,
                           "close": close[d, n], "actual": close[d, n] * np.exp(fwd[d, n, j])})
        for k, q in enumerate(C.QUANTILES):
            df[f"q{int(q * 100)}"] = close[d, n] * np.exp(q_ret[d, n, j, k])
        rows.append(df)
    pd.concat(rows).to_parquet(run / "test_predictions.parquet", index=False)


def plot(panel, ts, q_ret, fwd, m, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    dates = pd.to_datetime(panel.dates[ts])
    for j, hz in enumerate(H):
        _, pnl = long_short(q_ret[..., j, MID], fwd[..., j], m[..., j], hz)
        ax[0].plot(dates[::hz][:len(pnl)], np.cumprod(1 + pnl), label=f"{hz}d horizon")
        ic = spearman_rows(q_ret[..., j, MID], fwd[..., j], m[..., j])
        ax[1].plot(dates, pd.Series(ic).rolling(63, min_periods=20).mean(), label=f"{hz}d")
    ax[0].set_title("Test: long top decile / short bottom decile (gross)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_title("Test: rolling 3-month rank IC"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(run / "test_plots.png", dpi=120)


if __name__ == "__main__":
    main()
