"""Evaluate the 5-minute model on 2024 (validation) and 2025-now (test, never used for any choice).

  python src/intra_eval.py                 # run "intra"
  python src/intra_eval.py --run intra,intra2   # ensemble
  python src/intra_eval.py --every 3       # every 3rd decision time (default) -> ~20 min

Reports, per horizon (+15m, +30m, +1h, +2h, close):
  rank IC across stocks, direction hit rate, % price error vs "no change", 80% range coverage,
  and the same for simple rules (30-min reversal / momentum).
Next-hour high/low: % error vs a time-of-day baseline, range coverage.
Timing of the high/low: within-5-min accuracy and log-loss vs the time-of-day baseline.
"Big move" study: after a >2-sigma 30-minute move, how often does it reverse within the hour,
and how does the model do on exactly those moments?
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
from src.data import device
from src.intra_train import IntraData, build_model, load_cfg, predict_ts

HMIN = [15, 30, 60, 120, None]
MID = len(C.QUANTILES) // 2


def load_models(names, data):
    models = []
    for n in names:
        st = torch.load(C.RUNS / n / "best.pt", map_location="cpu", weights_only=False)
        tc = load_cfg(st["train_cfg"])
        m = build_model(data, tc, data.ctx.shape[-1], data.dM.shape[-1])
        m.load_state_dict(st["model"])
        models.append((n, m, tc))
    return models


def ensemble_predict(models, data, ts):
    outs = [predict_ts(m, data, ts, tc.amp, tc.target_clip) for _, m, tc in models]
    o = outs[0]
    for k in ("ret", "exc", "tim"):
        o[k] = np.mean([x[k] for x in outs], 0)
    return o


def scales(data, ts):
    """Per (timestamp, stock, horizon) factor turning vol-scaled returns back into log returns."""
    d, s = np.divmod(ts, data.S)
    sig = np.load(C.DATA / "intra" / "meta.npz")["sig"][d]                       # [T, N]
    cl = np.stack([data.close[di] for di in d])                                 # [T, S, N]
    present = np.isfinite(cl)
    last = data.S - 1 - np.argmax(present[:, ::-1], 1)                          # [T, N]
    mins = np.stack([np.full_like(last, h) if h else (last - s[:, None]) * 5 for h in HMIN], -1)
    return sig[..., None] * np.sqrt(np.maximum(mins, 1) / 390), sig * np.sqrt(60 / 390)


def spearman_by_day(p, y, m, day):
    ic = np.full(len(p), np.nan)
    for i in range(len(p)):
        k = m[i]
        if k.sum() >= 30:
            ic[i] = pd.Series(p[i, k]).corr(pd.Series(y[i, k]), method="spearman")
    per_day = pd.Series(ic).groupby(day).mean().dropna()
    return per_day.mean(), per_day.mean() / (per_day.std() + 1e-12) * np.sqrt(len(per_day))


def evaluate(models, data, split, every):
    ts = data.split_ts(split)
    ts = ts[(ts % data.S) % every == 0]
    day = ts // data.S
    o = ensemble_predict(models, data, ts)
    sc, sc_exc = scales(data, ts)
    y, m = o["y"], o["ym"]
    r30 = np.stack([np.asarray(data.Fflat[t - 5:t + 1, :, data.bar_feats.index("r_bar")], np.float32).sum(0)
                    for t in ts]) / np.sqrt(6)                                   # last 30 min, in sigmas
    rows = []
    for j, h in enumerate(data.horizons):
        mm = m[..., j]
        p, yy = o["ret"][..., j, MID], y[..., j]
        pr, yr = p * sc[..., j], yy * sc[..., j]
        ic, t = spearman_by_day(p, yy, mm, day)
        nz = mm & (yy != 0)
        conf = np.abs(p) >= np.nanquantile(np.where(mm, np.abs(p), np.nan), 0.9)
        row = dict(model="MarketFormer" if len(models) == 1 else f"Ensemble({len(models)})", horizon=h,
                   rank_ic=ic, ic_t=t,
                   hit=((np.sign(p) == np.sign(yy)) & nz).sum() / nz.sum(),
                   hit_top10=((np.sign(p) == np.sign(yy)) & nz & conf).sum() / max((nz & conf).sum(), 1),
                   err_pct=100 * np.abs(np.expm1(pr - yr))[mm].mean(),
                   err_nochange_pct=100 * np.abs(np.expm1(-yr))[mm].mean(),
                   cov80=((yy >= o["ret"][..., j, 0]) & (yy <= o["ret"][..., j, -1]))[mm].mean())
        rows.append(row)
        for name, score in [("reversal 30m", -r30), ("momentum 30m", r30)]:
            ic2, t2 = spearman_by_day(score, yy, mm, day)
            rows.append(dict(model=name, horizon=h, rank_ic=ic2, ic_t=t2,
                             hit=((np.sign(score) == np.sign(yy)) & nz).sum() / nz.sum()))
    # next-hour high / low
    e, em = o["e"], o["em"]
    tr = data.split_ts("train")
    tr = tr[np.random.default_rng(0).choice(len(tr), min(len(tr), 20000), replace=False)]
    tr_exc = np.stack([np.asarray(data.exc[t // data.S, t % data.S], np.float32) for t in tr])   # [n, N, 2]
    base = {s: np.nanmedian(tr_exc[(tr % data.S) == s], (0, 1)) for s in range(data.S)}
    slot = ts % data.S
    exc_rows = []
    for k, name in enumerate(["next-hour high", "next-hour low"]):
        mm = em[..., k]
        pe = o["exc"][..., k, MID] * sc_exc
        be = np.stack([np.full(data.N, base[s][k]) for s in slot]) * sc_exc
        ae = e[..., k] * sc_exc
        exc_rows.append(dict(target=name, err_pct=100 * np.abs(np.expm1(pe - ae))[mm].mean(),
                             err_timeofday_baseline_pct=100 * np.abs(np.expm1(be - ae))[mm].mean(),
                             cov80=((e[..., k] >= o["exc"][..., k, 0]) & (e[..., k] <= o["exc"][..., k, -1]))[mm].mean()))
    # timing of the high / low
    tr_t = np.stack([np.asarray(data.tim[t // data.S, t % data.S]) for t in tr])                  # [n, N, 2]
    tim_rows = []
    for k, name in enumerate(["time of high", "time of low"]):
        tt = o["t"][..., k]
        ok = tt >= 0
        prob = o["tim"][..., k, :]
        base_p = np.zeros((data.S, 12))
        for s in range(data.S):
            v = tr_t[(tr % data.S) == s][..., k].ravel()
            v = v[v >= 0]
            base_p[s] = (np.bincount(v, minlength=12) + 1) / (len(v) + 12)
        bp = base_p[slot][:, None, :].repeat(data.N, 1)
        tcl = np.clip(tt, 0, 11)
        ll_m = -np.log(np.take_along_axis(prob, tcl[..., None], -1)[..., 0] + 1e-9)[ok].mean()
        ll_b = -np.log(np.take_along_axis(bp, tcl[..., None], -1)[..., 0])[ok].mean()
        acc_m = (np.abs(prob.argmax(-1) - tt) <= 1)[ok].mean()
        acc_b = (np.abs(bp.argmax(-1) - tt) <= 1)[ok].mean()
        tim_rows.append(dict(target=name, within_5min=acc_m, within_5min_baseline=acc_b, logloss=ll_m,
                             logloss_baseline=ll_b))
    # big-move study (the "goes up a lot -> comes back down" hypothesis), 1h horizon
    j = data.horizons.index("1h")
    mm = m[..., j]
    big = []
    for name, ev in [("after >2σ 30-min rise", (r30 > 2) & mm), ("after >2σ 30-min drop", (r30 < -2) & mm)]:
        yy = y[..., j][ev]
        p = o["ret"][..., j, MID][ev]
        big.append(dict(event=name, count=int(ev.sum()),
                        reversed_within_1h=float(((yy < 0) if "rise" in name else (yy > 0)).mean()),
                        model_hit=float((np.sign(p) == np.sign(yy))[yy != 0].mean()),
                        model_says_reverse=float(((p < 0) if "rise" in name else (p > 0)).mean())))
    if data.news:
        n30 = np.stack([np.asarray(data.Nflat[t, :, data.news_feats.index("n_30m")], np.float32) for t in ts]) > 0
        for name, ev0 in [("after >2σ 30-min rise", (r30 > 2) & mm), ("after >2σ 30-min drop", (r30 < -2) & mm)]:
            for tag, ev in [("WITH news in those 30 min", ev0 & n30), ("with NO news", ev0 & ~n30)]:
                yy, p = y[..., j][ev], o["ret"][..., j, MID][ev]
                big.append(dict(event=f"{name}, {tag}", count=int(ev.sum()),
                                reversed_within_1h=float(((yy < 0) if "rise" in name else (yy > 0)).mean()),
                                model_hit=float((np.sign(p) == np.sign(yy))[yy != 0].mean()),
                                model_says_reverse=float(((p < 0) if "rise" in name else (p > 0)).mean())))
    return dict(rows=rows, exc=exc_rows, timing=tim_rows, big=big, n_ts=len(ts),
                days=(str(data.days[day[0]].date()), str(data.days[day[-1]].date())))


def to_md(res, split):
    L = [f"\n## {split.upper()}  {res['days'][0]} -> {res['days'][1]}  ({res['n_ts']:,} decision times)\n",
         "| horizon | model | rank IC | IC t-stat | direction hit | hit (top 10% conf) | price err % | no-change err % | 80% cov |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        g = lambda k, f: (f % r[k]) if k in r else ""  # noqa: E731
        L.append(f"| {r['horizon']} | {r['model']} | {r['rank_ic']:+.4f} | {r['ic_t']:+.2f} | {r['hit']:.3f} | "
                 f"{g('hit_top10', '%.3f')} | {g('err_pct', '%.3f')} | {g('err_nochange_pct', '%.3f')} | {g('cov80', '%.3f')} |")
    L += ["\n| next hour | model err % | time-of-day baseline err % | 80% cov |", "|---|---|---|---|"]
    L += [f"| {r['target']} | {r['err_pct']:.3f} | {r['err_timeofday_baseline_pct']:.3f} | {r['cov80']:.3f} |"
          for r in res["exc"]]
    L += ["\n| timing | model within ±5 min | baseline within ±5 min | model log-loss | baseline log-loss |",
          "|---|---|---|---|---|"]
    L += [f"| {r['target']} | {r['within_5min']:.3f} | {r['within_5min_baseline']:.3f} | {r['logloss']:.3f} | "
          f"{r['logloss_baseline']:.3f} |" for r in res["timing"]]
    L += ["\n| big 30-min move (next 1h) | count | actually reversed | model predicts reversal | model direction hit |",
          "|---|---|---|---|---|"]
    L += [f"| {r['event']} | {r['count']:,} | {r['reversed_within_1h']:.3f} | {r['model_says_reverse']:.3f} | "
          f"{r['model_hit']:.3f} |" for r in res["big"]]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="intra")
    ap.add_argument("--every", type=int, default=3)
    args = ap.parse_args()
    names = args.run.split(",")
    out = C.RUNS / (names[0] if len(names) == 1 else "ens_" + "+".join(names))
    out.mkdir(exist_ok=True)
    data = IntraData(156, device(), news=True)
    models = load_models(names, data)
    md = [f"# Intraday evaluation: `{args.run}`\n",
          "Returns are scored at each decision time across all ~500 stocks. Rank IC = cross-sectional Spearman "
          "correlation (t-stat over days). Price err % = mean |predicted − actual| / actual of the median "
          "forecast. 'reversal 30m' = bet against the last 30 minutes' move, 'momentum 30m' = bet on it.\n"]
    allres = {}
    for split in ("val", "test"):
        res = evaluate(models, data, split, args.every)
        allres[split] = res
        md.append(to_md(res, split))
        print(md[-1], flush=True)
    (out / "intra_report.md").write_text("\n".join(md) + "\n")
    json.dump(allres, open(out / "intra_metrics.json", "w"), indent=1, default=float)
    print(f"\nwrote {out / 'intra_report.md'}")


if __name__ == "__main__":
    main()
