"""Train the 5-minute IntradayFormer. Ctrl-C saves; rerun the same command to resume.

  python src/intra_train.py                       # run "intra"
  python src/intra_train.py --hours 20
  python src/intra_train.py --run intra2 --seed 1
"""
import argparse
import copy
import dataclasses
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.data import device
from src.intra_model import IntraConfig, IntradayFormer, ic_loss, pinball

OUT = C.DATA / "intra"
EXTRA_BLOCKS = ["extra_price", "extra_events", "extra_daily"]   # appended after news, always in this order
Q = C.QUANTILES
MID = len(Q) // 2


@dataclasses.dataclass
class IntraTrain:
    steps: int = 60000            # cosine schedule length (~1 day at ~1.3 s/step)
    timestamps_per_batch: int = 2
    stocks_per_ts: int = 320
    lr: float = 2e-4
    weight_decay: float = 0.1
    warmup_steps: int = 1000
    ic_loss_weight: float = 0.2
    exc_weight: float = 0.5
    time_weight: float = 0.1
    target_clip: float = 8.0
    grad_clip: float = 1.0
    val_every: int = 3000
    val_timestamps: int = 2000    # 500 was too noisy (±0.007 rank IC between checks) to stop on
    patience: int = 10
    ema: float = 0.9995           # running average of weights (validated + saved); 0 = off
    amp: bool = True
    seed: int = 0
    news: bool = True             # use the Alpaca/Benzinga news features (data/intra/news.npy)
    extra: str = "extra_price,extra_events,extra_daily"   # src/extra_intra.py, event_features.py, extra_daily.py
    model: IntraConfig = dataclasses.field(default_factory=IntraConfig)


class IntraData:
    def __init__(self, lookback, dev, news=True, extra=None):
        self.dev, self.L = dev, lookback
        meta = np.load(OUT / "meta.npz")
        self.days = pd.DatetimeIndex(pd.to_datetime(meta["days"]))
        self.symbols = list(meta["symbols"])
        self.bar_feats = list(meta["bar_feats"])
        self.Fb = np.load(OUT / "Fb.npy", mmap_mode="r")
        self.D, self.S, self.N, self.F = self.Fb.shape
        self.Fflat = self.Fb.reshape(self.D * self.S, self.N, self.F)
        self.fwd = np.load(OUT / "fwd.npy", mmap_mode="r")
        self.exc = np.load(OUT / "exc.npy", mmap_mode="r")
        self.tim = np.load(OUT / "timing.npy", mmap_mode="r")
        self.close = np.load(OUT / "close.npy", mmap_mode="r")
        self.mu = torch.tensor(meta["feat_mu"], device=dev).float()
        self.sd = torch.tensor(meta["feat_sd"], device=dev).float()
        self.pi = self.bar_feats.index("present")
        Mk = (meta["Mk"] - meta["mk_mu"]) / meta["mk_sd"]
        self.Mk = np.clip(Mk, -8, 8).reshape(self.D * self.S, -1).astype(np.float32)
        self.F_bar, self.Mk_bar = self.F, self.Mk.shape[1]
        self.news = news and (OUT / "news.npy").exists()
        if self.news:   # news features are appended after the bar features / market features
            nm = np.load(OUT / "news_meta.npz")
            self.Nflat = np.load(OUT / "news.npy", mmap_mode="r").reshape(self.D * self.S, self.N, -1)
            self.news_feats = list(nm["names"])
            self.mu = torch.cat([self.mu, torch.tensor(nm["mu"], device=dev).float()])
            self.sd = torch.cat([self.sd, torch.tensor(nm["sd"], device=dev).float()])
            Mn = np.clip((nm["Mn"] - nm["mn_mu"]) / nm["mn_sd"], -8, 8).reshape(self.D * self.S, -1)
            self.Mk = np.concatenate([self.Mk, Mn.astype(np.float32)], 1)
            self.F = self.F_bar + self.Nflat.shape[-1]
        self.F_news = self.F - self.F_bar
        # extra blocks (only valid on top of news, so a model's inputs are always a prefix of the data's)
        want = [b for b in EXTRA_BLOCKS if (OUT / f"{b}.npy").exists()] if extra is None else [b for b in extra if b]
        self.extra = want if self.news else []
        self.Eflat, self.block_dims = [], {}
        for b in self.extra:
            em = np.load(OUT / f"{b}_meta.npz")
            arr = np.load(OUT / f"{b}.npy", mmap_mode="r")
            self.Eflat.append(arr.reshape(self.D * self.S, self.N, -1))
            self.block_dims[b] = arr.shape[-1]
            self.mu = torch.cat([self.mu, torch.tensor(em["mu"], device=dev).float()])
            self.sd = torch.cat([self.sd, torch.tensor(em["sd"], device=dev).float()])
            self.F += arr.shape[-1]
        self.ctx = meta["ctx"]                        # [D,N,Fc] fp16 (already standardised daily features)
        self.dM = meta["dM"].astype(np.float32)       # [D,Fd]
        panel = np.load(C.DATA / "panel.npz")
        self.is_target = panel["is_target"]
        self.is_trended = panel["is_trended"]
        self.etf_idx = np.nonzero(~self.is_target)[0]
        self.stock_idx = np.nonzero(self.is_target)[0]
        self.horizons = list(meta["horizons"])

    def split_ts(self, name):
        va, te = (self.days.searchsorted(pd.Timestamp(x)) for x in (C.INTRA_VAL_START, C.INTRA_TEST_START))
        lo, hi = {"train": (2, va), "val": (va, te), "test": (te, self.D)}[name]
        d, s = np.meshgrid(np.arange(lo, hi), np.arange(self.S - 1), indexing="ij")
        return (d * self.S + s).ravel()

    def live_assets(self, t):
        d, s = divmod(int(t), self.S)
        return np.isfinite(self.close[d, s])

    def sample_assets(self, t, k, rng):
        live = self.live_assets(t)
        st = self.stock_idx[live[self.stock_idx]]
        n = k - len(self.etf_idx)
        if len(st) > n:
            st = rng.choice(st, n, replace=False)
        idx = np.concatenate([self.etf_idx, st])
        if len(idx) < k:
            rest = np.setdiff1d(self.stock_idx, idx)
            idx = np.concatenate([idx, rng.choice(rest, k - len(idx), replace=False)])
        return idx

    def numpy_batch(self, ts, assets):
        x, mk, ctx, dm, y, e, tm, live = [], [], [], [], [], [], [], []
        for t, a in zip(ts, assets):
            d, s = divmod(int(t), self.S)
            blk = np.asarray(self.Fflat[t - self.L + 1:t + 1])           # [L, N, F] contiguous read
            if self.news:
                blk = np.concatenate([blk, np.asarray(self.Nflat[t - self.L + 1:t + 1])]
                                     + [np.asarray(E[t - self.L + 1:t + 1]) for E in self.Eflat], -1)
            x.append(blk[:, a].transpose(1, 0, 2))
            mk.append(self.Mk[t - self.L + 1:t + 1])
            ctx.append(self.ctx[d, a]); dm.append(self.dM[d])
            y.append(self.fwd[d, s, a]); e.append(self.exc[d, s, a]); tm.append(self.tim[d, s, a])
            live.append(np.isfinite(self.close[d, s, a]))
        return dict(x=np.stack(x), mkt=np.stack(mk), ctx=np.stack(ctx), dmacro=np.stack(dm),
                    asset_id=np.stack(assets), y=np.stack(y), exc=np.stack(e), tim=np.stack(tm),
                    live=np.stack(live))

    def to_device(self, nb, clip):
        dev = self.dev
        x = torch.from_numpy(nb["x"]).to(dev).float()
        present = x[..., self.pi:self.pi + 1]
        x = (x - self.mu) / self.sd * present
        a = torch.from_numpy(nb["asset_id"]).to(dev)
        y = torch.from_numpy(nb["y"].astype(np.float32)).to(dev)
        e = torch.from_numpy(nb["exc"].astype(np.float32)).to(dev)
        tgt = torch.from_numpy(self.is_target[nb["asset_id"]]).to(dev)
        live = torch.from_numpy(nb["live"]).to(dev)
        ok = tgt[..., None] & live[..., None]
        ym = torch.isfinite(y) & ok
        em = torch.isfinite(e) & ok
        tim = torch.from_numpy(nb["tim"].astype(np.int64)).to(dev)
        tim = torch.where(ok, tim, torch.full_like(tim, -1))
        return dict(x=x, mkt=torch.from_numpy(nb["mkt"]).to(dev), ctx=torch.from_numpy(nb["ctx"]).to(dev).float(),
                    dmacro=torch.from_numpy(nb["dmacro"]).to(dev), asset_id=a, is_etf=~tgt, pad=~live,
                    y=torch.nan_to_num(y).clamp(-clip, clip), ym=ym, exc=torch.nan_to_num(e).clamp(-clip, clip),
                    em=em, tim=tim)


def build_model(data, tc, n_ctx, n_dm):
    use_news = tc.news and data.news
    if tc.news and not data.news:
        raise SystemExit("this run uses news features but data/intra/news.npy is missing: run src/news_features.py")
    extra = [b for b in tc.extra.split(",") if b] if use_news else []
    if extra != data.extra[:len(extra)]:
        raise SystemExit(f"run expects feature blocks {extra}, data provides {data.extra}")
    n_feat = data.F_bar + (data.F_news if use_news else 0) + sum(data.block_dims[b] for b in extra)
    n_mkt = data.Mk.shape[1] if use_news else data.Mk_bar
    m = IntradayFormer(n_feat, n_mkt, n_ctx, n_dm, data.N, len(data.horizons), len(Q), 12, tc.model).to(data.dev)
    m.in_dims = (n_feat, n_mkt)          # models without news ignore the extra columns
    return m


def forward(model, b, amp, dev):
    nf, nm = getattr(model, "in_dims", (b["x"].shape[-1], b["mkt"].shape[-1]))
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp and dev.type != "cpu"):
        ret, exc, tim = model(b["x"][..., :nf], b["mkt"][..., :nm], b["ctx"], b["dmacro"], b["asset_id"],
                              b["is_etf"], b["pad"])
    return ret.float(), exc.float(), tim.float()


def losses(ret, exc, tim, b, tc):
    pb = pinball(ret, b["y"], b["ym"].float(), Q)
    pe = pinball(exc, b["exc"], b["em"].float(), Q)
    tt = b["tim"]
    ce = F.cross_entropy(tim.reshape(-1, tim.shape[-1]), tt.reshape(-1).clamp(min=0), reduction="none")
    m = (tt.reshape(-1) >= 0).float()
    ce = (ce * m).sum() / m.sum().clamp(min=1)
    ic = ic_loss(ret[..., MID], b["y"], b["ym"])
    return pb + tc.exc_weight * pe + tc.time_weight * ce + tc.ic_loss_weight * ic, pb, pe, ce, ic


@torch.no_grad()
def predict_ts(model, data, ts, amp, clip=8.0):
    """Full-universe predictions for each timestamp -> numpy dict (on CPU)."""
    model.eval()
    allidx = np.arange(data.N)
    outs = {k: [] for k in ("ret", "exc", "tim", "y", "ym", "e", "em", "t")}
    for t in ts:
        b = data.to_device(data.numpy_batch([t], [allidx]), clip)
        ret, exc, tim = forward(model, b, amp, data.dev)
        outs["ret"].append(ret.cpu().numpy()[0]); outs["exc"].append(exc.cpu().numpy()[0])
        outs["tim"].append(torch.softmax(tim, -1).cpu().numpy()[0])
        outs["y"].append(b["y"].cpu().numpy()[0]); outs["ym"].append(b["ym"].cpu().numpy()[0])
        outs["e"].append(b["exc"].cpu().numpy()[0]); outs["em"].append(b["em"].cpu().numpy()[0])
        outs["t"].append(b["tim"].cpu().numpy()[0])
    model.train()
    return {k: np.stack(v) for k, v in outs.items()}


def rank_ic(p, y, m):
    out = []
    for h in range(y.shape[-1]):
        ics = []
        for i in range(y.shape[0]):
            k = m[i, :, h]
            if k.sum() >= 30:
                ics.append(pd.Series(p[i, k, h]).corr(pd.Series(y[i, k, h]), method="spearman"))
        out.append(float(np.nanmean(ics)) if ics else float("nan"))
    return out


def validate(model, data, tc, ts):
    o = predict_ts(model, data, ts, tc.amp, tc.target_clip)
    ics = rank_ic(o["ret"][..., MID], o["y"], o["ym"])
    m = o["ym"]
    hit = ((np.sign(o["ret"][..., MID]) == np.sign(o["y"])) & m & (o["y"] != 0)).sum() / max((m & (o["y"] != 0)).sum(), 1)
    cov = (((o["y"] >= o["ret"][..., 0]) & (o["y"] <= o["ret"][..., -1])) & m).sum() / max(m.sum(), 1)
    tt = o["t"]; tm = tt >= 0
    pred = o["tim"].argmax(-1)
    t_acc = ((np.abs(pred - tt) <= 1) & tm).sum() / max(tm.sum(), 1)
    return dict(val_ic=ics, val_ic_mean=float(np.nanmean(ics)), val_hit=float(hit), val_cov80=float(cov),
                val_time_pm1=float(t_acc))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="intra")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=500)
    tc, mc = IntraTrain(), IntraConfig()
    for cfg in (tc, mc):
        for f in dataclasses.fields(cfg):
            if f.name == "model":
                continue
            flag = "--" + f.name.replace("_", "-")
            if f.type in (bool, "bool"):
                ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
            else:
                ap.add_argument(flag, type=type(getattr(cfg, f.name)), default=None)
    args = ap.parse_args()
    for cfg in (tc, mc):
        for f in dataclasses.fields(cfg):
            v = getattr(args, f.name, None)
            if v is not None and f.name != "model":
                setattr(cfg, f.name, v)
    tc.model = mc
    return args, tc


def load_cfg(d):
    d = dict(d)
    d.setdefault("news", False)          # runs from before the news features existed
    d.setdefault("ema", 0.0)
    d.setdefault("extra", "")            # runs from before the extra feature blocks existed
    return IntraTrain(**{k: v for k, v in d.items() if k != "model"}, model=IntraConfig(**d["model"]))


def main():
    args, tc = parse()
    run_dir = C.RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    ck_last, ck_best = run_dir / "last.pt", run_dir / "best.pt"
    if args.fresh:
        for f in (ck_last, ck_best, run_dir / "log.jsonl"):
            f.unlink(missing_ok=True)
    state = torch.load(ck_last, map_location="cpu", weights_only=False) if ck_last.exists() else None
    if state:
        tc = load_cfg(state["train_cfg"])
        print(f"resuming '{args.run}' at step {state['step']}")
    torch.manual_seed(tc.seed)
    dev = device()
    data = IntraData(tc.model.lookback, dev, news=tc.news, extra=tc.extra.split(","))
    model = build_model(data, tc, data.ctx.shape[-1], data.dM.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=(0.9, 0.95))
    step, best, bad = 0, -1e9, 0
    if state:
        model.load_state_dict(state["raw"] if "raw" in state else state["model"]); opt.load_state_dict(state["opt"])
        step, best, bad = state["step"], state["best"], state["bad"]
    ema = None
    if tc.ema:   # validated and saved as "model", so eval/predict use the averaged weights
        ema = copy.deepcopy(model).eval()
        if state and "model" in state and "raw" in state:
            ema.load_state_dict(state["model"])
        for p in ema.parameters():
            p.requires_grad_(False)
    train_ts = data.split_ts("train")
    pool = data.split_ts("val")
    if len(pool) == 0:   # e.g. partial download: validate on the last training timestamps instead
        print("warning: no validation days available yet, using the end of the training period")
        pool = train_ts[-5000:]
    val_ts = np.sort(np.random.default_rng(123).choice(pool, min(tc.val_timestamps, len(pool)), replace=False))
    print(f"inputs per bar: {data.F_bar} price/volume + {data.F_news} news + "
          + " + ".join(f"{v} {k}" for k, v in data.block_dims.items()), flush=True)
    print(f"device {dev} | params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | "
          f"train timestamps {len(train_ts):,} ({data.days[2].date()}..) | val sample {len(val_ts)}", flush=True)
    json.dump(dataclasses.asdict(tc), open(run_dir / "config.json", "w"), indent=2)

    def lr_at(s):
        if s < tc.warmup_steps:
            return tc.lr * (s + 1) / tc.warmup_steps
        p = min(1.0, (s - tc.warmup_steps) / max(1, tc.steps - tc.warmup_steps))
        return tc.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    def save(path, extra=None):
        tmp = path.with_suffix(".tmp")
        weights = dict(model=ema.state_dict(), raw=model.state_dict()) if ema else dict(model=model.state_dict())
        torch.save(dict(**weights, opt=opt.state_dict(), step=step, best=best, bad=bad,
                        train_cfg=dataclasses.asdict(tc), **(extra or {})), tmp)
        os.replace(tmp, path)

    stop = {"flag": False}

    def on_signal(sig, frame):
        if stop["flag"]:
            raise KeyboardInterrupt
        print("\nstopping after this step (Ctrl-C again to force)...", flush=True)
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    # background loader: disk reads overlap with GPU work
    q = queue.Queue(maxsize=6)

    def loader(seed):
        rng = np.random.default_rng(seed)
        while not stop["flag"]:
            ts = rng.choice(train_ts, tc.timestamps_per_batch, replace=False)
            assets = [data.sample_assets(t, tc.stocks_per_ts, rng) for t in ts]
            q.put(data.numpy_batch(ts, assets))
    threading.Thread(target=loader, args=(tc.seed * 100003 + step,), daemon=True).start()

    log = open(run_dir / "log.jsonl", "a")
    t_start = t_log = time.time()
    acc = np.zeros(5); n_acc = 0
    model.train()
    while step < tc.steps and not stop["flag"]:
        b = data.to_device(q.get(), tc.target_clip)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ret, exc, tim = forward(model, b, tc.amp, dev)
        loss, pb, pe, ce, ic = losses(ret, exc, tim, b, tc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        step += 1
        if ema:
            d = min(tc.ema, (1 + step) / (10 + step))      # warm-up so early random weights fade fast
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
        acc += [loss.item(), pb.item(), pe.item(), ce.item(), 1 - ic.item()]; n_acc += 1
        if step % 50 == 0:
            dt = (time.time() - t_log) / n_acc
            a = acc / n_acc
            print(f"step {step}/{tc.steps} loss {a[0]:.4f} ret-pinball {a[1]:.4f} hi/lo-pinball {a[2]:.4f} "
                  f"timing-CE {a[3]:.3f} batch-IC {a[4]:+.4f} lr {lr_at(step):.2e} {dt:.2f}s/step "
                  f"eta {dt * (tc.steps - step) / 3600:.1f}h", flush=True)
            log.write(json.dumps(dict(step=step, loss=a[0], pinball=a[1], exc=a[2], ce=a[3], batch_ic=a[4],
                                      sec_per_step=dt)) + "\n"); log.flush()
            acc[:] = 0; n_acc = 0; t_log = time.time()
        if step % args.ckpt_every == 0:
            save(ck_last)
        if step % tc.val_every == 0 or step == tc.steps:
            t0 = time.time()
            v = validate(ema or model, data, tc, val_ts)
            improved = v["val_ic_mean"] > best
            if improved:
                best, bad = v["val_ic_mean"], 0
                save(ck_best, dict(val=v))
            else:
                bad += 1
            print(f"== val @ {step}: rank-IC {dict(zip(data.horizons, ['%+.4f' % x for x in v['val_ic']]))} "
                  f"hit {v['val_hit']:.3f} 80%-cov {v['val_cov80']:.3f} hi/lo-time±5min {v['val_time_pm1']:.3f} "
                  f"{'*best*' if improved else f'(no improvement {bad}/{tc.patience})'} [{time.time() - t0:.0f}s]",
                  flush=True)
            log.write(json.dumps(dict(step=step, **v, best=best)) + "\n"); log.flush()
            if bad >= tc.patience:
                print("early stopping"); break
        if (args.hours and time.time() - t_start > args.hours * 3600) or (args.max_steps and step >= args.max_steps):
            break
    stop["flag"] = True
    save(ck_last)
    print(f"saved {ck_last}. Re-run the same command to resume.")


if __name__ == "__main__":
    main()
