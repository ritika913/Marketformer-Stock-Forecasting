"""Train MarketFormer. Safe to stop at any time (Ctrl-C) and resume with the same command.

  python src/train.py                      # train / resume run "main"
  python src/train.py --run big --d-model 512 --temporal-layers 6
  python src/train.py --fresh              # discard the run's checkpoint and start over
  python src/train.py --hours 10           # stop (and save) after 10 hours
"""
import argparse
import copy
import dataclasses
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.data import Panel
from src.model import MarketFormer, ic_loss, n_params, pinball


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--hours", type=float, default=0, help="stop after this many hours (0 = no limit)")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N steps")
    ap.add_argument("--val-every", type=int, default=0, help="validate every N steps (0 = once per epoch)")
    ap.add_argument("--ckpt-every", type=int, default=200)
    tc, mc = C.TrainConfig(), C.ModelConfig()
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


def build_model(panel, tc):
    n_feat = panel.F if tc.extra else panel.F_base
    if tc.extra and panel.F == panel.F_base:
        raise SystemExit("this run uses data/daily_extra.npz: build the Panel with extra=True")
    m = MarketFormer(
        n_feat=n_feat, n_mkt=panel.M.shape[1], n_analog=panel.A.shape[2], n_assets=panel.N,
        n_horizons=len(C.HORIZONS), n_quantiles=len(C.QUANTILES), cfg=tc.model, ckpt=tc.checkpointing,
    ).to(panel.dev)
    m.n_feat = n_feat                    # models without the extra block ignore those columns
    return m


def make_panel(tc, any_extra=None):
    return Panel(tc.model.lookback, extra=tc.extra if any_extra is None else any_extra,
                 splits=(tc.train_start, tc.val_start, tc.test_start))


def load_tc(d):
    return C.TrainConfig(**{k: v for k, v in d.items() if k != "model"}, model=C.ModelConfig(**d["model"]))


def autocast(dev, enabled):
    return torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=enabled and dev.type != "cpu")


@torch.no_grad()
def predict_dates(model, panel, ts, amp=True):
    """Full-universe predictions for each date in ts -> (pred [len, N, H, Q], y, ymask) on CPU."""
    model.eval()
    all_idx = np.arange(panel.N)[None]
    preds, ys, ms = [], [], []
    for t in ts:
        b = panel.batch(np.array([t]), all_idx)
        with autocast(panel.dev, amp):
            p = model(b["x"][..., :getattr(model, "n_feat", b["x"].shape[-1])], b["mkt"], b["analog"],
                      b["asset_id"], b["is_etf"], b["pad"])
        preds.append(p.float().cpu()); ys.append(b["y"].cpu()); ms.append(b["ymask"].cpu())
    model.train()
    return torch.cat(preds), torch.cat(ys), torch.cat(ms)


def rank_ic(pred, y, mask):
    """Mean cross-sectional Spearman IC per horizon."""
    out = []
    for h in range(y.shape[-1]):
        ics = []
        for d in range(y.shape[0]):
            m = mask[d, :, h]
            if m.sum() < 20:
                continue
            a = pred[d, m, h].argsort().argsort().float()
            b = y[d, m, h].argsort().argsort().float()
            ics.append(torch.corrcoef(torch.stack([a, b]))[0, 1].item())
        out.append(float(np.nanmean(ics)) if ics else float("nan"))
    return out


def validate(model, panel, tc, stride=2):
    ts = panel.split_dates("val")[::stride]
    pred, y, m = predict_dates(model, panel, ts, tc.amp)
    mid = len(C.QUANTILES) // 2
    pl = pinball(pred, y, m.float(), C.QUANTILES).item()
    ics = rank_ic(pred[..., mid], y, m)
    hit = ((torch.sign(pred[..., mid]) == torch.sign(y)) & m).sum().item() / max(m.sum().item(), 1)
    lo, hi = pred[..., 0], pred[..., -1]
    cov = (((y >= lo) & (y <= hi)) & m).sum().item() / max(m.sum().item(), 1)
    return dict(val_pinball=pl, val_ic=ics, val_ic_mean=float(np.mean(ics)), val_hit=hit, val_cov80=cov)


def main():
    args, tc = parse()
    run_dir = C.RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    ck_last, ck_best = run_dir / "last.pt", run_dir / "best.pt"
    if args.fresh:
        for f in (ck_last, ck_best, run_dir / "log.jsonl"):
            f.unlink(missing_ok=True)

    state = torch.load(ck_last, map_location="cpu", weights_only=False) if ck_last.exists() else None
    if state:  # architecture comes from the checkpoint so resume never mismatches
        tc = load_tc(state["train_cfg"])
        print(f"resuming run '{args.run}' from epoch {state['epoch']} step {state['step']}")

    torch.manual_seed(tc.seed)
    panel = make_panel(tc)
    model = build_model(panel, tc)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=(0.9, 0.95))
    train_ts = panel.split_dates("train")
    steps_per_epoch = len(train_ts) // tc.dates_per_batch
    total_steps = steps_per_epoch * tc.epochs

    def lr_at(step):
        if step < tc.warmup_steps:
            return tc.lr * (step + 1) / tc.warmup_steps
        p = (step - tc.warmup_steps) / max(1, total_steps - tc.warmup_steps)
        return tc.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    epoch, step, pos, best, bad = 0, 0, 0, -1e9, 0
    if state:
        model.load_state_dict(state.get("raw", state["model"])); opt.load_state_dict(state["opt"])
        epoch, step, pos, best, bad = state["epoch"], state["step"], state["pos"], state["best"], state["bad"]
    ema = None
    if tc.ema:   # validated and saved as "model", so evaluate/predict use the averaged weights
        ema = copy.deepcopy(model).eval()
        if state and "raw" in state:
            ema.load_state_dict(state["model"])
        for p in ema.parameters():
            p.requires_grad_(False)

    print(f"device {panel.dev} | params {n_params(model) / 1e6:.1f}M | assets {panel.N} | "
          f"train dates {len(train_ts)} | {steps_per_epoch} steps/epoch")
    json.dump(dataclasses.asdict(tc), open(run_dir / "config.json", "w"), indent=2)

    def save(path, extra=None):
        tmp = path.with_suffix(".tmp")
        w = dict(model=ema.state_dict(), raw=model.state_dict()) if ema is not None else dict(model=model.state_dict())
        torch.save(dict(**w, opt=opt.state_dict(), epoch=epoch, step=step, pos=pos,
                        best=best, bad=bad, train_cfg=dataclasses.asdict(tc), **(extra or {})), tmp)
        os.replace(tmp, path)

    stop = {"flag": False}

    def on_signal(sig, frame):
        if stop["flag"]:
            raise KeyboardInterrupt
        print("\nstopping after this step (Ctrl-C again to force)...", flush=True)
        stop["flag"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    log = open(run_dir / "log.jsonl", "a")
    t_start, t_log = time.time(), time.time()
    run_loss = run_pb = run_ic = 0.0
    n_log = 0
    mid = len(C.QUANTILES) // 2
    model.train()
    while epoch < tc.epochs and not stop["flag"]:
        order = np.random.default_rng(tc.seed * 1000 + epoch).permutation(train_ts)
        rng = np.random.default_rng(tc.seed * 1000 + epoch + 7919 * pos)
        while pos + tc.dates_per_batch <= len(order):
            ts = order[pos:pos + tc.dates_per_batch]
            idx = np.stack([panel.sample_assets(t, tc.stocks_per_date, rng) for t in ts])
            b = panel.batch(ts, idx)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with autocast(panel.dev, tc.amp):
                pred = model(b["x"], b["mkt"], b["analog"], b["asset_id"], b["is_etf"], b["pad"])
            pred = pred.float()
            m = b["ymask"].float()
            pb = pinball(pred, b["y"], m, C.QUANTILES)
            ic = ic_loss(pred[..., mid], b["y"], b["ymask"])
            loss = pb + tc.ic_loss_weight * ic
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            if ema is not None:
                d = min(tc.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
            step += 1; pos += tc.dates_per_batch
            run_loss += loss.item(); run_pb += pb.item(); run_ic += 1 - ic.item(); n_log += 1

            if step % 25 == 0:
                dt = (time.time() - t_log) / n_log
                print(f"ep {epoch} step {step} [{pos // tc.dates_per_batch}/{steps_per_epoch}] "
                      f"loss {run_loss / n_log:.4f} pinball {run_pb / n_log:.4f} batch-IC {run_ic / n_log:+.4f} "
                      f"lr {lr_at(step):.2e} {dt:.2f}s/step eta-epoch {dt * (steps_per_epoch - pos // tc.dates_per_batch) / 60:.0f}m",
                      flush=True)
                log.write(json.dumps(dict(step=step, epoch=epoch, loss=run_loss / n_log, pinball=run_pb / n_log,
                                          batch_ic=run_ic / n_log, sec_per_step=dt)) + "\n"); log.flush()
                run_loss = run_pb = run_ic = 0.0; n_log = 0; t_log = time.time()
            if step % args.ckpt_every == 0:
                save(ck_last)
            hit_limit = (args.hours and time.time() - t_start > args.hours * 3600) or \
                        (args.max_steps and step >= args.max_steps)
            if args.val_every and step % args.val_every == 0:
                best, bad = run_val(ema or model, panel, tc, step, epoch, best, bad, save, ck_best, log)
                hit_limit = hit_limit or bad >= tc.patience
            if stop["flag"] or hit_limit:
                stop["flag"] = True
                break
        if stop["flag"]:
            break
        epoch += 1; pos = 0
        if not args.val_every:
            best, bad = run_val(ema or model, panel, tc, step, epoch, best, bad, save, ck_best, log)
        save(ck_last)
        if bad >= tc.patience:
            print(f"early stopping: no val improvement for {bad} evaluations")
            break
    save(ck_last)
    print(f"saved checkpoint -> {ck_last}. Re-run the same command to resume.")


def run_val(model, panel, tc, step, epoch, best, bad, save, ck_best, log):
    t0 = time.time()
    v = validate(model, panel, tc, stride=tc.val_stride)
    score = v["val_ic_mean"]
    improved = score > best
    if improved:
        best, bad = score, 0
        save(ck_best, dict(val=v))
    else:
        bad += 1
    print(f"== val @ step {step}: rank-IC {['%+.4f' % x for x in v['val_ic']]} hit {v['val_hit']:.4f} "
          f"80%-cov {v['val_cov80']:.3f} pinball {v['val_pinball']:.4f} "
          f"{'*best*' if improved else f'(no improvement {bad}/{tc.patience})'} [{time.time() - t0:.0f}s]", flush=True)
    log.write(json.dumps(dict(step=step, epoch=epoch, **v, best=best)) + "\n"); log.flush()
    return best, bad


if __name__ == "__main__":
    main()
