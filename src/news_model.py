"""News-reading model: FinBERT fine-tuned on what stocks actually did *after* each article.

  python src/news_model.py train            # ~4-6 h on an M4; Ctrl-C saves, rerun resumes
  python src/news_model.py eval             # test-period report vs plain FinBERT sentiment
  python src/news_model.py eval --split val

Input : "TICKER. headline. summary" (<= 96 tokens) + what the stock did just before the article
        (last 30 min, since the previous close), time of day, overnight flag, #stocks tagged, volatility, weekday.
Output: quantiles (10/25/50/75/90%) of three market-relative, volatility-scaled moves after the article:
        imm (next 30 min; for overnight news: previous close -> 09:35, i.e. the opening gap),
        drift (from there to the close), nextday (next session close-to-close).
Data  : data/news_model/pairs.parquet (src/news_labels.py). Train < 2024, val 2024, test >= 2025.
"""
import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.data import device

DIR = C.DATA / "news_model"
RUN = C.RUNS / "news_model"
BASE = "ProsusAI/finbert"
TARGETS = ["imm", "drift", "nextday"]
NUM = ["pre30", "preday", "tod", "overnight", "log_tags", "log_sig"]
Q = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
MAXLEN = 96


class NewsModel(nn.Module):
    def __init__(self, n_num):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(BASE)
        h = self.enc.config.hidden_size
        self.num = nn.Sequential(nn.Linear(n_num, 64), nn.GELU(), nn.Linear(64, 64))
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h + 64, 256), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(256, len(TARGETS) * len(Q)))

    def forward(self, ids, mask, num):
        z = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        out = self.head(torch.cat([z, self.num(num)], -1)).view(-1, len(TARGETS), len(Q))
        mid = len(Q) // 2   # monotone quantiles around the median
        up = torch.cumsum(nn.functional.softplus(out[..., mid + 1:]) + 1e-3, -1)
        dn = torch.cumsum(nn.functional.softplus(out[..., :mid].flip(-1)) + 1e-3, -1).flip(-1)
        med = out[..., mid:mid + 1]
        return torch.cat([med - dn, med, med + up], -1)


def load_data():
    """Pairs + pre-tokenised text (cached) + standardised numeric inputs."""
    df = pd.read_parquet(DIR / "pairs.parquet")
    cache = DIR / "tokens.npz"
    if cache.exists() and cache.stat().st_mtime > (DIR / "pairs.parquet").stat().st_mtime:
        t = np.load(cache)
        ids, lens = t["ids"], t["lens"]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BASE)
        enc = tok(df.text.tolist(), truncation=True, max_length=MAXLEN, padding="max_length")
        ids = np.asarray(enc["input_ids"], dtype=np.int32)
        lens = np.asarray(enc["attention_mask"], dtype=np.int8).sum(1).astype(np.int16)
        np.savez(cache, ids=ids, lens=lens)
    tr = (df.split == "train").to_numpy()
    num = df[NUM].to_numpy(np.float32)
    mu, sd = num[tr].mean(0), num[tr].std(0) + 1e-6
    dow = np.eye(5, dtype=np.float32)[df.dow.clip(0, 4).to_numpy()]
    num = np.concatenate([(num - mu) / sd, dow], 1)
    return df, ids, lens, num


def batches(idx, lens, bs, rng):
    """Length-bucketed batches (similar lengths together -> less padding), in random order."""
    idx = rng.permutation(idx)
    chunks = [idx[i:i + bs * 50] for i in range(0, len(idx), bs * 50)]
    out = []
    for ch in chunks:
        ch = ch[np.argsort(lens[ch], kind="stable")]
        out += [ch[i:i + bs] for i in range(0, len(ch), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def to_dev(ix, ids, lens, num, df, dev):
    L = int(lens[ix].max())
    t_ids = torch.from_numpy(ids[ix, :L].astype(np.int64)).to(dev)
    mask = (torch.arange(L)[None] < torch.from_numpy(lens[ix].astype(np.int64))[:, None]).long().to(dev)
    y = torch.from_numpy(df[TARGETS].to_numpy(np.float32)[ix]).to(dev)
    w = torch.from_numpy(df.w.to_numpy(np.float32)[ix]).to(dev)
    return t_ids, mask, torch.from_numpy(num[ix]).to(dev), y, w


def amp_dtype(dev):
    if dev.type == "cpu":
        return None
    try:
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            torch.ones(8, 8, device=dev) @ torch.ones(8, 8, device=dev)
        return torch.bfloat16            # M2/M3/M4: native bf16, no loss scaling needed
    except Exception:
        return None                      # M1: plain fp32 (fp16 fine-tuning of BERT is unstable without scaling)


@torch.no_grad()
def predict(model, ix, ids, lens, num, df, dev, dt, bs=256):
    model.eval()
    out = []
    order = ix[np.argsort(lens[ix], kind="stable")]
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        t_ids, mask, nm, _, _ = to_dev(b, ids, lens, num, df, dev)
        with torch.autocast(device_type=dev.type, dtype=dt or torch.float32, enabled=dt is not None):
            out.append(model(t_ids, mask, nm).float().cpu().numpy())
    model.train()
    return np.concatenate(out), order      # predictions [n, targets, quantiles], aligned with df rows `order`


def ic(a, b):
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def scores(pred_med, d):
    """IC per target and session type; 'score' is what model selection maximises."""
    on = d.overnight.to_numpy() == 1
    r = {}
    for j, k in enumerate(TARGETS):
        y = d[k].to_numpy()
        r[f"{k}_overnight"] = ic(pred_med[on, j], y[on])
        r[f"{k}_session"] = ic(pred_med[~on, j], y[~on])
    r["score"] = float(np.mean([r["imm_overnight"], r["drift_overnight"], r["imm_session"], r["drift_session"]]))
    return r


def train(args):
    dev = device()
    dt = amp_dtype(dev)
    RUN.mkdir(parents=True, exist_ok=True)
    df, ids, lens, num = load_data()
    tr = np.nonzero((df.split == "train").to_numpy())[0]
    va_all = np.nonzero((df.split == "val").to_numpy())[0]
    va = np.sort(np.random.default_rng(0).choice(va_all, min(args.val_n, len(va_all)), replace=False))
    model = NewsModel(num.shape[1]).to(dev)
    enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.")]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": args.lr}, {"params": head_p, "lr": args.lr * 20}],
                            weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr) / args.bs)
    total = steps_per_epoch * args.epochs
    base = [g["lr"] for g in opt.param_groups]
    state = torch.load(RUN / "last.pt", map_location="cpu", weights_only=False) if (RUN / "last.pt").exists() and not args.fresh else None
    epoch, pos, step, best = 0, 0, 0, -1e9
    if state:
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        epoch, pos, step, best = state["epoch"], state["pos"], state["step"], state["best"]
        print(f"resuming at epoch {epoch} batch {pos} (step {step})")
    print(f"device {dev} | precision {'bf16' if dt else 'fp32'} | train pairs {len(tr):,} | val sample {len(va):,} | "
          f"{steps_per_epoch:,} steps/epoch x {args.epochs}", flush=True)
    qd = Q.to(dev)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *a: (print("\nstopping after this step..."), stop.update(flag=True)))
    signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))

    def save(path, extra=None):
        tmp = path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict() if path.name == "last.pt" else None,
                        epoch=epoch, pos=pos, step=step, best=best, n_num=num.shape[1], **(extra or {})), tmp)
        os.replace(tmp, path)

    log = open(RUN / "log.jsonl", "a")
    t_log, acc, n_acc = time.time(), 0.0, 0
    model.train()
    while epoch < args.epochs and not stop["flag"]:
        bl = batches(tr, lens, args.bs, np.random.default_rng(1000 + epoch))
        while pos < len(bl) and not stop["flag"]:
            frac = step / total
            mult = min(1.0, (step + 1) / args.warmup) * max(0.02, 1 - frac)
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * mult
            t_ids, mask, nm, y, w = to_dev(bl[pos], ids, lens, num, df, dev)
            with torch.autocast(device_type=dev.type, dtype=dt or torch.float32, enabled=dt is not None):
                p = model(t_ids, mask, nm)
            p = p.float()
            e = y[..., None] - p
            loss = (torch.maximum(qd * e, (qd - 1) * e).mean((1, 2)) * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1; pos += 1; acc += loss.item(); n_acc += 1
            if step % 100 == 0:
                dt_s = (time.time() - t_log) / n_acc
                print(f"epoch {epoch} step {step}/{total} loss {acc / n_acc:.4f} {dt_s:.2f}s/step "
                      f"eta {dt_s * (total - step) / 3600:.1f}h", flush=True)
                log.write(json.dumps(dict(step=step, loss=acc / n_acc, sec_per_step=dt_s)) + "\n"); log.flush()
                t_log, acc, n_acc = time.time(), 0.0, 0
            if step % 500 == 0:
                save(RUN / "last.pt")
            if step % args.val_every == 0 or (args.max_steps and step >= args.max_steps):
                pr, order = predict(model, va, ids, lens, num, df, dev, dt)
                s = scores(pr[:, :, 2], df.iloc[order])
                improved = s["score"] > best
                if improved:
                    best = s["score"]; save(RUN / "best.pt", dict(val=s))
                print("== val @ %d: " % step + " ".join(f"{k} {v:+.4f}" for k, v in s.items())
                      + (" *best*" if improved else ""), flush=True)
                log.write(json.dumps(dict(step=step, **s)) + "\n"); log.flush()
            if args.max_steps and step >= args.max_steps:
                stop["flag"] = True
        if not stop["flag"]:
            epoch += 1; pos = 0
    save(RUN / "last.pt")
    print("saved; rerun to resume" if stop["flag"] else "training complete", flush=True)


def evaluate(args):
    dev = device()
    dt = amp_dtype(dev)
    df, ids, lens, num = load_data()
    st = torch.load(RUN / "best.pt", map_location="cpu", weights_only=False)
    model = NewsModel(st["n_num"]).to(dev)
    model.load_state_dict(st["model"])
    ix = np.nonzero((df.split == args.split).to_numpy())[0]
    pr, order = predict(model, ix, ids, lens, num, df, dev, dt)
    d = df.iloc[order].reset_index(drop=True)
    pd.DataFrame({"id": d.id, "symbol": d.symbol, **{f"{k}_q{int(q * 100)}": pr[:, j, i]
                  for j, k in enumerate(TARGETS) for i, q in enumerate(Q.tolist())}}
                 ).to_parquet(RUN / f"pred_{args.split}.parquet", index=False)
    on = d.overnight.to_numpy() == 1
    lines = [f"# News model vs plain FinBERT sentiment — {args.split} ({d.day.min().date()} → {d.day.max().date()})\n",
             "IC = rank correlation between the prediction and what the stock then did (market-relative). "
             "Direction = how often the predicted sign was right; 'strong' = the 20% most confident calls.\n",
             "| articles | what is predicted | n | FinBERT IC | model IC | FinBERT direction (strong) | model direction (strong) | model 80% range coverage |",
             "|---|---|---|---|---|---|---|---|"]
    for name, m in [("overnight / pre-market", on), ("during market hours", ~on)]:
        for j, k in enumerate(TARGETS):
            y, pm, fb = d[k].to_numpy()[m], pr[m, j, 2], d.finbert.to_numpy()[m]
            nz = y != 0

            def strong_hit(sc):
                cut = np.quantile(np.abs(sc), 0.8)
                s_ = (np.abs(sc) >= cut) & nz
                return (np.sign(sc[s_]) == np.sign(y[s_])).mean()
            cov = ((y >= pr[m, j, 0]) & (y <= pr[m, j, -1])).mean()
            label = {"imm": "opening gap (prev close → 09:35)" if "overnight" in name else "next 30 min",
                     "drift": "open → close" if "overnight" in name else "rest of the day",
                     "nextday": "next day"}[k]
            lines.append(f"| {name} | {label} | {m.sum():,} | {ic(fb, y):+.4f} | {ic(pm, y):+.4f} | "
                         f"{strong_hit(fb):.3f} | {strong_hit(pm):.3f} | {cov:.3f} |")
    (RUN / f"report_{args.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-n", type=int, default=30000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
