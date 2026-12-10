"""Score every news headline with FinBERT (ProsusAI/finbert): sentiment = P(positive) - P(negative).

Writes data/raw/alpaca_news_sent/YYYY-MM.parquet (id, sent, p_neutral). Skips months already scored
unless the news file is newer. --follow keeps going while news_fetch.py is still downloading.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.data import device

SRC = C.RAW / "alpaca_news"
OUT = C.RAW / "alpaca_news_sent"
MODEL = "ProsusAI/finbert"


class Scorer:
    def __init__(self, dev=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dev = dev or device()
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.m = AutoModelForSequenceClassification.from_pretrained(MODEL).to(self.dev).eval()
        if self.dev.type != "cpu":
            self.m = self.m.half()
        lab = {v: k for k, v in self.m.config.id2label.items()}
        self.pos, self.neg, self.neu = lab["positive"], lab["negative"], lab["neutral"]

    @torch.no_grad()
    def __call__(self, texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.dev)
            out.append(torch.softmax(self.m(**b).logits.float(), -1).cpu().numpy())
        p = np.concatenate(out) if out else np.zeros((0, 3), np.float32)
        return (p[:, self.pos] - p[:, self.neg]).astype(np.float32), p[:, self.neu].astype(np.float32)


def pending():
    todo = []
    for f in sorted(SRC.glob("*.parquet")):
        o = OUT / f.name
        if not o.exists() or o.stat().st_mtime < f.stat().st_mtime:
            todo.append(f)
    return todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", action="store_true", help="keep scoring new months while the download runs")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    scorer = Scorer()
    t0, n = time.time(), 0
    while True:
        todo = pending()
        for f in todo:
            d = pd.read_parquet(f, columns=["id", "headline"])
            s, neu = scorer(d.headline.fillna("").str.slice(0, 300).tolist())
            pd.DataFrame({"id": d.id, "sent": s, "p_neutral": neu}).to_parquet(OUT / f.name, index=False)
            n += len(d)
            print(f"{f.stem}: {len(d):,} headlines | total {n:,} in {(time.time() - t0) / 60:.1f} min", flush=True)
        fetching = any("news_fetch.py" in l for l in __import__("subprocess").run(
            ["ps", "-axo", "command"], capture_output=True, text=True).stdout.splitlines())
        if not args.follow or (not todo and not fetching):
            break
        if not todo:
            time.sleep(60)
    print("sentiment scoring complete", flush=True)


if __name__ == "__main__":
    main()
