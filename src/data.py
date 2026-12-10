"""Loads the feature arrays once onto the GPU and slices (date, assets) windows from there."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Panel:
    def __init__(self, lookback, dev=None, extra=False, splits=None):
        self.dev = dev or device()
        f = np.load(C.DATA / "features.npz")
        a = np.load(C.DATA / "analogs.npz")
        self.dates = f["dates"].astype("datetime64[D]")
        self.symbols, self.names = f["symbols"], f["names"]
        self.is_target, self.is_trended = f["is_target"], f["is_trended"]
        self.feat_names, self.market_names = list(f["feat_names"]), list(f["market_names"])
        self.analog_names = list(a["names"])
        self.token = f["token"]
        self.close = f["close"]
        self.fwd = f["fwd"]
        self.vol = f["vol"]
        self.L = lookback
        self.T, self.N, self.F = f["X"].shape
        H = torch.tensor(C.HORIZONS, dtype=torch.float32)

        self.F_base = self.F
        self.X = torch.from_numpy(f["X"]).to(self.dev)                      # fp16 [T,N,F]
        self.extra_names = []
        if extra:   # 2016+ alt data / events / news / microstructure, appended after the base features
            e = np.load(C.DATA / "daily_extra.npz")
            self.X = torch.cat([self.X, torch.from_numpy(e["Xe"]).to(self.dev)], -1)
            self.extra_names = list(e["names"])
            self.F = self.X.shape[-1]
        self.splits = splits or (C.TRAIN_START, C.VAL_START, C.TEST_START)
        self.M = torch.from_numpy(f["M"]).to(self.dev)                      # [T,Fm]
        self.A = torch.from_numpy(a["A"]).to(self.dev)                      # fp16 [T,N,A]
        y = torch.from_numpy(f["fwd"]) / (torch.from_numpy(f["vol"])[..., None] * H.sqrt())
        ymask = torch.isfinite(y) & torch.from_numpy(self.token)[..., None] & \
            torch.from_numpy(self.is_target)[None, :, None]
        self.y = torch.nan_to_num(y.clamp(-C.TrainConfig.target_clip, C.TrainConfig.target_clip)).to(self.dev)
        self.ymask = ymask.to(self.dev)
        self.tok = torch.from_numpy(self.token).to(self.dev)
        self.is_etf = torch.from_numpy(~self.is_target).to(self.dev)
        self.off = torch.arange(-lookback + 1, 1, device=self.dev)
        self.etf_idx = np.nonzero(~self.is_target)[0]
        self.stock_idx = np.nonzero(self.is_target)[0]

    def split_dates(self, name):
        """Date indices per split; a purge gap of max(H) days separates the splits."""
        gap = max(C.HORIZONS)
        tr0, va0, te0 = (int(np.searchsorted(self.dates, np.datetime64(s)))
                         for s in self.splits)
        tr0 = max(tr0, self.L)
        rng = {"train": (tr0, va0 - gap), "val": (va0, te0 - gap), "test": (te0, self.T)}[name]
        return np.arange(*rng)

    def sample_assets(self, t, k, rng):
        """ETFs always present + a random subset of the stocks listed on date t."""
        live = self.stock_idx[self.token[t, self.stock_idx]]
        n_stock = k - len(self.etf_idx)
        if len(live) > n_stock:
            live = rng.choice(live, n_stock, replace=False)
        idx = np.concatenate([self.etf_idx, live])
        if len(idx) < k:  # pad with absent stocks (masked out)
            dead = np.setdiff1d(self.stock_idx, idx)
            idx = np.concatenate([idx, rng.choice(dead, k - len(idx), replace=False)])
        return idx

    def batch(self, ts, asset_idx):
        """ts: [B] date indices, asset_idx: [B, K] asset indices -> model inputs on device."""
        t = torch.as_tensor(ts, device=self.dev)
        a = torch.as_tensor(asset_idx, device=self.dev)
        rows = t[:, None] + self.off[None]                                  # [B, L]
        x = self.X[rows[:, :, None], a[:, None, :]]                         # [B, L, K, F]
        x = x.permute(0, 2, 1, 3).float()
        mkt = self.M[rows]                                                  # [B, L, Fm]
        tb = t[:, None]
        return dict(
            x=x, mkt=mkt, analog=self.A[tb, a].float(), asset_id=a, is_etf=self.is_etf[a],
            pad=~self.tok[tb, a], y=self.y[tb, a], ymask=self.ymask[tb, a],
        )
