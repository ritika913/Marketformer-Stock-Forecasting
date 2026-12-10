"""IntradayFormer: the daily MarketFormer design applied to 5-minute bars.

  bar history (156 x 5 min = 2 sessions) --patch Transformer--> per-stock vector
  + the stock's daily-model features as of the previous close + learned stock identity
  + market state (proxy ETFs, breadth, calendar, previous close's macro picture) via FiLM
  --> cross-sectional Transformer over every stock/ETF at the same moment (peers, lead/lag)
  --> heads: return quantiles at +15m/+30m/+1h/+2h/close, next-hour high/low quantiles,
             and a distribution over which 5-minute bucket the high / low happens in.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import PatchEncoder, Stack, ic_loss, pinball  # noqa: F401  (re-exported for train/eval)


@dataclass
class IntraConfig:
    lookback: int = 156
    patch: int = 6
    d_model: int = 384
    n_heads: int = 8
    temporal_layers: int = 4
    market_layers: int = 2
    cross_layers: int = 4
    ff_mult: int = 4
    dropout: float = 0.15
    stock_emb_dim: int = 64


def monotone(out, nq):
    mid = nq // 2
    med = out[..., mid:mid + 1]
    up = torch.cumsum(F.softplus(out[..., mid + 1:]) + 1e-3, -1)
    dn = torch.cumsum(F.softplus(out[..., :mid].flip(-1)) + 1e-3, -1).flip(-1)
    return torch.cat([med - dn, med, med + up], -1)


class IntradayFormer(nn.Module):
    def __init__(self, n_bar, n_mkt, n_ctx, n_dmacro, n_assets, n_h, n_q, n_buckets, cfg, ckpt=False):
        super().__init__()
        d = cfg.d_model
        self.nh, self.nq, self.nb = n_h, n_q, n_buckets
        self.stock_enc = PatchEncoder(n_bar, cfg, cfg.temporal_layers, ckpt)
        self.mkt_enc = PatchEncoder(n_mkt, cfg, cfg.market_layers, ckpt)
        self.dmacro = nn.Sequential(nn.Linear(n_dmacro, d), nn.GELU(), nn.Linear(d, d))
        self.ctx = nn.Sequential(nn.Linear(n_ctx, d), nn.GELU(), nn.Linear(d, d))
        self.asset_emb = nn.Embedding(n_assets, cfg.stock_emb_dim)
        self.type_emb = nn.Embedding(3, d)
        self.fuse = nn.Linear(d + cfg.stock_emb_dim, d)
        self.film = nn.Linear(d, 2 * d)
        self.cross = Stack(cfg.cross_layers, d, cfg.n_heads, cfg.ff_mult, cfg.dropout, ckpt)
        self.trunk = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg.dropout))
        self.ret_head = nn.Linear(d, n_h * n_q)
        self.exc_head = nn.Linear(d, 2 * n_q)
        self.time_head = nn.Linear(d, 2 * n_buckets)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, mkt, ctx, dmacro, asset_id, is_etf, pad):
        """x [B,N,L,F]  mkt [B,L,Fm]  ctx [B,N,Fc]  dmacro [B,Fd]  asset_id/is_etf/pad [B,N]"""
        B, N, L, Fe = x.shape
        h, _ = self.stock_enc(x.reshape(B * N, L, Fe))
        h = h.reshape(B, N, -1)
        m, _ = self.mkt_enc(mkt)
        m = m + self.dmacro(dmacro)
        h = self.fuse(torch.cat([h, self.asset_emb(asset_id)], -1)) + self.ctx(ctx) + self.type_emb(is_etf.long())
        g, b = self.film(m).chunk(2, -1)
        h = h * (1 + g[:, None]) + b[:, None]
        z = torch.cat([(m + self.type_emb.weight[2])[:, None], h], 1)
        zpad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        z = self.cross(z, zpad)[:, 1:]
        t = self.trunk(torch.cat([z, h], -1))
        ret = monotone(self.ret_head(t).reshape(B, N, self.nh, self.nq), self.nq)
        exc = monotone(self.exc_head(t).reshape(B, N, 2, self.nq), self.nq)
        tim = self.time_head(t).reshape(B, N, 2, self.nb)
        return ret, exc, tim
