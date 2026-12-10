"""MarketFormer: temporal encoder per asset -> cross-asset attention -> quantile heads.

  1. Temporal encoder (shared by every stock/ETF): the last `lookback` days of features are cut
     into patches of `patch` days, each patch is a token, a Transformer reads them, and an
     attention-pool produces one vector per asset. Market/macro history gets its own encoder.
  2. Every asset vector is enriched with a learned identity embedding, its historical-analog
     summary and FiLM-conditioning on the market state.
  3. Cross-sectional Transformer: all assets on the same date attend to each other plus a market
     token. This is where "AMD is ripping, so NVDA probably follows" style lead/lag and sector
     co-movement is learned.
  4. Heads output monotone quantiles of the volatility-scaled forward return for each horizon.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class Block(nn.Module):
    def __init__(self, d, heads, ff_mult, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d * ff_mult, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.n2(x)))


class Stack(nn.Module):
    def __init__(self, n, d, heads, ff_mult, dropout, ckpt):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, heads, ff_mult, dropout) for _ in range(n))
        self.norm = nn.LayerNorm(d)
        self.ckpt = ckpt

    def forward(self, x, pad_mask=None):
        for b in self.blocks:
            if self.ckpt and self.training:
                x = checkpoint(b, x, pad_mask, use_reentrant=False)
            else:
                x = b(x, pad_mask)
        return self.norm(x)


class PatchEncoder(nn.Module):
    """[B, L, F] daily features -> [B, d] summary + [B, P, d] tokens."""

    def __init__(self, n_feat, cfg, n_layers, ckpt):
        super().__init__()
        self.patch = cfg.patch
        self.n_patches = cfg.lookback // cfg.patch
        d = cfg.d_model
        self.embed = nn.Sequential(nn.Linear(n_feat * cfg.patch, d), nn.GELU(), nn.Linear(d, d))
        self.recent = nn.Linear(n_feat * 5, d)          # explicit high-res view of the last 5 days
        self.pos = nn.Parameter(torch.randn(1, self.n_patches + 1, d) * 0.02)
        self.stack = Stack(n_layers, d, cfg.n_heads, cfg.ff_mult, cfg.dropout, ckpt)
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)

    def forward(self, x):
        B, L, Fe = x.shape
        p = x.reshape(B, self.n_patches, self.patch * Fe)
        tok = torch.cat([self.embed(p), self.recent(x[:, -5:].reshape(B, -1))[:, None]], 1) + self.pos
        tok = self.stack(tok)
        pooled, _ = self.pool(self.pool_q.expand(B, -1, -1), tok, tok, need_weights=False)
        return pooled[:, 0] + tok[:, -1], tok


class MarketFormer(nn.Module):
    def __init__(self, n_feat, n_mkt, n_analog, n_assets, n_horizons, n_quantiles, cfg, ckpt=True):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.nh, self.nq = n_horizons, n_quantiles
        self.stock_enc = PatchEncoder(n_feat, cfg, cfg.temporal_layers, ckpt)
        self.mkt_enc = PatchEncoder(n_mkt, cfg, cfg.market_layers, ckpt)
        self.asset_emb = nn.Embedding(n_assets, cfg.stock_emb_dim)
        self.type_emb = nn.Embedding(3, d)               # 0 stock, 1 context ETF, 2 market token
        self.analog = nn.Sequential(nn.Linear(n_analog, d), nn.GELU(), nn.Linear(d, d))
        self.fuse = nn.Linear(d + cfg.stock_emb_dim, d)
        self.film = nn.Linear(d, 2 * d)
        self.cross = Stack(cfg.cross_layers, d, cfg.n_heads, cfg.ff_mult, cfg.dropout, ckpt)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(d, n_horizons * n_quantiles))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, mkt, analog, asset_id, is_etf, pad):
        """
        x:      [B, N, L, F] per-asset history      mkt:    [B, L, Fm] market history
        analog: [B, N, A]                            asset_id/is_etf: [B, N] long / bool
        pad:    [B, N] True where the asset is absent on that date
        returns [B, N, H, Q] quantiles of vol-scaled forward returns
        """
        B, N, L, Fe = x.shape
        h, _ = self.stock_enc(x.reshape(B * N, L, Fe))
        h = h.reshape(B, N, -1)
        m, _ = self.mkt_enc(mkt)                                       # [B, d]
        h = self.fuse(torch.cat([h, self.asset_emb(asset_id)], -1)) + self.analog(analog)
        h = h + self.type_emb(is_etf.long())
        g, b = self.film(m).chunk(2, -1)
        h = h * (1 + g[:, None]) + b[:, None]
        mtok = (m + self.type_emb.weight[2])[:, None]
        z = torch.cat([mtok, h], 1)
        zpad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        z = self.cross(z, zpad)[:, 1:]
        out = self.head(torch.cat([z, h], -1)).reshape(B, N, self.nh, self.nq)
        # monotone quantiles: median + cumulative softplus spreads either side
        mid = self.nq // 2
        med = out[..., mid:mid + 1]
        up = torch.cumsum(F.softplus(out[..., mid + 1:]) + 1e-3, -1)
        dn = torch.cumsum(F.softplus(out[..., :mid].flip(-1)) + 1e-3, -1).flip(-1)
        return torch.cat([med - dn, med, med + up], -1)


def pinball(pred, y, mask, quantiles):
    q = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype)
    e = y[..., None] - pred
    loss = torch.maximum(q * e, (q - 1) * e).mean(-1)
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def ic_loss(pred_med, y, mask):
    """1 - cross-sectional Pearson correlation per (date, horizon); pushes good *ranking*."""
    m = mask.float()
    n = m.sum(1, keepdim=True).clamp(min=2)
    pm = (pred_med * m).sum(1, keepdim=True) / n
    ym = (y * m).sum(1, keepdim=True) / n
    pc, yc = (pred_med - pm) * m, (y - ym) * m
    # eps inside the sqrt: sqrt(0) has an infinite gradient (all-masked date/horizon -> NaN grads)
    corr = (pc * yc).sum(1) / ((pc.pow(2).sum(1) + 1e-8).sqrt() * (yc.pow(2).sum(1) + 1e-8).sqrt() + 1e-6)
    ok = (m.sum(1) > 10).float()
    return ((1 - corr) * ok).sum() / ok.sum().clamp(min=1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
