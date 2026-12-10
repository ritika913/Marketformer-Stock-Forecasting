"""Central configuration for the US stock forecasting project."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
RUNS = ROOT / "runs"

HF_US = "yadavsaurabh/us-stocks-and-search-trends"
HF_MACRO = "yadavsaurabh/macro-markets"

# ---- universe -------------------------------------------------------------
N_STOCKS = 500                 # most liquid US common stocks (prediction targets)
PANEL_START = "1990-01-01"     # history loaded (features + analog database)
LIQUIDITY_FROM = "2025-09-01"  # window used to rank liquidity

# ETFs live in the cross-sectional attention as context "peers" but are not scored.
CONTEXT_ETFS = [
    "SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY",
    "XLP", "XLU", "XLB", "XLRE", "XLC", "IGV", "KRE", "XBI", "ARKK", "TLT", "HYG", "GLD",
]

# Macro series -> market-context sequence. Lagged one day when their daily bar closes
# after the US cash close (futures, FX, crypto) so nothing peeks past 16:00 ET.
MACRO = {
    # symbol: (kind, lag_days)   kind: "ret" = use log returns, "level" = rates / vol indices
    "^GSPC": ("ret", 0), "^NDX": ("ret", 0), "^RUT": ("ret", 0), "^SOX": ("ret", 0),
    "^DJI": ("ret", 0), "^NYA": ("ret", 0),
    "^VIX": ("level", 0), "^VVIX": ("level", 0),
    "^IRX": ("level", 0), "^FVX": ("level", 0), "^TNX": ("level", 0), "^TYX": ("level", 0),
    "^FTSE": ("ret", 0), "^GDAXI": ("ret", 0), "^STOXX50E": ("ret", 0), "^N225": ("ret", 0),
    "^HSI": ("ret", 0), "000001.SS": ("ret", 0), "^KS11": ("ret", 0), "^TWII": ("ret", 0),
    "DX-Y.NYB": ("ret", 1), "EURUSD=X": ("ret", 1), "JPY=X": ("ret", 1), "CNY=X": ("ret", 1),
    "CL=F": ("ret", 1), "GC=F": ("ret", 1), "HG=F": ("ret", 1), "NG=F": ("ret", 1),
    "SI=F": ("ret", 1), "ZN=F": ("ret", 1), "ZC=F": ("ret", 1),
    "BTC-USD": ("ret", 1), "ETH-USD": ("ret", 1),
}

HORIZONS = (1, 5, 20)                     # trading days ahead
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)

# ---- splits (purged by max horizon at each boundary) ------------------------
TRAIN_START = "1998-01-01"
VAL_START = "2019-01-01"
TEST_START = "2022-01-01"

# intraday (5-minute, Alpaca 2016 -> now)
INTRA_VAL_START = "2024-01-01"
INTRA_TEST_START = "2025-01-01"


@dataclass
class ModelConfig:
    lookback: int = 256          # trading days of history per stock (~1 year)
    patch: int = 8               # days per temporal token
    d_model: int = 384
    n_heads: int = 8
    temporal_layers: int = 4
    market_layers: int = 3
    cross_layers: int = 4
    ff_mult: int = 4
    dropout: float = 0.15
    stock_emb_dim: int = 64


@dataclass
class TrainConfig:
    dates_per_batch: int = 2
    stocks_per_date: int = 320   # random subset of the universe per date (augmentation + memory)
    lr: float = 3e-4
    weight_decay: float = 0.05
    epochs: int = 30
    warmup_steps: int = 1000
    ic_loss_weight: float = 0.2
    target_clip: float = 8.0
    grad_clip: float = 1.0
    patience: int = 6
    checkpointing: bool = False  # activation checkpointing: saves memory but is ~5x slower on MPS
    amp: bool = True
    seed: int = 0
    # added for the 2016+ "all sources" daily model (older runs load with these defaults)
    extra: bool = False          # append data/daily_extra.npz (src/daily_extra.py) to the daily features
    train_start: str = TRAIN_START
    val_start: str = VAL_START
    test_start: str = TEST_START
    ema: float = 0.0             # running average of weights, validated + saved (0 = off)
    val_stride: int = 2          # validate on every n-th validation day
    model: ModelConfig = field(default_factory=ModelConfig)
