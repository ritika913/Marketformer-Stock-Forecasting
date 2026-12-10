"""Stage 1: pick the universe and build an aligned daily panel.

Reads the full daily parquet mirror of the HF dataset with DuckDB (low RAM), keeps the
N most liquid US common stocks (+ every stock that has Google Trends data) plus context
ETFs, and writes dense [date, symbol] arrays to data/panel.npz.
"""
import re
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

ETF_PAT = re.compile(
    r"\b(?:ETF|ETN|Fund|Trust|iShares|SPDR|ProShares|Direxion|Vanguard|Leveraged|2X|3X|"
    r"Bull|Bear|Index|Treasury|Bitcoin|Ether|Notes?|Warrants?|Preferred|Units?)\b",
    re.I,
)


def download():
    """Fetch everything we need from the Hub (idempotent)."""
    pq = C.RAW / "us_parquet"
    pq.mkdir(parents=True, exist_ok=True)
    if len(list(pq.glob("*.parquet"))) < 8:
        out = subprocess.run(["hf", "datasets", "parquet", C.HF_US], capture_output=True, text=True).stdout
        for line in out.splitlines()[1:]:
            sub, _, url, _ = line.split("\t")
            if sub in ("1d", "1d_L-Z"):
                dst = pq / f"{sub}_{Path(url).name}"
                if not dst.exists():
                    subprocess.run(["curl", "-sfL", "-o", str(dst), url], check=True)
    subprocess.run(["hf", "download", C.HF_US, "--repo-type", "dataset", "--include", "symbols.csv",
                    "--include", "search_topics.csv", "--include", "trends/*", "--local-dir",
                    str(C.RAW / "us")], check=True, capture_output=True)
    subprocess.run(["hf", "download", C.HF_MACRO, "--repo-type", "dataset", "--include", "prices/1d/*",
                    "--local-dir", str(C.RAW / "macro")], check=True, capture_output=True)


UNIVERSE_FILE = C.DATA / "universe.txt"


def select_universe(con):
    """Most liquid stocks + trended ones. Frozen in data/universe.txt after the first build, because a
    trained model's per-stock embeddings are tied to this exact list (delete the file to re-rank)."""
    trended = sorted(p.stem for p in (C.RAW / "us" / "trends").glob("*.csv"))
    if UNIVERSE_FILE.exists():
        return UNIVERSE_FILE.read_text().split(), trended
    names = pd.read_csv(C.RAW / "us" / "symbols.csv")
    liq = con.execute(f"""
        SELECT symbol, median(Close*Volume) AS mdv, count(*) AS n
        FROM d WHERE datetime >= '{C.LIQUIDITY_FROM}' GROUP BY symbol HAVING n > 150
        ORDER BY mdv DESC""").fetchdf().merge(names, on="symbol", how="left")
    liq = liq[~liq["name"].fillna("").str.contains(ETF_PAT) & ~liq.symbol.isin(C.CONTEXT_ETFS)]
    stocks = list(liq.symbol.head(C.N_STOCKS))
    stocks += [s for s in trended if s not in stocks]
    UNIVERSE_FILE.write_text("\n".join(stocks) + "\n")
    return stocks, trended


def load_prices(con, symbols, dates):
    syms = ",".join(f"'{s}'" for s in symbols)
    df = con.execute(f"""
        SELECT symbol, substr(datetime,1,10) AS date, Open, High, Low, Close, "Adj Close" AS adj,
               Volume, Dividends AS div, "Stock Splits" AS split
        FROM d WHERE symbol IN ({syms}) AND datetime >= '{C.PANEL_START}'""").fetchdf()
    df = df.drop_duplicates(["symbol", "date"], keep="last")
    out = {}
    for col in ["Open", "High", "Low", "Close", "adj", "Volume", "div", "split"]:
        wide = df.pivot(index="date", columns="symbol", values=col).reindex(index=dates, columns=symbols)
        out[col] = wide.to_numpy(np.float32)
    return out


def load_macro(dates):
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    cols, names, kinds = [], [], []
    for sym, (kind, lag) in C.MACRO.items():
        f = C.RAW / "macro" / "prices" / "1d" / f"{sym}.csv"
        if not f.exists():
            print("missing macro", sym)
            continue
        m = pd.read_csv(f, usecols=["datetime", "Close"])
        m["date"] = pd.to_datetime(m.datetime.str[:10])
        s = m.groupby("date").Close.last()
        s = s[s > 0] if kind == "ret" else s
        # Align to US trading days: last value known on/before each US date (lagged if the bar
        # closes after the US close), stale for at most 5 days.
        s.index = s.index + pd.Timedelta(days=lag) if lag else s.index
        s = s.reindex(s.index.union(idx)).ffill(limit=5).reindex(idx)
        cols.append(s.to_numpy(np.float32)); names.append(sym); kinds.append(kind)
    return np.stack(cols, 1), names, kinds


def load_trends(symbols, dates):
    """Weekly Google Trends -> daily, only visible once the week is over (+3 days publishing lag)."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    out = np.full((len(dates), len(symbols)), np.nan, np.float32)
    for j, s in enumerate(symbols):
        f = C.RAW / "us" / "trends" / f"{s}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        avail = pd.to_datetime(t.datetime) + pd.Timedelta(days=10)
        ser = pd.Series(t.value.to_numpy(np.float32), index=avail).groupby(level=0).last()
        out[:, j] = ser.reindex(ser.index.union(idx)).ffill(limit=21).reindex(idx).to_numpy()
    return out


def main():
    download()
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute(f"CREATE VIEW d AS SELECT * FROM read_parquet('{C.RAW / 'us_parquet'}/*.parquet')")

    stocks, trended = select_universe(con)
    symbols = stocks + C.CONTEXT_ETFS
    print(f"universe: {len(stocks)} stocks + {len(C.CONTEXT_ETFS)} ETFs")

    g = pd.read_csv(C.RAW / "macro" / "prices" / "1d" / "^GSPC.csv", usecols=["datetime"])
    dates = sorted(set(g.datetime.str[:10]))
    dates = [d for d in dates if d >= C.PANEL_START]

    px = load_prices(con, symbols, dates)
    macro, macro_names, macro_kinds = load_macro(dates)
    trends = load_trends(symbols, dates)

    names = pd.read_csv(C.RAW / "us" / "symbols.csv").set_index("symbol").name
    C.DATA.mkdir(exist_ok=True)
    np.savez_compressed(
        C.DATA / "panel.npz",
        dates=np.array(dates), symbols=np.array(symbols),
        names=np.array([str(names.get(s, s)) for s in symbols]),
        is_target=np.array([s in stocks for s in symbols]),
        is_trended=np.array([s in trended for s in symbols]),
        open=px["Open"], high=px["High"], low=px["Low"], close=px["Close"], adj=px["adj"],
        volume=px["Volume"], div=px["div"], split=px["split"], trends=trends,
        macro=macro, macro_names=np.array(macro_names), macro_kinds=np.array(macro_kinds),
    )
    cover = np.isfinite(px["Close"]).mean(0)
    print(f"dates {dates[0]}..{dates[-1]} ({len(dates)}), mean coverage {cover.mean():.2f}, "
          f"trend coverage {np.isfinite(trends).any(0).sum()} symbols")


if __name__ == "__main__":
    main()
