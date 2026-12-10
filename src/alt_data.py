"""Download free alternative data for the 527-symbol universe (all resumable).

  python src/alt_data.py shortvol    FINRA Reg SHO daily short-sale volume, 2016+ (CNMS file from 2018-08,
                                     before that the sum of the per-facility files)
  python src/alt_data.py shortint    FINRA consolidated short interest (twice monthly), Dec 2017+
  python src/alt_data.py cboe        CBOE volatility indices: VIX, VIX9D, VIX3M, VIX6M, VVIX, SKEW, VXN
  python src/alt_data.py calendar    macro release dates (CPI, jobs, GDP, PPI, retail sales, PCE) + FOMC days
  python src/alt_data.py wiki        Wikipedia daily page views (ticker -> article via Wikidata), 2015-07+
  python src/alt_data.py insider     SEC Form 4 open-market purchases/sales (quarterly data sets 2012+,
                                     plus EDGAR daily index for the quarters not yet published)
  python src/alt_data.py all
Output: data/raw/alt/*.parquet
"""
import io
import json
import subprocess
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

OUT = C.RAW / "alt"
UA = "mlsp-project personal research"


def http(url, data=None, headers=None, tries=5, timeout=60):
    h = {"User-Agent": UA, **(headers or {})}
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            if e.code == 429:
                time.sleep(30 * (k + 1)); continue
            time.sleep(3 * (k + 1))
        except Exception:
            time.sleep(3 * (k + 1))
    return None


def universe():
    p = np.load(C.DATA / "panel.npz")
    return [str(s) for s in p["symbols"]], p["is_target"]


def trading_days():
    d = pd.DatetimeIndex(pd.to_datetime(np.load(C.DATA / "intra" / "meta.npz")["days"]))
    return d[d >= "2016-01-01"]


# ---------------------------------------------------------------- FINRA short-sale volume
def shortvol():
    syms, _ = universe()
    want = {s.replace("-", "/"): s for s in syms}                       # FINRA writes class shares as BRK/B
    dst = OUT / "finra_shortvol.parquet"
    have = pd.read_parquet(dst) if dst.exists() else pd.DataFrame()
    done = set(have.date.unique()) if len(have) else set()
    days = [d for d in trading_days() if d not in done]
    print(f"short volume: {len(days)} day(s) to fetch", flush=True)

    def one(day):
        ds = day.strftime("%Y%m%d")
        files = ["CNMS"] if day >= pd.Timestamp("2018-08-01") else ["FNSQ", "FNYX", "FORF", "FNQC", "FNRA"]
        parts = []
        for f in files:
            raw = http(f"https://cdn.finra.org/equity/regsho/daily/{f}shvol{ds}.txt")
            if raw:
                t = pd.read_csv(io.BytesIO(raw), sep="|", dtype={"Symbol": str})
                t = t[t.Symbol.isin(want)]
                parts.append(t[["Symbol", "ShortVolume", "TotalVolume"]])
        if not parts:
            return None
        t = pd.concat(parts).groupby("Symbol", as_index=False).sum()
        t["symbol"] = t.Symbol.map(want)
        t["date"] = day
        return t[["date", "symbol", "ShortVolume", "TotalVolume"]].rename(
            columns={"ShortVolume": "short_vol", "TotalVolume": "total_vol"})

    out, t0 = [], time.time()
    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(one, days), 1):
            if r is not None:
                out.append(r)
            if i % 250 == 0:
                print(f"  {i}/{len(days)} days ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if out:
        have = pd.concat([have] + out, ignore_index=True) if len(have) else pd.concat(out, ignore_index=True)
        have.to_parquet(dst, index=False)
    print(f"short volume: {len(have):,} rows, {have.date.nunique() if len(have) else 0} days -> {dst}", flush=True)


# ---------------------------------------------------------------- FINRA short interest
def shortint():
    syms, tgt = universe()
    url = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"

    def one(s):
        body = json.dumps({"limit": 5000, "compareFilters": [
            {"compareType": "equal", "fieldName": "symbolCode", "fieldValue": s.replace("-", ".")}]}).encode()
        raw = http(url, data=body, headers={"Content-Type": "application/json", "Accept": "application/json"})
        if not raw:
            return None
        t = pd.DataFrame(json.loads(raw))
        if t.empty:
            return None
        t["symbol"] = s
        return t[["symbol", "settlementDate", "currentShortPositionQuantity", "previousShortPositionQuantity",
                  "averageDailyVolumeQuantity", "daysToCoverQuantity"]]

    with ThreadPoolExecutor(4) as ex:
        rows = [r for r in ex.map(one, [s for s, t in zip(syms, tgt) if t]) if r is not None]
    df = pd.concat(rows, ignore_index=True)
    df["settlementDate"] = pd.to_datetime(df.settlementDate)
    df.to_parquet(OUT / "finra_shortint.parquet", index=False)
    print(f"short interest: {len(df):,} rows for {df.symbol.nunique()} symbols, "
          f"{df.settlementDate.min().date()} .. {df.settlementDate.max().date()}", flush=True)


# ---------------------------------------------------------------- CBOE volatility indices
def cboe():
    frames = []
    for s in ["VIX", "VIX9D", "VIX3M", "VIX6M", "VVIX", "SKEW", "VXN"]:
        raw = http(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{s}_History.csv")
        if not raw:
            print("  missing", s); continue
        t = pd.read_csv(io.BytesIO(raw))
        t.columns = [c.upper() for c in t.columns]
        val = "CLOSE" if "CLOSE" in t else t.columns[-1]
        frames.append(pd.DataFrame({"date": pd.to_datetime(t.DATE), "series": s, "close": t[val].astype(float)}))
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(OUT / "cboe.parquet", index=False)
    print(f"cboe: {df.series.nunique()} series, {len(df):,} rows", flush=True)


# ---------------------------------------------------------------- macro calendar
ALFRED = {"cpi": 10, "jobs": 50, "gdp": 53, "ppi": 46, "retail": 9, "pce": 54}


def calendar():
    rows = []
    for name, rid in ALFRED.items():
        # ALFRED's bot filter only lets curl through, so fetch this one with the real curl
        raw = subprocess.run(["curl", "-s", "--max-time", "60",
                              f"https://alfred.stlouisfed.org/release/downloaddates?rid={rid}&ff=txt"],
                             capture_output=True).stdout or None
        if not raw:
            print("  missing", name); continue
        for d in re.findall(r"(\d{4}-\d{2}-\d{2})", raw.decode("utf-8", "ignore")):
            if d >= "2015-01-01":
                rows.append((pd.Timestamp(d), name))
    # FOMC statement days (2:00 pm ET unless noted)
    for y in range(2016, 2028):
        page = (f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm" if y <= 2020
                else "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
        raw = http(page)
        if not raw:
            continue
        txt = raw.decode("utf-8", "ignore")
        for m in re.finditer(r"monetary(\d{8})a\.htm", txt):
            d = pd.Timestamp(m.group(1))
            if d.year == y:
                rows.append((d, "fomc"))
    df = pd.DataFrame(rows, columns=["date", "event"]).drop_duplicates()
    df.to_parquet(OUT / "calendar.parquet", index=False)
    print("calendar:", df.event.value_counts().to_dict(), flush=True)


# ---------------------------------------------------------------- Wikipedia page views
def wiki_titles(syms):
    """Ticker -> English Wikipedia article, from Wikidata (ticker qualifier on NYSE/Nasdaq listings)."""
    q = """SELECT ?ticker ?article WHERE {
      VALUES ?exch { wd:Q13677 wd:Q82059 }
      ?item p:P414 ?st . ?st ps:P414 ?exch ; pq:P249 ?ticker .
      ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . }"""
    raw = http("https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(q),
               headers={"Accept": "application/sparql-results+json"}, timeout=120)
    res = json.loads(raw)["results"]["bindings"]
    m = {}
    for r in res:
        t = r["ticker"]["value"].upper().replace(".", "-")
        m.setdefault(t, urllib.parse.unquote(r["article"]["value"].rsplit("/", 1)[-1]))
    return {s: m[s] for s in syms if s in m}


def wiki():
    syms, tgt = universe()
    titles = wiki_titles([s for s, t in zip(syms, tgt) if t])
    print(f"wikipedia: {len(titles)} of {int(tgt.sum())} stocks mapped to an article", flush=True)
    pd.Series(titles).rename("article").to_csv(OUT / "wiki_titles.csv")
    end = pd.Timestamp.now().strftime("%Y%m%d")

    def one(item):
        s, title = item
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
               f"{urllib.parse.quote(title.replace(' ', '_'), safe='')}/daily/20150701/{end}")
        raw = http(url)
        time.sleep(6.5)                        # ~10 req/min without a contact address in the User-Agent
        if not raw:
            return None
        t = pd.DataFrame(json.loads(raw).get("items", []))
        if t.empty:
            return None
        return pd.DataFrame({"symbol": s, "date": pd.to_datetime(t.timestamp.str[:8]), "views": t.views})

    rows = [r for r in map(one, titles.items()) if r is not None]
    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(OUT / "wiki_views.parquet", index=False)
    print(f"wikipedia: {len(df):,} daily rows for {df.symbol.nunique()} stocks", flush=True)


# ---------------------------------------------------------------- SEC insider trades (Form 4)
def sec_ua():
    """SEC requires a contact in the User-Agent; read from ~/.config/mlsp/contact.env (never stored in the repo)."""
    import os
    ua = os.environ.get("SEC_USER_AGENT")
    f = Path.home() / ".config" / "mlsp" / "contact.env"
    if not ua and f.exists():
        env = dict(l.strip().split("=", 1) for l in f.read_text().splitlines() if "=" in l)
        ua = env.get("SEC_USER_AGENT")
    if not ua:
        sys.exit("set SEC_USER_AGENT (\"name email\") or create ~/.config/mlsp/contact.env")
    return {"User-Agent": ua}


class Throttle:
    def __init__(self, per_s):
        self.gap, self.t = 1.0 / per_s, 0.0

    def wait(self):
        dt = self.t + self.gap - time.time()
        if dt > 0:
            time.sleep(dt)
        self.t = time.time()


def sec_get(url, hdr, th):
    for k in range(5):
        th.wait()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(5 * (k + 1))
        except Exception:
            time.sleep(5 * (k + 1))
    return None


def insider():
    import zipfile
    hdr, th = sec_ua(), Throttle(8)                      # SEC fair-access limit: 10 requests/s
    syms, tgt = universe()
    want = {s.replace("-", "."): s for s, t in zip(syms, tgt) if t}
    want.update({s: s for s, t in zip(syms, tgt) if t})
    cache = OUT / "insider"
    cache.mkdir(exist_ok=True)
    rows, last_q = [], None
    for y in range(2012, pd.Timestamp.now().year + 1):
        for q in range(1, 5):
            name = f"{y}q{q}_form345.zip"
            f = cache / name
            if not f.exists():
                raw = None
                for folder in ("structureddata", "datastandardsinnovation"):
                    raw = sec_get(f"https://www.sec.gov/files/{folder}/data/insider-transactions-data-sets/{name}", hdr, th)
                    if raw and raw[:2] == b"PK":
                        break
                    raw = None
                if raw is None:
                    continue
                f.write_bytes(raw)
            last_q = (y, q)
            z = zipfile.ZipFile(f)
            def rd(n, cols):   # older data sets lack some columns (e.g. AFF10B5ONE before 2023)
                t = pd.read_csv(z.open(n), sep="\t", usecols=lambda c: c in cols, dtype=str, on_bad_lines="skip")
                for c in cols:
                    if c not in t:
                        t[c] = None
                return t
            sub = rd("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERTRADINGSYMBOL", "AFF10B5ONE"])
            own = rd("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"])
            tr = rd("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
            sub = sub[sub.DOCUMENT_TYPE.isin(["4", "4/A"])]
            sub["symbol"] = sub.ISSUERTRADINGSYMBOL.fillna("").str.upper().str.strip().map(want)
            sub = sub.dropna(subset=["symbol"])
            tr = tr[tr.TRANS_CODE.isin(["P", "S"])]
            own = own.drop_duplicates("ACCESSION_NUMBER")
            m = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
            rows.append(m)
            print(f"  {y}q{q}: {len(m):,} open-market trades in the universe", flush=True)
    df = pd.concat(rows, ignore_index=True)
    df = clean_insider(df)
    recent = insider_recent(df, hdr, th, want, last_q)
    if len(recent):
        df = pd.concat([df, recent], ignore_index=True)
    df = df.drop_duplicates(["accession", "owner", "trans_date", "code", "shares"])
    df.to_parquet(OUT / "insider_trades.parquet", index=False)
    print(f"insider: {len(df):,} trades ({(df.code == 'P').sum():,} purchases), "
          f"{df.filing_date.min().date()} .. {df.filing_date.max().date()}", flush=True)


def clean_insider(m):
    title = (m.RPTOWNER_TITLE.fillna("") + " " + m.RPTOWNER_RELATIONSHIP.fillna("")).str.upper()
    out = pd.DataFrame({
        "accession": m.ACCESSION_NUMBER, "symbol": m.symbol,
        "filing_date": pd.to_datetime(m.FILING_DATE, format="mixed", errors="coerce"),
        "trans_date": pd.to_datetime(m.TRANS_DATE, format="mixed", errors="coerce"),
        "code": m.TRANS_CODE, "shares": pd.to_numeric(m.TRANS_SHARES, errors="coerce"),
        "price": pd.to_numeric(m.TRANS_PRICEPERSHARE, errors="coerce"),
        "owner": m.RPTOWNERCIK.fillna(""), "plan_10b5_1": m.AFF10B5ONE.fillna("0").isin(["1", "true", "True"]),
        "ceo_cfo": title.str.contains(r"\bCEO\b|CHIEF EXECUTIVE|\bCFO\b|CHIEF FINANCIAL|PRESIDENT", regex=True),
        "director": title.str.contains("DIRECTOR"),
    })
    out["value"] = out.shares * out.price
    return out.dropna(subset=["filing_date"])


def insider_recent(hist, hdr, th, want, last_q):
    """Form 4s filed after the last published quarterly data set, parsed from EDGAR (daily index + XML)."""
    import xml.etree.ElementTree as ET
    start = (pd.Timestamp(year=last_q[0], month=3 * last_q[1], day=1) + pd.offsets.MonthBegin(1)) if last_q else None
    if start is None or start > pd.Timestamp.now():
        return pd.DataFrame()
    tick = json.loads(sec_get("https://www.sec.gov/files/company_tickers.json", hdr, th))
    cik2sym = {}
    for v in tick.values():
        t = v["ticker"].upper()
        if t in want:
            cik2sym[str(v["cik_str"])] = want[t]
    filings = []
    for day in pd.bdate_range(start, pd.Timestamp.now()):
        qtr = (day.month - 1) // 3 + 1
        raw = sec_get(f"https://www.sec.gov/Archives/edgar/daily-index/{day.year}/QTR{qtr}/master.{day:%Y%m%d}.idx", hdr, th)
        if not raw:
            continue
        for line in raw.decode("latin-1").splitlines():
            p = line.split("|")
            if len(p) == 5 and p[2] in ("4", "4/A") and p[0] in cik2sym:
                filings.append((p[0], p[3], p[4]))
    print(f"  recent Form 4s for the universe since {start.date()}: {len(filings):,}", flush=True)
    out = []
    for cik, fdate, path in filings:
        acc = path.rsplit("/", 1)[-1].replace(".txt", "")
        idx = sec_get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/index.json", hdr, th)
        if not idx:
            continue
        xmls = [i["name"] for i in json.loads(idx)["directory"]["item"] if i["name"].endswith(".xml")]
        if not xmls:
            continue
        doc = sec_get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{xmls[0]}", hdr, th)
        try:
            r = ET.fromstring(doc)
        except Exception:
            continue
        g = lambda e, path: (e.findtext(path) or "").strip()  # noqa: E731
        rel = r.find("reportingOwner/reportingOwnerRelationship")
        title = (g(rel, "officerTitle") if rel is not None else "") + (" DIRECTOR" if rel is not None and g(rel, "isDirector") in ("1", "true") else "")
        plan = g(r, "aff10b5One") in ("1", "true")
        for t in r.findall("nonDerivativeTable/nonDerivativeTransaction"):
            code = g(t, "transactionCoding/transactionCode")
            if code not in ("P", "S"):
                continue
            out.append(dict(ACCESSION_NUMBER=acc, symbol=cik2sym[cik], FILING_DATE=fdate,
                            TRANS_DATE=g(t, "transactionDate/value"), TRANS_CODE=code,
                            TRANS_SHARES=g(t, "transactionAmounts/transactionShares/value"),
                            TRANS_PRICEPERSHARE=g(t, "transactionAmounts/transactionPricePerShare/value"),
                            RPTOWNERCIK=g(r, "reportingOwner/reportingOwnerId/rptOwnerCik"),
                            RPTOWNER_RELATIONSHIP=title, RPTOWNER_TITLE=title, AFF10B5ONE="1" if plan else "0"))
    return clean_insider(pd.DataFrame(out)) if out else pd.DataFrame()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = {"shortvol": shortvol, "shortint": shortint, "cboe": cboe, "calendar": calendar, "wiki": wiki,
            "insider": insider}
    for name, fn in jobs.items():
        if cmd in (name, "all"):
            try:
                fn()
            except Exception as e:
                print(f"{name} FAILED: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
