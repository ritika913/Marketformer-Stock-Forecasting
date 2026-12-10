"""Stage 3: historical-analog retrieval ("has this pattern happened before, and what came next?").

For every (day t, stock i) we take the shape of the last 64 days of volatility-scaled returns,
anchored so that today = 0, and search a database of every stock's past paths (since 1990) for
its K nearest neighbours. Only paths whose *outcome* was already known at t are eligible
(neighbour date + 20 trading days <= t), so this is leak-free. The neighbours' subsequent
returns are summarised into features the network sees alongside everything else.

The search walks forward in time over a faiss IVF index, adding paths to it as their outcomes
become known. CPU only, ~100 MB of RAM. Progress is checkpointed, so an interrupted run resumes.

Outputs: data/analogs.npz        A [T, N, 11] float16
         data/analog_stats.npz   frozen PCA + normalisation (reused by live prediction)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

WIN, DIM, K, DB_STRIDE = 64, 24, 64, 5
NLIST, NPROBE, BLOCK = 1024, 32, 5
RAW_OUT = C.DATA / "analogs_partial.npy"
PROGRESS = C.DATA / "analogs_progress.txt"
STATS_FILE = C.DATA / "analog_stats.npz"
NAMES = [f"an_mean_h{h}" for h in C.HORIZONS] + [f"an_std_h{h}" for h in C.HORIZONS] + \
        [f"an_pos_h{h}" for h in C.HORIZONS] + ["an_logdist", "an_same_stock"]


def paths(r1s, t_idx, n_idx):
    """Cumulative vol-scaled return path over the last WIN days, ending at 0."""
    off = np.arange(-WIN + 1, 1)
    seg = np.nan_to_num(r1s[t_idx[:, None] + off[None, :], n_idx[:, None]])
    cum = np.cumsum(np.clip(seg, -6, 6), 1)
    return (cum - cum[:, -1:]).astype(np.float32)


def summarise(dist, ids, qn, db_y, db_n):
    """Similarity-weighted stats of the neighbours' forward returns -> [Q, 11]."""
    ok = ids >= 0
    d = np.where(ok, np.maximum(dist, 0), np.inf)
    tau = np.maximum(np.median(np.where(ok, d, np.nan), 1, keepdims=True), 1e-3)
    w = np.exp(-(d - d.min(1, keepdims=True)) / tau) * ok
    w /= w.sum(1, keepdims=True) + 1e-12
    ny = db_y[np.maximum(ids, 0)]                                    # [Q, K, H]
    mean = (w[..., None] * ny).sum(1)
    std = np.sqrt((w[..., None] * (ny - mean[:, None]) ** 2).sum(1))
    pos = (w[..., None] * (ny > 0)).sum(1) - 0.5
    logd = np.log(np.nanmean(np.where(ok, d, np.nan), 1, keepdims=True) + 1e-3)
    same = ((db_n[np.maximum(ids, 0)] == qn[:, None]) & ok).mean(1, keepdims=True)
    return np.concatenate([mean, std, pos, logd, same], 1)


def eligible_mask(r1s, token):
    hist = np.cumsum(np.isfinite(r1s), 0)
    el = token & (hist >= WIN)
    el[:WIN] = False
    return el


class AnalogDB:
    """Database of historical paths + their outcomes, from the stored features.npz."""

    def __init__(self):
        import faiss  # lazy: faiss and torch ship clashing OpenMP runtimes, keep faiss out of torch processes
        f = np.load(C.DATA / "features.npz")
        self.r1s, self.token = f["r1s"], f["token"]
        fwd, vol = f["fwd"], f["vol"]
        self.dates = f["dates"].astype("datetime64[D]")
        self.T, self.N = self.token.shape
        H = np.array(C.HORIZONS)
        self.eligible = eligible_mask(self.r1s, self.token)
        y = np.clip(fwd / (vol[..., None] * np.sqrt(H)), -C.TrainConfig.target_clip, C.TrainConfig.target_clip)
        db_mask = self.eligible & np.isfinite(y).all(-1)
        db_mask[np.arange(self.T) % DB_STRIDE != 0] = False
        self.db_t, self.db_n = np.nonzero(db_mask)                   # sorted by t
        db_paths = paths(self.r1s, self.db_t, self.db_n)
        self.db_y = y[self.db_t, self.db_n].astype(np.float32)
        # PCA + IVF coarse quantiser, fit on train-period paths only
        self.va = int(np.searchsorted(self.dates, np.datetime64(C.VAL_START)))
        tr = np.nonzero(self.db_t < self.va)[0]
        sample = db_paths[np.random.default_rng(0).choice(tr, min(200_000, len(tr)), replace=False)]
        self.mu = sample.mean(0)
        _, _, vt = np.linalg.svd(sample - self.mu, full_matrices=False)
        self.P = np.ascontiguousarray(vt[:DIM].T.astype(np.float32))
        self.keys = np.ascontiguousarray((db_paths - self.mu) @ self.P)
        self.index = faiss.IndexIVFFlat(faiss.IndexFlatL2(DIM), DIM, NLIST)
        self.index.train(np.ascontiguousarray((sample - self.mu) @ self.P))
        self.index.nprobe = NPROBE
        self.added = 0
        self.start = int(np.searchsorted(self.dates, np.datetime64(C.TRAIN_START))) - 300

    def add_until(self, t):
        """Add every path whose outcome is known by row t."""
        cut = int(np.searchsorted(self.db_t, t - max(C.HORIZONS), side="right"))
        if cut > self.added:
            self.index.add(self.keys[self.added:cut]); self.added = cut

    def query(self, path_rows, qn):
        q = np.ascontiguousarray((path_rows - self.mu) @ self.P)
        dist, ids = self.index.search(q, K)
        return summarise(dist, ids, qn, self.db_y, self.db_n)

    def walk(self, A, t_from, t_to, log=True):
        """Walk-forward search for rows [t_from, t_to), writing raw summaries into A."""
        t0 = time.time()
        for tb in range(t_from, t_to, BLOCK):
            ts = np.arange(tb, min(tb + BLOCK, t_to))
            self.add_until(ts[0])
            qi, qn = np.nonzero(self.eligible[ts])
            if len(qi) and self.added >= K * 4:
                qt = ts[qi]
                A[qt, qn] = self.query(paths(self.r1s, qt, qn), qn).astype(A.dtype)
            if log and ((tb - t_from) % 250 < BLOCK or tb + BLOCK >= t_to):
                yield ts[-1]
                print(f"  {self.dates[tb]}  index {self.added:,}  {(time.time() - t0) / 60:.1f} min", flush=True)

    def train_stats(self, A):
        trm = self.eligible.copy(); trm[self.va:] = False; trm[:self.start] = False
        Af = A[trm].astype(np.float32)
        return Af.mean(0), Af.std(0) + 1e-6

    def save_stats(self, mu_a, sd_a):
        np.savez(STATS_FILE, mu=self.mu, P=self.P, mu_a=mu_a, sd_a=sd_a)


def standardize(raw, mu_a, sd_a):
    return np.clip((raw - mu_a) / sd_a, -6, 6)


def main():
    db = AnalogDB()
    print(f"analog DB: {len(db.db_t):,} paths", flush=True)
    start = db.start
    if RAW_OUT.exists() and PROGRESS.exists():
        A = np.load(RAW_OUT, mmap_mode="r+")
        start = int(PROGRESS.read_text()) + 1
        db.add_until(start)
        print(f"resuming at {db.dates[start]}", flush=True)
    else:
        A = np.lib.format.open_memmap(RAW_OUT, "w+", np.float16, (db.T, db.N, 11))
        A[:] = 0
    t0 = time.time()
    for last in db.walk(A, start, db.T):
        A.flush(); PROGRESS.write_text(str(last))

    A = np.asarray(A, dtype=np.float32)
    mu_a, sd_a = db.train_stats(A)
    db.save_stats(mu_a, sd_a)
    A = standardize(A, mu_a, sd_a)
    A[~db.eligible] = 0
    np.savez(C.DATA / "analogs.npz", A=A.astype(np.float16), names=np.array(NAMES))
    RAW_OUT.unlink(); PROGRESS.unlink()
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def stats_only():
    """Recreate analog_stats.npz for an existing analogs.npz (walks the train period only)."""
    db = AnalogDB()
    A = np.zeros((db.T, db.N, 11), np.float16)
    for _ in db.walk(A, db.start, db.va):
        pass
    db.save_stats(*db.train_stats(A))
    print("wrote", STATS_FILE)


if __name__ == "__main__":
    stats_only() if "--stats-only" in sys.argv else main()
