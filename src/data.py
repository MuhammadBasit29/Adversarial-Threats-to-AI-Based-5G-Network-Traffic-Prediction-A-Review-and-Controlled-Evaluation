"""Data loading for the Milan traffic experiments.

Reads the FedDA-format milano.h5 (datasets: idx, cell, lng, lat, internet).
Falls back to a synthetic generator with the same shape so the pipeline can be
smoke-tested before the real file arrives.
"""
import os
import numpy as np

try:
    import h5py
except Exception:
    h5py = None


def load_milano(path, traffic_type="net", n_cells=30, test_days=7, seed=1):
    """Return dict with per-cell hourly traffic plus cell coordinates.

    df:     (T, N) float32 raw traffic
    lng,lat:(N,)   coordinates (for the GNN adjacency)
    """
    rng = np.random.RandomState(seed)
    f = h5py.File(path, "r")
    cell = f["cell"][()].ravel()
    lng = f["lng"][()].ravel()
    lat = f["lat"][()].ravel()
    data = f[traffic_type][()]  # (T, n_all_cells) aligned to cell-1
    data = data[:, cell - 1]
    f.close()

    # pick a random subset of cells, as the FedDA code does
    sel = sorted(rng.choice(len(cell), size=min(n_cells, len(cell)), replace=False))
    data = np.nan_to_num(data[:, sel]).astype(np.float32)
    lng = lng[sel].astype(np.float32)
    lat = lat[sel].astype(np.float32)
    return {"traffic": data, "lng": lng, "lat": lat,
            "test_steps": test_days * 24, "source": os.path.basename(path)}


def make_synthetic(n_cells=30, days=40, seed=1):
    """Synthetic cellular traffic: daily + weekly cycles, per-cell scale, noise.

    Shaped exactly like load_milano's output so the rest of the code is identical.
    """
    rng = np.random.RandomState(seed)
    T = days * 24
    t = np.arange(T)
    daily = np.sin(2 * np.pi * (t % 24) / 24 - 1.0)        # peak afternoon
    weekly = 0.3 * np.sin(2 * np.pi * (t % (24 * 7)) / (24 * 7))
    base = 1.0 + 0.5 * daily + weekly
    scale = rng.uniform(0.5, 3.0, size=n_cells)             # cells differ in load
    phase = rng.uniform(-2, 2, size=n_cells)
    traffic = np.zeros((T, n_cells), np.float32)
    for c in range(n_cells):
        sig = 1.0 + 0.5 * np.sin(2 * np.pi * (t % 24) / 24 - 1.0 + phase[c]) + weekly
        sig = np.clip(sig, 0.05, None) * scale[c]
        sig = sig * (1 + 0.08 * rng.randn(T))               # multiplicative noise
        traffic[:, c] = np.clip(sig, 0, None)
    lng = rng.uniform(9.0, 9.3, n_cells).astype(np.float32)  # Milan-ish coords
    lat = rng.uniform(45.4, 45.6, n_cells).astype(np.float32)
    return {"traffic": traffic.astype(np.float32), "lng": lng, "lat": lat,
            "test_steps": 7 * 24, "source": "synthetic"}


def get_dataset(path=None, **kw):
    if path and h5py is not None and os.path.exists(path):
        return load_milano(path, **{k: v for k, v in kw.items()
                                    if k in ("traffic_type", "n_cells", "test_days", "seed")})
    return make_synthetic(**{k: v for k, v in kw.items()
                             if k in ("n_cells", "seed")})


def make_windows(series_2d, win=12, horizon=1):
    """series_2d: (T, N) -> X:(S, win, N), Y:(S, N) one step ahead (horizon-th)."""
    T, N = series_2d.shape
    S = T - win - horizon + 1
    X = np.zeros((S, win, N), np.float32)
    Y = np.zeros((S, N), np.float32)
    for i in range(S):
        X[i] = series_2d[i:i + win]
        Y[i] = series_2d[i + win + horizon - 1]
    return X, Y
