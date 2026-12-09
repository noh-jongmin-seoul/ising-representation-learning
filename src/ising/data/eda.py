"""Descriptive statistics restricted to the original Train source."""
import json
from pathlib import Path

import numpy as np

from ising.data.splits import digest
from ising.utils.config import load_config

ROOT = Path(__file__).resolve().parents[3]
COLUMNS = ("m", "abs_m", "C1", "C2", "C4", "C8")


def load_train_source():
    cfg = load_config()
    manifest = ROOT / cfg["split"]["manifest"]
    meta = json.loads(manifest.read_text())
    if (meta["spec_version"] != cfg["spec_version"] or meta["seed"] != cfg["split"]["seed"]
            or meta["boundary"] != cfg["physics"]["boundary"] or tuple(meta["base_columns"]) != COLUMNS
            or meta["policy_sha256"] != digest(ROOT / cfg["split"]["policy"])):
        raise ValueError("EDA settings differ from split manifest")

    def read(name):
        path = ROOT / "data" / name
        expected = (meta["source_sha256"][path.name] if name.startswith("raw/")
                    else meta["artifacts"][name]["sha256"])
        if digest(path) != expected:
            raise ValueError(f"Unexpected EDA input: {name}")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    t = read("raw/ising-32x32-lbl.npy")[:, 1]
    x = read("processed/base_observables.npy").astype(np.float64)
    spins = read("processed/base_spins.npy")
    train, val = read("splits/train.npy"), read("splits/validation.npy")
    if not np.array_equal(np.sort(np.r_[train, val]), np.arange(len(t))):
        raise ValueError("Rows must form a disjoint partition")
    return t, x, spins, train, val


def describe(x):
    q10, q50, q90 = np.quantile(x, [0.1, 0.5, 0.9], axis=0)
    return dict(n=len(x), mean=x.mean(0).tolist(), sd=x.std(0, ddof=1).tolist(),
                p10=q10.tolist(), median=q50.tolist(), p90=q90.tolist())


def summarize(t, x, train, val):
    rows = []
    centered = np.empty_like(x, dtype=float)
    for z in np.unique(t):
        mask = t == z
        block = x[mask]
        a, b = x[train[mask[train]]], x[val[mask[val]]]
        if (len(a), len(b)) != (700, 300):
            raise ValueError(f"Unexpected split at {z}")
        centered[mask] = block - block.mean(0)
        rows.append(dict(temperature=float(z), source=describe(block),
                         train=describe(a), validation=describe(b)))
    if len(rows) != 51:
        raise ValueError("Expected 51 stored temperatures")
    gaps = np.abs(np.array([r["train"]["mean"] for r in rows]) -
                  np.array([r["validation"]["mean"] for r in rows]))
    return dict(columns=COLUMNS, by_temperature=rows,
                mean_absolute_split_gap=gaps.mean(0).tolist(),
                max_absolute_split_gap=gaps.max(0).tolist(),
                max_gap_temperature=[rows[i]["temperature"] for i in gaps.argmax(0)],
                pearson_abs_m_vs_C=np.corrcoef(x.T)[1, 2:].tolist(),
                within_temperature_centered_pearson=np.corrcoef(centered.T)[1, 2:].tolist())
