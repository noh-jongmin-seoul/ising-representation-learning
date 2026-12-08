"""Exact configuration groups and source-local stratification for specification v1.1."""
from collections import Counter
import hashlib

import numpy as np

from ising.utils.reproducibility import split_rng

ALIGNED = (bytes(128), b"\xff" * 128)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def keys(x):
    if x.shape[1:] != (32, 32) or not np.all((x == 0) | (x == 1)):
        raise ValueError("Expected binary 32x32 snapshots")
    return [row.tobytes() for row in np.packbits(x.reshape(len(x), -1), axis=1)]


def overlap(left, right):
    common = left.keys() & right.keys()
    return dict(shared=len(common), non_aligned=len(common.difference(ALIGNED)),
                left_rows=sum(left[k] for k in common), right_rows=sum(right[k] for k in common))


def stratify(patterns, temperatures, seed, *, grouped=True):
    """Return sorted Train/Validation indices. Ungrouped mode is a diagnostic only."""
    rng = split_rng(seed)
    _, strata, sizes = np.unique(temperatures, return_inverse=True, return_counts=True)
    if len(patterns) != len(strata) or len(sizes) != 51 or not np.all(sizes == 1000):
        raise ValueError("Expected 51 stored temperatures with 1000 rows each")
    val = np.zeros(len(patterns), dtype=bool)
    remaining = np.full(len(sizes), 300)
    groups = {}
    for i, key in enumerate(patterns):
        groups.setdefault(key, []).append(i)
    pool = np.ones(len(patterns), dtype=bool)
    if grouped:
        for key in ALIGNED:
            rows = np.asarray(groups.get(key, []), dtype=int)
            for t in np.unique(strata[rows]):
                block = rows[strata[rows] == t]
                quota = (3 * len(block) + 5) // 10
                val[rng.permutation(block)[:quota]] = True
                remaining[t] -= quota
            pool[rows] = False
        repeated = sorted(k for k, g in groups.items() if len(g) > 1 and k not in ALIGNED)
        rng.shuffle(repeated)
        for k in repeated:
            rows = groups[k]
            pool[rows] = False
            needed = np.bincount(strata[rows], minlength=len(sizes))
            if rng.random() < 0.3 and np.all(needed <= remaining):
                val[rows] = True
                remaining -= needed
    for t, quota in enumerate(remaining):
        candidates = np.flatnonzero(pool & (strata == t))
        if not 0 <= quota <= len(candidates):
            raise ValueError("Infeasible validation quota")
        val[rng.permutation(candidates)[:quota]] = True
    if not np.all(np.bincount(strata[val], minlength=51) == 300):
        raise ValueError("Incorrect stratum counts")
    return np.flatnonzero(~val), np.flatnonzero(val)


def counts(patterns, indices):
    return Counter(patterns[i] for i in indices)
