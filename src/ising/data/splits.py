"""Temperature-stratified row sampling and independent overlap counts."""
from collections import Counter
import hashlib

import numpy as np

from ising.utils.reproducibility import split_rng

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def keys(x):
    if x.shape[1:] != (32, 32) or not np.all((x == 0) | (x == 1)):
        raise ValueError("Expected binary 32x32 snapshots")
    return [row.tobytes() for row in np.packbits(x.reshape(len(x), -1), axis=1)]


def overlap(left, right):
    common = left.keys() & right.keys()
    return dict(shared=len(common),
                left_rows=sum(left[k] for k in common), right_rows=sum(right[k] for k in common))


def stratify(temperatures, seed):
    """Shuffle each stored temperature in ascending order, using a single RNG."""
    t = np.asarray(temperatures)
    if t.shape != (51000,) or not np.isfinite(t).all():
        raise ValueError("Expected 51000 finite temperatures")
    values, sizes = np.unique(t, return_counts=True)
    if len(values) != 51 or not np.all(sizes == 1000):
        raise ValueError("Expected 51 stored temperatures with 1000 rows each")
    rng = split_rng(seed)
    val = np.zeros(len(t), dtype=bool)
    for value in values:
        rows = rng.permutation(np.flatnonzero(t == value))
        val[rows[:300]] = True
    return np.flatnonzero(~val), np.flatnonzero(val)


def counts(patterns, indices):
    return Counter(patterns[i] for i in indices)
