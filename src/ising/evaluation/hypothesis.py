"""Paired comparisons for the complete v1.3 experiment grid."""
from itertools import product

import numpy as np

from ising.physics.observables import DISTANCES

ARCHITECTURES = ("mlp", "cnn")
DIMS = (4, 16, 64)
SEEDS = (42, 123, 2026)


def aggregate_hypothesis(scores):
    """Map (architecture, d, seed) to four incremental R² values in distance order.

    Call separately for the degree-2 and degree-5 controls. Never omit failed runs.
    """
    grid = list(product(ARCHITECTURES, DIMS, SEEDS))
    if set(scores) != set(grid):
        raise ValueError("Expected the complete paired grid of 18 runs")
    undefined = []
    for key in grid:
        values = np.asarray(scores[key], dtype=np.float64)
        if values.shape != (len(DISTANCES),):
            raise ValueError(f"Expected four distance scores for {key}")
        for r, value in zip(DISTANCES, values):
            if not np.isfinite(value):
                undefined.append(dict(run=list(key), distance=r))
    if undefined:
        return dict(decision="not_evaluable", undefined=undefined)

    # Axes: architecture, dimension, seed, distance.
    increments = np.array([scores[k] for k in grid], dtype=np.float64).reshape(2, 3, 3, 4)
    q = increments.mean(axis=-1)
    paired = q[1] - q[0]
    per_seed = paired.mean(axis=0)
    mean = float(per_seed.mean())
    cnn_mean = float(q[1].mean())
    decision = "inconclusive"
    if mean > 0 and np.all(per_seed > 0) and cnn_mean > 0:
        decision = "exploratory_support"
    elif mean < 0 and np.all(per_seed < 0):
        decision = "exploratory_against"
    return dict(
        decision=decision, dimensions=list(DIMS), seeds=list(SEEDS), distances=list(DISTANCES),
        mean_increment={a: float(q[i].mean()) for i, a in enumerate(ARCHITECTURES)},
        Q={a: q[i].tolist() for i, a in enumerate(ARCHITECTURES)},
        distance_differences=(increments[1] - increments[0]).tolist(),
        D_by_dimension_seed=paired.tolist(), D_by_seed=per_seed.tolist(),
        D_mean=mean, D_sample_sd=float(per_seed.std(ddof=1)),
        nonpositive_dimensions=[d for d, v in zip(DIMS, paired.mean(axis=1)) if v <= 0],
    )
