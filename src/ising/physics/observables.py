"""Per-snapshot observables for raw 32 by 32 Ising arrays."""
import numpy as np

DISTANCES = (1, 2, 4, 8)


def to_spins(raw):
    """Convert (..., 32, 32) binary snapshots without modifying the source."""
    x = np.asarray(raw)
    if x.shape[-2:] != (32, 32) or x.dtype.kind not in "biuf":
        raise ValueError("Expected numeric snapshots ending in (32, 32)")
    if not np.all((x == 0) | (x == 1)):
        raise ValueError("Expected binary 0/1 input")
    return 2 * x.astype(np.float32) - 1


def observables(raw, *, boundary):
    """Return m, |m| and C with distances along the final axis."""
    if boundary not in ("open", "periodic"):
        raise ValueError("Expected open or periodic boundary")
    s = to_spins(raw)
    m = s.mean(axis=(-2, -1))
    correlations = []
    for r in DISTANCES:
        if boundary == "periodic":
            vertical = s * np.roll(s, -r, axis=-2)
            horizontal = s * np.roll(s, -r, axis=-1)
        else:
            vertical = s[..., :-r, :] * s[..., r:, :]
            horizontal = s[..., :, :-r] * s[..., :, r:]
        total = vertical.sum(axis=(-2, -1)) + horizontal.sum(axis=(-2, -1))
        correlations.append(total / (2 * vertical.shape[-2] * vertical.shape[-1]))
    return m, np.abs(m), np.stack(correlations, axis=-1)
