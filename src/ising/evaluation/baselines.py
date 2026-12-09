"""Magnetization controls for the fixed Ising split."""
import numpy as np


def magnetization(m):
    m = np.asarray(m, dtype=np.float64)
    if m.ndim != 1 or not m.size or not np.isfinite(m).all() or (np.abs(m) > 1).any():
        raise ValueError("Expected a nonempty magnetization vector in [-1, 1]")
    return m


def reconstruction_mse(m):
    """Per-snapshot error from filling the lattice with its mean spin."""
    return 1 - magnetization(m) ** 2


def polynomial(m):
    """Nested designs include the intercept and powers 1 through 5."""
    return np.vander(np.abs(magnetization(m)), N=6, increasing=True)
