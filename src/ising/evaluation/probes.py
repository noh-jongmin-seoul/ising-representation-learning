"""Train-only OLS fits for distances (1, 2, 4, 8), in that order."""
from dataclasses import dataclass

import numpy as np

from .baselines import polynomial


def matrix(values, rows, columns):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (rows, columns) or not np.isfinite(values).all():
        raise ValueError(f"Expected a finite ({rows}, {columns}) matrix")
    return values


@dataclass(frozen=True)
class _Fit:
    coefficients: np.ndarray
    rank: int

    @classmethod
    def solve(cls, design, y):
        # Multiple right-hand sides give four independent least-squares fits.
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if not np.isfinite(coefficients).all():
            raise FloatingPointError("Nonfinite probe coefficients")
        return cls(coefficients, int(rank))


class ProbeSuite:
    """Construct once per split. Each latent matrix must follow the same Train row order."""

    def __init__(self, train_m, train_y):
        self.design = polynomial(train_m)
        self.y = matrix(train_y, len(self.design), 4).copy()
        self.baselines = {
            "baseline": _Fit.solve(self.design[:, :3], self.y),
            "baseline_5": _Fit.solve(self.design, self.y),
        }

    def fit_latent(self, train_z):
        return LinearProbe(self, train_z)


class LinearProbe:
    """One encoder's fitted linear readouts, sharing the two magnetization fits."""

    def __init__(self, suite, train_z):
        z = np.asarray(train_z, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] == 0:
            raise ValueError("Expected a nonempty latent matrix")
        z = matrix(z, len(suite.y), z.shape[1])
        self.mean = z.mean(axis=0)
        self.scale = z.std(axis=0)
        # Repeated non-integer constants can have tiny positive numerical SD.
        self.scale[np.ptp(z, axis=0) == 0] = 0
        self.fits = dict(suite.baselines)
        for name, design in self._designs(suite.design, z):
            self.fits[name] = _Fit.solve(design, suite.y)

    def _designs(self, controls, z):
        standardized = np.divide(z - self.mean, self.scale, out=np.zeros_like(z),
                                 where=self.scale > 0)
        for name, width in (("latent", 1), ("controlled", 3), ("controlled_5", 6)):
            yield name, np.column_stack((controls[:, :width], standardized))

    @property
    def diagnostics(self):
        return {name: dict(rank=fit.rank, columns=len(fit.coefficients),
                           finite=bool(np.isfinite(fit.coefficients).all()))
                for name, fit in self.fits.items()}

    def predict(self, m, z):
        controls = polynomial(m)
        z = matrix(z, len(controls), len(self.mean))
        predictions = {
            "baseline": controls[:, :3] @ self.fits["baseline"].coefficients,
            "baseline_5": controls @ self.fits["baseline_5"].coefficients,
        }
        for name, design in self._designs(controls, z):
            predictions[name] = design @ self.fits[name].coefficients
        if not all(np.isfinite(p).all() for p in predictions.values()):
            raise FloatingPointError("Nonfinite probe prediction")
        return predictions
