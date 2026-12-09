"""Distance-wise scores using the evaluation set's own target means."""
import numpy as np

from .probes import matrix


def regression_metrics(y, prediction):
    if not len(y):
        raise ValueError("Empty evaluation set")
    y = matrix(y, len(y), 4)
    prediction = matrix(prediction, len(y), 4)
    with np.errstate(over="raise", invalid="raise"):
        sse = np.sum((y - prediction) ** 2, axis=0)
        sst = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
        sst[np.ptp(y, axis=0) == 0] = 0
        r2 = [float(1 - err / total) if total else None for err, total in zip(sse, sst)]
    return dict(n=len(y), r2=r2, rmse=np.sqrt(sse / len(y)).tolist(),
                reason=["SST=0" if value is None else None for value in r2])


def evaluate(y, predictions):
    """Use the same targets for all five fits. Undefined distances invalidate Q."""
    report = {name: regression_metrics(y, pred) for name, pred in predictions.items()}
    for suffix in ("", "_5"):
        base = report["baseline" + suffix]["r2"]
        controlled = report["controlled" + suffix]["r2"]
        increments = [c - b if b is not None else None for b, c in zip(base, controlled)]
        report["incremental_r2" + suffix] = increments
        report["Q" + suffix] = None if None in increments else float(np.mean(increments))
    return report


def grouped_rmse(y, prediction, groups):
    """Pass stored temperatures or predefined |m| bin IDs, one per row."""
    groups = np.asarray(groups)
    if groups.shape != (len(y),) or not np.isfinite(groups).all():
        raise ValueError("Expected one finite numeric group per row")
    y = matrix(y, len(y), 4)
    prediction = matrix(prediction, len(y), 4)
    results = []
    for group in np.unique(groups):
        mask = groups == group
        scores = regression_metrics(y[mask], prediction[mask])
        results.append(dict(group=group.item(), n=scores["n"], rmse=scores["rmse"]))
    return results
