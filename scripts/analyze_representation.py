"""Summarize frozen Test metrics and diagnose OLS sensitivity from saved latents."""
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ising.data.dataset import ROOT, load_dataset
from ising.data.eda import load_train_source
from ising.data.splits import digest
from ising.evaluation import ProbeSuite, evaluate
from ising.evaluation.baselines import polynomial
from ising.evaluation.hypothesis import ARCHITECTURES, DIMS, SEEDS
from ising.physics.observables import DISTANCES
from ising.training.checkpoint import save_atomic
from ising.utils.config import load_config

from evaluate import test_observables

OUTPUT = ROOT / "outputs"
FINAL = OUTPUT / "metrics/final"


def summarize_runs():
    summary = json.loads((FINAL / "summary.json").read_text())
    runs = {}
    for item in summary["runs"]:
        record = json.loads((FINAL / f'{item["run_id"]}.json').read_text())
        key = tuple(record[k] for k in ("architecture", "latent_dim", "seed"))
        if key in runs or record["distances"] != list(DISTANCES) or record["test_rows"] != 51000:
            raise ValueError(f"Invalid run: {record['run_id']}")
        runs[key] = record
    if runs.keys() != set(product(ARCHITECTURES, DIMS, SEEDS)):
        raise ValueError("Expected all 18 Test records")
    conditions = []
    for architecture, dimension in product(ARCHITECTURES, DIMS):
        group = [runs[architecture, dimension, s] for s in SEEDS]
        metrics = {}
        for name in group[0]["fits"]:
            metrics[name] = {
                metric: np.mean([r["scores"][name][metric] for r in group], axis=0).tolist()
                for metric in ("r2", "rmse")
            }
        grouped = {}
        for name in ("controlled", "controlled_5"):
            grouped[name] = {}
            for axis in ("temperature", "abs_m_bin"):
                source = [r["grouped"][name][axis] for r in group]
                rows = []
                for items in zip(*source, strict=True):
                    label, n = items[0]["group"], items[0]["n"]
                    if any((item["group"], item["n"]) != (label, n) for item in items):
                        raise ValueError("Test groups differ across seeds")
                    rows.append(dict(group=label, n=n,
                                     mean_rmse=np.mean([i["rmse"] for i in items], axis=0).tolist()))
                grouped[name][axis] = rows
        increments = {}
        for degree, suffix in ((2, ""), (5, "_5")):
            raw = np.array([r["scores"]["incremental_r2"+suffix] for r in group])
            increments[degree] = dict(mean_by_distance=raw.mean(0).tolist(),
                                      Q_by_seed=raw.mean(1).tolist(), mean_Q=float(raw.mean()))
        conditions.append(dict(architecture=architecture, latent_dim=dimension, metrics=metrics,
                               increments=increments, grouped=grouped))
    return runs, conditions


def diagnose_cnn64(runs):
    """Reproduce the same fits and quantify error concentration without removing rows."""
    cfg = load_config()
    _, values, _, rows, _ = load_train_source()
    train = values[rows]
    test = test_observables(load_dataset("test", final_evaluation=True), cfg["physics"]["boundary"])
    suite = ProbeSuite(train[:, 0], train[:, 2:])
    output = []
    for seed in SEEDS:
        run = runs["cnn", 64, seed]
        folder = OUTPUT / "latents" / run["run_id"]
        arrays = {}
        for split, count in (("train", len(train)), ("test", len(test))):
            path = folder / f"{split}.npy"
            if digest(path) != run["latent_artifacts"][split]["sha256"]:
                raise ValueError(f"Changed latent input: {path}")
            arrays[split] = np.load(path, allow_pickle=False)
            if arrays[split].shape != (count, 64):
                raise ValueError(f"Unexpected latent shape: {path}")
        probe = suite.fit_latent(arrays["train"])
        predictions = probe.predict(test[:, 0], arrays["test"])
        scores = evaluate(test[:, 1:], predictions)
        for key in ("incremental_r2", "incremental_r2_5"):
            np.testing.assert_allclose(scores[key], run["scores"][key], rtol=1e-8, atol=1e-10)
        z = (arrays["train"] - probe.mean) / probe.scale
        controls = polynomial(train[:, 0])
        diagnostics = {}
        for name, width in (("controlled", 3), ("controlled_5", 6)):
            design = np.column_stack((controls[:, :width], z))
            singular = np.linalg.svd(design, compute_uv=False)
            err = (predictions[name] - test[:, 1:]) ** 2
            top = np.sort(err, axis=0)[-10:]
            diagnostics[name] = dict(
                condition_number=float(singular[0] / singular[-1]),
                rank=probe.diagnostics[name]["rank"],
                columns=design.shape[1],
                top10_sse_fraction=(top.sum(0) / err.sum(0)).tolist(),
                max_abs_prediction=np.abs(predictions[name]).max(0).tolist(),
            )
        output.append(dict(seed=seed, fits=diagnostics))
    return output


def plot(conditions):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained")
    wide = [value for row in conditions if row["latent_dim"] == 64
            for item in row["increments"].values() for value in item["mean_by_distance"]]
    for i, degree in enumerate((2, 5)):
        for j, dimension in enumerate(DIMS):
            ax = axes[i, j]
            for row in conditions:
                if row["latent_dim"] == dimension:
                    ax.plot(DISTANCES, row["increments"][degree]["mean_by_distance"],
                            "o-", label=row["architecture"].upper())
            ax.axhline(0, color=".55", linewidth=.8)
            ax.set(title=f"Degree {degree} baseline · latent d={dimension}",
                   xlabel="Distance (lattice spacings)", ylabel="Mean incremental R²",
                   xticks=DISTANCES)
            if dimension == 64:
                ax.set_yscale("symlog", linthresh=.001)
                ax.set_ylim(min(-.01, 1.5 * min(wide)), max(.01, 1.5 * max(wide)))
                ax.set_ylabel("Mean incremental R² (symlog)")
            ax.legend()
    out = OUTPUT / "figures/representation_sensitivity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    runs, conditions = summarize_runs()
    diagnosis = diagnose_cnn64(runs)
    path = OUTPUT / "metrics/representation_analysis.json"
    save_atomic(path, dict(
        final_summary_sha256=digest(FINAL / "summary.json"),
        distances=list(DISTANCES), seeds=list(SEEDS),
        conditions=conditions, cnn64_ols_diagnostic=diagnosis,
    ))
    plot(conditions)
    print(path)


if __name__ == "__main__":
    main()
