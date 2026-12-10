"""Reproduce latent-only OLS and generate the external report diagnostics."""
from itertools import product

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_representation import FINAL, OUTPUT, summarize_runs
from evaluate import test_observables
from ising.data.dataset import load_dataset
from ising.data.eda import load_train_source
from ising.data.splits import digest
from ising.evaluation.hypothesis import ARCHITECTURES, DIMS, SEEDS
from ising.evaluation.metrics import regression_metrics
from ising.evaluation.probes import ProbeSuite
from ising.physics.observables import DISTANCES
from ising.training.checkpoint import save_atomic
from ising.utils.config import load_config


def load_latent(record, split):
    path = OUTPUT / "latents" / record["run_id"] / f"{split}.npy"
    if digest(path) != record["latent_artifacts"][split]["sha256"]:
        raise ValueError(f"Changed latent input: {path}")
    return np.load(path, allow_pickle=False)


def diagnose_run(record, suite, test):
    train_z = load_latent(record, "train")
    test_z = load_latent(record, "test")
    probe = suite.fit_latent(train_z)
    prediction = probe.predict(test[:, 0], test_z)["latent"]
    y = test[:, 1:]
    scores = regression_metrics(y, prediction)
    np.testing.assert_allclose(scores["r2"], record["scores"]["latent"]["r2"],
                               rtol=1e-8, atol=1e-10)
    errors = np.abs(y - prediction)
    result = {key: record[key] for key in ("architecture", "latent_dim", "seed", "run_id")}
    result.update(r2=scores["r2"], median_absolute_error=np.median(errors, axis=0).tolist())
    if record["architecture"] == "cnn" and record["latent_dim"] == 64:
        z = np.divide(train_z - probe.mean, probe.scale, out=np.zeros_like(train_z, dtype=float),
                      where=probe.scale > 0)
        design = np.column_stack((np.ones(len(z)), z))
        squared = errors ** 2
        result["diagnostic"] = dict(
            condition_number=float(np.linalg.cond(design)),
            rank=probe.diagnostics["latent"]["rank"],
            top10_sse_fraction=(np.sort(squared, axis=0)[-10:].sum(0)
                                / squared.sum(0)).tolist(),
            max_abs_prediction=np.abs(prediction).max(0).tolist(),
        )
    return result


def plot_seed_panel(ax, pairs, dimension, title, *, symmetric_log=False):
    offsets = (-.045, 0, .045) if dimension == 64 else (0, 0, 0)
    for seed, color, marker, offset in zip(
        SEEDS, ("#1565A2", "#AA5220", "#37745E"), ("o", "s", "^"), offsets, strict=True
    ):
        scores = [pairs[model, dimension, seed] for model in ("mlp", "cnn")]
        ax.plot((offset, 1 + offset), scores, color=color, marker=marker, linewidth=1.35,
                markersize=6, label=str(seed))
    ax.axhline(0, color=".55", linewidth=.8)
    ax.set(title=title, xlabel="Autoencoder architecture",
           ylabel="Test R² (mean across distances)", xlim=(-.26, 1.26))
    ax.set_xticks((0, 1), ("MLP", "CNN"))
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    if symmetric_log:
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(-210000, 1.9)
        ax.set_yticks((1, 0, -10, -100, -1000, -10000, -100000),
                      ("1", "0", "−10", "−100", "−1,000", "−10,000", "−100,000"))
        ax.set_ylabel("Mean Test R² (symmetric log)")
    else:
        ax.set_ylim(-.05, 1.05)


def plot_seed_scores(pairs, path, *, probe):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.1), layout="constrained")
    for dimension, ax in zip(DIMS, axes, strict=True):
        plot_seed_panel(ax, pairs, dimension, f"{probe} · latent dimension {dimension}",
                        symmetric_log=probe == "OLS" and dimension == 64)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Training seed", loc="outside upper center",
               ncol=len(SEEDS), frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    records, _ = summarize_runs()
    config = load_config()
    train_dataset = load_dataset("train")
    _, values, _, rows, _ = load_train_source()
    np.testing.assert_array_equal(train_dataset.indices, rows)
    train = values[rows]
    test = test_observables(load_dataset("test", final_evaluation=True),
                            config["physics"]["boundary"])
    suite = ProbeSuite(train[:, 0], train[:, 2:])
    runs = [diagnose_run(record, suite, test) for record in records.values()]
    conditions = []
    for model, dimension in product(ARCHITECTURES, DIMS):
        group = [r for r in runs if (r["architecture"], r["latent_dim"]) == (model, dimension)]
        seed_scores = np.mean([r["r2"] for r in group], axis=1)
        conditions.append(dict(
            architecture=model, latent_dim=dimension,
            mean_r2=float(seed_scores.mean()),
            seed_r2_range=[float(seed_scores.min()), float(seed_scores.max())],
            mean_median_absolute_error=float(np.mean([r["median_absolute_error"] for r in group])),
        ))
    save_atomic(OUTPUT / "metrics/latent_ols_diagnostics.json", dict(
        final_summary_sha256=digest(FINAL / "summary.json"), train_rows=len(train),
        test_rows=len(test), distances=list(DISTANCES), conditions=conditions, runs=runs,
    ))
    pairs = {(r["architecture"], r["latent_dim"], r["seed"]): np.mean(r["r2"]) for r in runs}
    plot_seed_scores(pairs, OUTPUT / "figures/external_latent_ols_seeds.png", probe="OLS")


if __name__ == "__main__":
    main()
