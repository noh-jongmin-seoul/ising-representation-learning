"""Apply the fixed hypothesis rule and render final paired comparisons."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ising.data.dataset import ROOT
from ising.data.splits import digest
from ising.evaluation import aggregate_hypothesis
from ising.evaluation.hypothesis import DIMS, SEEDS
from ising.training.checkpoint import save_atomic

from analyze_representation import summarize_runs

OUTPUT = ROOT / "outputs"
COLORS = ("#25578c", "#bc5a23", "#218078")


def plot_paired(report, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), layout="constrained")
    bounds = []
    for scores in report["by_baseline_degree"].values():
        for values in (*scores["Q"].values(), scores["D_by_dimension_seed"]):
            x = np.asarray(values)
            bounds.extend(x.ravel())
            bounds.extend(x.mean(1) + x.std(1, ddof=1))
            bounds.extend(x.mean(1) - x.std(1, ddof=1))
    limits = (1.8 * min(bounds), 1.8 * max(bounds))
    for row, degree in enumerate(("2", "5")):
        scores = report["by_baseline_degree"][degree]
        q_ax, d_ax = axes[row]
        for i, model in enumerate(("mlp", "cnn")):
            q = np.array(scores["Q"][model])
            x = np.arange(len(DIMS)) + (i - .5) * .34
            q_ax.errorbar(x, q.mean(1), yerr=q.std(1, ddof=1), fmt="D", capsize=4,
                          color=COLORS[i], label=model.upper())
            for j, seed in enumerate(SEEDS):
                q_ax.scatter(x + (j - 1) * .055, q[:, j], color=COLORS[i],
                             marker=("o", "s", "^")[j], s=25, zorder=3)
        paired = np.array(scores["D_by_dimension_seed"])
        d_ax.errorbar(range(len(DIMS)), paired.mean(1), yerr=paired.std(1, ddof=1),
                      color="#272727", fmt="D", capsize=4, label="Mean ± sample SD")
        for j, seed in enumerate(SEEDS):
            d_ax.scatter(np.arange(len(DIMS)) + (j - 1) * .1, paired[:, j],
                         color=COLORS[j], marker=("o", "s", "^")[j], label=f"Seed {seed}")
        for ax, title, ylabel in ((q_ax, "Mean across distances", "Incremental R² (Q)"),
                                  (d_ax, "Paired CNN − MLP", "Paired difference (D)")):
            ax.set(xticks=range(len(DIMS)), xticklabels=DIMS, xlabel="Latent dimension",
                   ylabel=f"{ylabel}, symlog", title=f"Degree {degree} · {title}")
            ax.axhline(0, color=".55", linewidth=.8)
            ax.set_yscale("symlog", linthresh=.001)
            ax.set_ylim(*limits)
            ax.legend(fontsize=8, loc="lower left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(runs, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    for i, architecture in enumerate(("mlp", "cnn")):
        for j, dimension in enumerate(DIMS):
            ax = axes[i, j]
            for k, seed in enumerate(SEEDS):
                run = runs[architecture, dimension, seed]
                source = OUTPUT / "logs/main" / run["run_id"] / "history.json"
                history = json.loads(source.read_text())
                epochs = [line["epoch"] for line in history]
                if epochs != list(range(1, 31)):
                    raise ValueError(f"Incomplete main experiment: {run['run_id']}")
                ax.plot(epochs, [line["validation_mse"] for line in history],
                        color=COLORS[k], label=f"Validation {seed}")
                ax.plot(epochs, [line["train_mse"] for line in history],
                        color=COLORS[k], linestyle=":", label=f"Train {seed}")
            ax.set(title=f"{architecture.upper()} · latent dimension {dimension}",
                   xlabel="Epoch", ylabel="Reconstruction MSE")
            ax.legend(fontsize=7, ncols=2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    runs, _ = summarize_runs()
    results = {
        degree: aggregate_hypothesis({key: run["scores"]["incremental_r2"+suffix]
                                      for key, run in runs.items()})
        for degree, suffix in (("2", ""), ("5", "_5"))
    }
    if any(row["decision"] == "not_evaluable" for row in results.values()):
        raise ValueError("A distance score is undefined. Review the analysis before plotting.")
    report = dict(
        input_sha256={run["run_id"]: digest(OUTPUT / "metrics/final" / f'{run["run_id"]}.json')
                      for run in runs.values()},
        by_baseline_degree=results,
        direction_changed=bool(np.sign(results["2"]["D_mean"]) != np.sign(results["5"]["D_mean"])),
    )
    save_atomic(OUTPUT / "metrics/hypothesis.json", report)
    plot_paired(report, OUTPUT / "figures/hypothesis_paired.png")
    plot_learning_curves(runs, OUTPUT / "figures/main_learning_curves.png")


if __name__ == "__main__":
    main()
