"""Summarize the exploratory Test run, preserving every paired seed."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ising.data.dataset import ROOT
from ising.data.splits import digest
from ising.training.checkpoint import save_atomic

OUT = ROOT / "outputs/supplementary_probe"


def main():
    source = OUT / "test_results.json"
    rows = json.loads(source.read_text())["runs"]
    grid = {(r["architecture"], r["latent_dim"], r["seed"]): r for r in rows}
    dimensions, seeds = (4, 16, 64), (42, 123, 2026)
    report = dict(test_results_sha256=digest(source), dimensions=dimensions, seeds=seeds, families={})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.5), layout="constrained")
    for ax, family in zip(axes, ("ridge", "nonlinear"), strict=True):
        scores = {}
        for model, color in (("mlp", "#225a8d"), ("cnn", "#ba5027")):
            values = [[grid[model, d, s]["families"][family]["Q"] for s in seeds]
                      for d in dimensions]
            scores[model] = values
            ax.plot(dimensions, np.mean(values, axis=1), "o-", color=color, label=model.upper())
            for d, q in zip(dimensions, values, strict=True):
                ax.scatter([d]*len(q), q, color=color, alpha=.45, s=20)
        paired = np.asarray(scores["cnn"]) - scores["mlp"]
        report["families"][family] = dict(Q=scores, cnn_minus_mlp=paired.tolist(),
                                           mean_difference=float(paired.mean()))
        ax.axhline(0, color=".6", linewidth=.8)
        ax.set(title=family.capitalize(), xlabel="Latent dimension", ylabel="Test incremental R² (Q)",
               xticks=dimensions)
        ax.legend()
    fig.savefig(OUT / "paired_probe.png", dpi=150)
    plt.close(fig)
    save_atomic(OUT / "summary.json", report)


if __name__ == "__main__":
    main()
