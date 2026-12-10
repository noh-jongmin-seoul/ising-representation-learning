"""Generate the lattice example and Test reconstruction plots for the report."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ising.data.dataset import ROOT
from ising.physics.observables import observables

FIGURES = ROOT / "outputs/figures"


def lattice_example():
    row, col = np.indices((32, 32))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, grid, title in zip(axes, ((row + col) % 2, col >= 16),
                               ("Checkerboard", "Two domains"), strict=True):
        m, _, corr = observables(grid.astype(int), boundary="open")
        im = ax.imshow(2 * grid - 1, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
        ax.set(title=f"{title}\nm = {m:.0f}, C(1) = {corr[0]:.3f}",
               xlabel="Column index j (sites)", ylabel="Row index i (sites)")
    fig.colorbar(im, ax=axes, ticks=[-1, 1], label="Spin s")
    fig.savefig(FIGURES / "report_lattices.png", dpi=150)
    plt.close(fig)


def reconstruction():
    report = json.loads((ROOT / "outputs/metrics/final/summary.json").read_text())
    fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
    for i, (arch, color) in enumerate((("mlp", "#225a8d"), ("cnn", "#ba5027"))):
        means = []
        for j, d in enumerate((4, 16, 64)):
            values = [r["reconstruction_mse"] for r in report["runs"]
                      if (r["architecture"], r["latent_dim"]) == (arch, d)]
            means.append(np.mean(values))
            ax.scatter(j + np.linspace(-.045, .045, len(values)) + (i-.5)*.13, values,
                       color=color, s=14, alpha=.65)
        ax.plot(np.arange(3)+(i-.5)*.13, means, "D-", color=color, label=arch.upper())
    ax.axhline(report["magnetization_reconstruction_mse"], ls="--", color=".35", label="Magnetization baseline")
    ax.set(xticks=[0, 1, 2], xticklabels=["4", "16", "64"], xlabel="Latent dimension d",
           ylabel="Test spin reconstruction MSE")
    ax.legend()
    fig.savefig(FIGURES / "report_reconstruction.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    lattice_example()
    reconstruction()
