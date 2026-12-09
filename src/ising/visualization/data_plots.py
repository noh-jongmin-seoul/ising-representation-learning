"""Train-source figures. Individual snapshots are for local notebook display."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

COLORS = ["#143a60", "#c75725", "#008579", "#8049a6"]
LABELS = ["C(1)", "C(2)", "C(4)", "C(8)"]


def snapshots(t, spins, train):
    fig, axes = plt.subplots(1, 5, figsize=(13, 3), layout="constrained")
    for ax, z in zip(axes, (1., 2., 2.25, 2.29, 3.5)):
        row = train[t[train] == z][0]
        ax.imshow(spins[row, 0], cmap=ListedColormap(["#17385a", "#f0be66"]),
                  vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"T = {z:.2f}")
        ax.set(xlabel="Lattice column j", ylabel="Lattice row i",
               xticks=[0, 15, 31], yticks=[0, 15, 31])
    return fig


def overview(report):
    rows = report["by_temperature"]
    t = np.array([r["temperature"] for r in rows])

    def series(key, group="source"):
        return np.array([r[group][key] for r in rows]).T

    mean = series("mean")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle("Ising 32 × 32   ·   Provided Train (n = 51,000)   ·   Highlighted T = 2.25–2.29",
                 fontsize=13, fontweight="bold")
    mag, corr, spread, gap = axes.flat
    for ax, title in zip(axes.flat, ("Magnetization", "Mean spin products · open boundary",
                                     "Sample standard deviation", "Train − Validation mean")):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.axvspan(2.25, 2.29, color="#e8d8b3", alpha=.65, lw=0)
        ax.set_xlim(1, 3.5)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Stored temperature T")
    mag.set_ylabel("Magnetization m and |m|")
    corr.set_ylabel("Mean spin correlation C(r)")
    spread.set_ylabel("Sample SD of |m| and C(r)")
    gap.set_ylabel("Mean difference (Train − Validation)")
    mag.fill_between(t, series("p10")[1], series("p90")[1], color="#a0d5d0",
                     alpha=.6, label="|m| 10–90%")
    mag.plot(t, mean[1], color=COLORS[2], label="Mean |m|")
    mag.plot(t, mean[0], color=COLORS[0], label="Mean m")
    mag.legend(frameon=False, fontsize=8, loc="upper right")
    delta = series("mean", "train") - series("mean", "validation")
    gap.axhline(0, color="#88939b", lw=.8)
    sd = series("sd")
    for ax, values in [(spread, sd), (gap, delta)]:
        ax.plot(t, values[1], color="black", ls="--", label="|m|", lw=1.5)
    for i, (label, color) in enumerate(zip(LABELS, COLORS), 2):
        for ax, values in [(corr, mean), (spread, sd), (gap, delta)]:
            ax.plot(t, values[i], color=color, lw=1.6, label=label)
    for ax in [corr, spread, gap]:
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left" if ax != corr else "upper right")
    return fig


def relationships(x, report):
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True, layout="constrained")
    for i, (ax, label) in enumerate(zip(axes, LABELS), 2):
        mesh = ax.hexbin(x[:, 1], x[:, i], gridsize=48, mincnt=1, bins="log",
                         cmap="viridis", vmin=1, vmax=10000, extent=(0, 1, -.5, 1))
        pooled = report["pearson_abs_m_vs_C"][i - 2]
        centered = report["within_temperature_centered_pearson"][i - 2]
        ax.set_title(f"{label}   ·   r = {pooled:.3f}\nT-centered r = {centered:.3f}", fontsize=10)
        ax.set(xlabel="Absolute magnetization |m|", ylabel=f"Spin correlation {label}",
               xlim=(-.025, 1.025), ylim=(-.5, 1.04))
        ax.tick_params(labelleft=True)
    fig.colorbar(mesh, ax=axes, label="Snapshots per bin")
    fig.suptitle("Absolute magnetization and spatial correlation   ·   Provided Train",
                 fontweight="bold")
    return fig
