"""Reproduce the 64-dimensional latent-only Ridge follow-up for the external report."""
import json

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_external_ols import OUTPUT, load_latent, plot_seed_scores, summarize_runs
from evaluate import test_observables
from ising.data.dataset import load_dataset
from ising.data.splits import digest
from ising.evaluation.hypothesis import ARCHITECTURES, SEEDS
from ising.evaluation.metrics import regression_metrics
from ising.physics.observables import DISTANCES
from ising.training.checkpoint import save_atomic
from ising.utils.config import load_config
from run_supplementary_probe import CONFIG, diagnostic, predict


def plot_follow_up(runs, path):
    fig, (errors, scores) = plt.subplots(1, 2, figsize=(8.5, 4.1), layout="constrained")
    cnn = [r for r in runs if r["architecture"] == "cnn"]
    shares = np.array([[r["ols_top10_sse_percent_c1"], r["ridge_top10_sse_percent_c1"]]
                       for r in cnn])
    means = shares.mean(axis=0)
    errors.bar((0, 1), means, width=.48, color=("#596779", "#1565A2"))
    annotations = (
        f"≥{np.floor(100 * shares[:, 0].min()) / 100:.2f}%",
        f"{shares[:, 1].min():.2f}–{shares[:, 1].max():.2f}%",
    )
    for x, (value, label) in enumerate(zip(means, annotations, strict=True)):
        errors.annotate(label, (x, value), xytext=(0, 5), textcoords="offset points", ha="center")
    errors.set(title="64D CNN · nearest-neighbor correlation", xlabel="Linear probe",
               ylabel="Share of squared error from top 10 (%)", ylim=(0, 111))
    errors.set_xticks((0, 1), ("OLS", "Ridge"))
    errors.set_yticks((0, 25, 50, 75, 100))

    by_seed = {(r["architecture"], r["seed"]): np.mean(r["ridge_r2"]) for r in runs}
    for seed, color, marker, offset in zip(
        SEEDS, ("#1565A2", "#AA5220", "#37745E"), ("o", "s", "^"),
        (-.045, 0, .045), strict=True
    ):
        scores.plot((offset, 1 + offset), [by_seed["mlp", seed], by_seed["cnn", seed]],
                    color=color, marker=marker, label=str(seed), linewidth=1.5)
    scores.set(title="64D Ridge · paired by training seed", xlabel="Autoencoder architecture",
               ylabel="Test R² (mean across distances)", xlim=(-.24, 1.24), ylim=(.5, 1.02))
    scores.set_xticks((0, 1), ("MLP", "CNN"))
    scores.legend(title="Training seed", loc="lower left", frameon=False)
    for ax in (errors, scores):
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_ridge_scores(records, ref_runs, path):
    grouped_run = json.loads((OUTPUT / "latent_ridge_comparison/results.json").read_text())
    overall = {(r["architecture"], r["dimension"], r["seed"]): r["overall"]["r2"]
               for r in grouped_run["runs"]}
    ridge = {}
    for key, record in records.items():
        run_id = record["run_id"]
        ridge_r2 = ref_runs[run_id]["families"]["ridge"]["latent"]["r2"]
        np.testing.assert_allclose(ridge_r2, overall[key], rtol=1e-10, atol=1e-12)
        ridge[key] = np.mean(ridge_r2)
    plot_seed_scores(ridge, path, probe="Ridge")


def main():
    torch.set_num_threads(1)
    cfg = yaml.safe_load(CONFIG.read_text())
    source = OUTPUT / "supplementary_probe"
    selection_path = source / "selection.json"
    selection = json.loads(selection_path.read_text())
    if selection["config_sha256"] != digest(CONFIG):
        raise ValueError("Ridge configuration differs from the frozen selection")
    selected = {r["run_id"]: r for r in selection["entries"]}
    ols_path = OUTPUT / "metrics/latent_ols_diagnostics.json"
    ols = json.loads(ols_path.read_text())
    ols_runs = {r["run_id"]: r for r in ols["runs"]}
    reference_path = source / "test_results.json"
    reference = json.loads(reference_path.read_text())
    ref_runs = {r["run_id"]: r for r in reference["runs"]}
    records, _ = summarize_runs()
    test = load_dataset("test", final_evaluation=True)
    if not (len(test) == ols["test_rows"] == reference["test_rows"] == 51000
            and ols["distances"] == reference["distances"] == list(DISTANCES)):
        raise ValueError("Expected matching Test rows and distances")
    y = test_observables(test, load_config()["physics"]["boundary"])[:, 1:]
    runs = []
    for architecture in ARCHITECTURES:
        for seed in SEEDS:
            record = records[architecture, 64, seed]
            run_id = record["run_id"]
            model_id = f"ridge_latent_{architecture}_d64_s{seed}"
            path = source / "models" / f"{model_id}.pt"
            if digest(path) != selected[model_id]["model_sha256"]:
                raise ValueError(f"Changed Ridge fit: {path}")
            state = torch.load(path, weights_only=True, map_location="cpu")
            pred = predict("ridge", state, load_latent(record, "test"), cfg["nonlinear"])
            ridge_r2 = regression_metrics(y, pred)["r2"]
            np.testing.assert_allclose(
                ridge_r2, ref_runs[run_id]["families"]["ridge"]["latent"]["r2"],
                rtol=1e-10, atol=1e-12,
            )
            ols_run = ols_runs[run_id]
            np.testing.assert_allclose(ols_run["r2"], record["scores"]["latent"]["r2"],
                                       rtol=1e-8, atol=1e-10)
            row = dict(architecture=architecture, seed=seed, ols_r2=ols_run["r2"], ridge_r2=ridge_r2)
            if architecture == "cnn":
                row.update(
                    ols_top10_sse_percent_c1=100 * ols_run["diagnostic"]["top10_sse_fraction"][0],
                    ridge_top10_sse_percent_c1=100 * diagnostic(y, pred)["top10_sse_share"][0],
                )
            runs.append(row)
    save_atomic(OUTPUT / "metrics/latent_ridge_followup.json", dict(
        test_rows=len(test), distances=list(DISTANCES), latent_dim=64,
        selection_sha256=digest(selection_path), reference_sha256=digest(reference_path),
        ols_diagnostics_sha256=digest(ols_path), runs=runs,
    ))
    plot_follow_up(runs, OUTPUT / "figures/external_latent_ridge_followup.png")
    plot_ridge_scores(records, ref_runs, OUTPUT / "figures/external_latent_ridge_seeds.png")


if __name__ == "__main__":
    main()
