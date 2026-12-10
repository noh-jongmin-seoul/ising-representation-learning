"""Score the same frozen latent-only Ridge predictions globally and within |m|."""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from ising.data.dataset import ROOT, load_dataset
from ising.data.splits import digest
from ising.evaluation.metrics import regression_metrics
from ising.evaluation.supplementary import predict
from ising.training.checkpoint import save_atomic
from ising.utils.config import load_config

from evaluate import test_observables
from evaluate_matched_magnetization import score_grouped
from run_supplementary_probe import CONFIG, fit_manifest, latent, now, read_inputs

OUT = ROOT / "outputs/latent_ridge_comparison"
HEADING = "## 보충실험 · 같은 z 단독 예측값의 두 가지 평가"


def plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    dims = list(summary)
    for ax, metric, title in zip(axes, ("overall", "within"), ("Overall Test R²", "Within exact |m| groups")):
        for arch, color, offset in (("mlp", "#225a8d", -.08), ("cnn", "#ba5027", .08)):
            values = np.array([summary[d][metric][arch] for d in dims])
            x = np.arange(len(dims)) + offset
            ax.scatter(np.repeat(x, values.shape[1]), values.ravel(), color=color, alpha=.42)
            ax.plot(x, values.mean(axis=1), "D-", color=color, label=arch.upper())
        ax.axhline(0, ls="--", color=".45", lw=.8,
                   label="Same-value baseline" if metric == "within" else None)
        ax.set(xticks=range(len(dims)), xticklabels=dims, xlabel="Latent dimension",
               ylabel="Ridge R² (mean across distances)", title=title)
        ax.legend(fontsize=8)
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    cfg = yaml.safe_load(CONFIG.read_text())
    runs = read_inputs(cfg)
    supplementary = ROOT / cfg["output_root"]
    selection = supplementary / "selection.json"
    if fit_manifest(cfg, runs, supplementary) != json.loads(selection.read_text()):
        raise ValueError("Frozen Ridge selection mismatch")
    reference = supplementary / "test_results.json"
    previous = {r["run_id"]: r for r in json.loads(reference.read_text())["runs"]}
    protocol = (ROOT / "docs/experiment_protocol.md").read_text().split(HEADING, 1)[1]
    protocol = protocol.split("\n## ", 1)[0].strip()
    meta = dict(scope="previously_observed_exploratory", probe_input="latent_only",
                selection_sha256=digest(selection), reference_sha256=digest(reference),
                plan_sha256=hashlib.sha256(protocol.encode()).hexdigest())
    OUT.mkdir(parents=True, exist_ok=True)
    access = OUT / "test_access.json"
    if access.exists():
        if any(json.loads(access.read_text()).get(k) != v for k, v in meta.items()):
            raise ValueError("Previously recorded protocol differs")
    else:
        save_atomic(access, dict(timestamp=now(), **meta))

    data = test_observables(load_dataset("test", final_evaluation=True), load_config()["physics"]["boundary"])
    m, y = data[:, 0], data[:, 1:]
    rows, means = [], {}
    for (arch, dim, seed), run in runs.items():
        path = supplementary / "models" / f"ridge_latent_{arch}_d{dim}_s{seed}.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        pred = predict("ridge", state, latent(cfg, run, "test"), cfg["nonlinear"])
        overall = regression_metrics(y, pred)
        np.testing.assert_allclose(overall["r2"], previous[run["run_id"]]["families"]["ridge"]["latent"]["r2"],
                                   atol=1e-12, rtol=1e-10)
        grouped = score_grouped(y, {"ridge": pred}, m)
        within = grouped.pop("scores")["ridge"]
        rows.append(dict(architecture=arch, dimension=dim, seed=seed, overall=overall, within=within))
        means[arch, dim, seed] = dict(overall=float(np.mean(overall["r2"])), within=within["mean_score"])
    seeds = cfg["ae_conditions"]["seeds"]
    summary = {str(d): {key: {arch: [means[arch, d, seed][key] for seed in seeds]
                              for arch in ("mlp", "cnn")} for key in ("overall", "within")}
               for d in cfg["ae_conditions"]["latent_dims"]}
    save_atomic(OUT / "results.json", dict(**meta, groups=grouped, distances=cfg["distances"],
                                           seeds=seeds, runs=rows, summary=summary))
    plot(summary)


if __name__ == "__main__":
    main()
