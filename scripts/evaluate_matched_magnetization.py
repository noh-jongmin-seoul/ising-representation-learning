"""Evaluate pairwise spatial correlation contrasts within exact |m| groups."""
import hashlib
import json
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from ising.data.dataset import ROOT, load_dataset
from ising.data.eda import load_train_source
from ising.data.splits import digest
from ising.evaluation import ProbeSuite, evaluate
from ising.evaluation.supplementary import features, predict
from ising.training.checkpoint import save_atomic
from ising.utils.config import load_config

from run_supplementary_probe import CONFIG, fit_manifest, latent, now, read_inputs
from evaluate import test_observables

OUT = ROOT / "outputs/matched_magnetization"
PROTOCOL_HEADING = "## 보충실험 · 동일 절대자화에서의 공간 상관"
FAMILIES = ("ridge", "ols", "nonlinear")


def within_group(values, groups, counts):
    means = [
        np.bincount(groups, weights=column, minlength=len(counts)) / counts
        for column in values.T
    ]
    return values - np.array(means).T[groups]


def score_grouped(y, predictions, m):
    levels, groups, counts = np.unique(np.abs(m), return_inverse=True, return_counts=True)
    matched = counts[groups] >= 2
    y_within = within_group(y, groups, counts)
    baseline_sse = (y_within ** 2).sum(axis=0)
    if not matched.any() or not np.all(baseline_sse > 0):
        raise ValueError("Insufficient within-group target variation")
    result = {}
    for family, values in predictions.items():
        residuals = within_group(y - values, groups, counts)
        sse = (residuals ** 2).sum(axis=0)
        score = 1 - sse / baseline_sse
        result[family] = dict(score=score.tolist(), mean_score=float(score.mean()),
                              rmse=np.sqrt(sse / matched.sum()).tolist())
    return dict(rows=len(y), matched_rows=int(matched.sum()), groups=len(counts),
                groups_with_pairs=int((counts >= 2).sum()),
                group_sizes=np.column_stack((levels, counts)).tolist(),
                baseline_rmse=np.sqrt(baseline_sse / matched.sum()).tolist(),
                scores=result)


def audit_access(selection):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = (ROOT / "docs/experiment_protocol.md").read_text().split(PROTOCOL_HEADING, 1)[1]
    protocol = protocol.split("\n## ", 1)[0].strip()
    access = dict(scope="previously_observed_exploratory",
                  plan_sha256=hashlib.sha256(protocol.encode()).hexdigest(),
                  runner_sha256=digest(ROOT / "scripts/evaluate_matched_magnetization.py"),
                  selection_sha256=digest(selection))
    path = OUT / "test_access.json"
    if path.exists():
        recorded = json.loads(path.read_text())
        if any(recorded[key] != value for key, value in access.items()):
            raise ValueError("Recorded matched evaluation used different inputs or protocol")
    else:
        save_atomic(path, dict(timestamp=now(), **access))
    return access


def plot(summary, dimensions):
    colors = {"mlp": "#225a8d", "cnn": "#ba5027"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, scope, title in zip(axes, ("all", "low"), ("All exact |m| groups", "|m| < 0.25")):
        for arch, offset in (("mlp", -.09), ("cnn", .09)):
            x = np.arange(len(dimensions)) + offset
            values = np.array([summary[scope]["ridge"][str(d)][arch] for d in dimensions])
            ax.scatter(np.repeat(x, values.shape[1]), values.ravel(), color=colors[arch], alpha=.45)
            ax.plot(x, values.mean(axis=1), "D-", color=colors[arch], label=arch.upper())
        ax.axhline(0, color=".45", ls="--", linewidth=.8, label="Magnetization only")
        ax.set(xticks=range(len(dimensions)), xticklabels=dimensions, xlabel="Latent dimension",
               ylabel="Within-group Ridge R² (mean across distances)", title=title)
        ax.legend(fontsize=8)
    fig.savefig(OUT / "ridge.png", dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    cfg = yaml.safe_load(CONFIG.read_text())
    runs = read_inputs(cfg)
    probe_root = ROOT / cfg["output_root"]
    selection = probe_root / "selection.json"
    if fit_manifest(cfg, runs, probe_root) != json.loads(selection.read_text()):
        raise ValueError("Frozen selection mismatch")
    _, observables, _, train, _ = load_train_source()
    training = observables[train]
    suite = ProbeSuite(training[:, 0], training[:, 2:])
    access = audit_access(selection)
    dataset = load_dataset("test", final_evaluation=True)
    data = test_observables(dataset, load_config()["physics"]["boundary"])
    m, y = data[:, 0], data[:, 1:]
    low = np.abs(m) < .25
    scopes = {"all": np.ones(len(y), dtype=bool), "low": low}
    stats = {}
    rows = []
    for (arch, dim, seed), run in runs.items():
        test_z = latent(cfg, run, "test")
        ols = suite.fit_latent(latent(cfg, run, "train")).predict(m, test_z)
        np.testing.assert_allclose(evaluate(y, ols)["incremental_r2"],
                                   run["scores"]["incremental_r2"], rtol=1e-8, atol=1e-10)
        predictions = {"ols": ols["controlled"]}
        for family in ("ridge", "nonlinear"):
            path = probe_root / "models" / f"{family}_controlled_{arch}_d{dim}_s{seed}.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            predictions[family] = predict(family, state, features(m, test_z, "controlled"), cfg["nonlinear"])
        scores = {}
        for name, mask in scopes.items():
            grouped = score_grouped(y[mask], {k: v[mask] for k, v in predictions.items()}, m[mask])
            scores[name] = grouped.pop("scores")
            stats[name] = grouped
        rows.append(dict(architecture=arch, dimension=dim, seed=seed, scores=scores))

    dimensions = cfg["ae_conditions"]["latent_dims"]
    seeds = cfg["ae_conditions"]["seeds"]
    index = {(r["architecture"], r["dimension"], r["seed"]): r["scores"] for r in rows}
    summary = {scope: {family: {} for family in FAMILIES} for scope in scopes}
    for scope, family, dim in product(scopes, FAMILIES, dimensions):
        scores = {arch: [index[arch, dim, seed][scope][family]["mean_score"] for seed in seeds]
                  for arch in ("mlp", "cnn")}
        summary[scope][family][str(dim)] = {
            **scores, "cnn_minus_mlp": [c - m for c, m in zip(scores["cnn"], scores["mlp"], strict=True)]
        }
    save_atomic(OUT / "results.json", dict(**access, distances=cfg["distances"], seeds=seeds,
                                          groups=stats, runs=rows, summary=summary))
    plot(summary, dimensions)


if __name__ == "__main__":
    main()
