"""Fit and evaluate Ridge readouts of the largest geometric spin cluster."""
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from ising.data.dataset import ROOT, load_dataset
from ising.data.eda import load_train_source
from ising.data.splits import digest
from ising.evaluation.supplementary import features, ridge_candidates, standardize, transform
from ising.training.checkpoint import save_atomic

from evaluate_matched_magnetization import within_group
from run_supplementary_probe import CONFIG, latent, now, read_inputs

OUT = ROOT / "outputs/largest_cluster"
HEADING = "## 후속 평가 · 가장 큰 스핀 덩어리"
SIZE = 32
NEIGHBORS = tuple(
    tuple(nr * SIZE + nc for nr, nc in ((r-1, c), (r+1, c), (r, c-1), (r, c+1))
          if 0 <= nr < SIZE and 0 <= nc < SIZE)
    for r in range(SIZE) for c in range(SIZE)
)


def largest_cluster(grid):
    sites = bytes(np.asarray(grid).reshape(-1) > 0)
    if len(sites) != SIZE**2:
        raise ValueError("Expected a 32×32 spin grid")
    pending = bytearray(b"\x01" * len(sites))
    largest = 0
    for start, direction in enumerate(sites):
        if not pending[start]:
            continue
        pending[start] = 0
        cluster = [start]
        for site in cluster:
            for neighbor in NEIGHBORS[site]:
                if pending[neighbor] and sites[neighbor] == direction:
                    pending[neighbor] = 0
                    cluster.append(neighbor)
        largest = max(largest, len(cluster))
    return largest


def targets(spins, indices):
    return np.fromiter((largest_cluster(spins[i]) for i in indices),
                       dtype=np.int32, count=len(indices))


def provenance(cfg):
    protocol = (ROOT / "docs/experiment_protocol.md").read_text().split(HEADING, 1)[1]
    protocol = protocol.split("\n## ", 1)[0].strip()
    return dict(plan_sha256=hashlib.sha256(protocol.encode()).hexdigest(),
                script_sha256=digest(ROOT / "scripts/evaluate_largest_cluster.py"),
                ridge_config_sha256=digest(CONFIG),
                checkpoint_manifest_sha256=digest(ROOT / cfg["checkpoint_manifest"]))


def fit(cfg, runs):
    _, obs, grids, train, validation = load_train_source()
    train_y = targets(grids, train)
    val_y = targets(grids, validation)
    print(f"Computed cluster targets for Train {len(train_y)} and Validation {len(val_y)}.", flush=True)
    selected = {}
    for run in runs.values():
        x = features(obs[train, 0], latent(cfg, run, "train"), "controlled")
        val_x = features(obs[validation, 0], latent(cfg, run, "validation"), "controlled")
        xs, vs, mean, scale = standardize(x, val_x)
        state, choice, history = ridge_candidates(
            xs, train_y[:, None], vs, val_y[:, None], cfg["ridge"]["alphas"])
        selected[run["run_id"]] = dict(alpha=choice["alpha"], history=history,
                                       mean=mean.tolist(), scale=scale.tolist(),
                                       weight=state["weight"].numpy()[:, 0].tolist(),
                                       bias=float(state["bias"].item()))
    save_atomic(OUT / "selection.json", dict(**provenance(cfg), selected=selected))


def grouped_mae(y, prediction, groups, counts):
    matched = counts[groups] >= 2
    if not matched.any():
        raise ValueError("No exact magnetization groups with at least two rows")
    residual = np.asarray(y, dtype=float) - prediction
    centered = within_group(residual[:, None], groups, counts)[:, 0]
    return float(np.mean(np.abs(centered[matched])))


def plot(summary, baseline):
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    dims = list(summary)
    for arch, color, offset in (("mlp", "#225a8d", -.08), ("cnn", "#ba5027", .08)):
        scores = np.array([summary[d][arch] for d in dims])
        x = np.arange(len(dims)) + offset
        ax.scatter(np.repeat(x, scores.shape[1]), scores.ravel(), color=color, alpha=.45)
        ax.plot(x, scores.mean(axis=1), "D-", color=color, label=arch.upper())
    ax.axhline(baseline, color=".4", ls="--", label="Magnetization only")
    ax.set(xticks=range(len(dims)), xticklabels=dims, xlabel="Latent dimension",
           ylabel="Within-group mean absolute error (spins)")
    ax.legend()
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)


def score(cfg, runs):
    selection = OUT / "selection.json"
    locked = json.loads(selection.read_text())
    if any(locked.get(k) != v for k, v in provenance(cfg).items()):
        raise ValueError("Selection does not match the fixed protocol or inputs")
    if set(locked["selected"]) != {r["run_id"] for r in runs.values()}:
        raise ValueError("Expected one fixed Ridge fit per AE")
    audit = OUT / "test_access.json"
    record = dict(scope="previously_observed_exploratory", selection_sha256=digest(selection))
    if audit.exists():
        saved = json.loads(audit.read_text())
        if any(saved.get(k) != v for k, v in record.items()):
            raise ValueError("Test access already recorded for a different selection")
    else:
        save_atomic(audit, dict(timestamp=now(), **record))
    dataset = load_dataset("test", final_evaluation=True)
    y = targets(dataset.spins, dataset.indices)
    m = (2 * dataset.spins[dataset.indices].sum(axis=(1, 2)) - SIZE**2) / SIZE**2
    _, groups, counts = np.unique(np.abs(m), return_inverse=True, return_counts=True)
    baseline = grouped_mae(y, 0., groups, counts)
    print(f"Computed Test cluster targets for {len(y)} grids in {len(counts)} groups.", flush=True)
    rows = []
    paired = {}
    for (arch, dim, seed), run in runs.items():
        state = locked["selected"][run["run_id"]]
        x = features(m, latent(cfg, run, "test"), "controlled")
        pred = transform(x, np.array(state["mean"]), np.array(state["scale"])) @ state["weight"] + state["bias"]
        mae = grouped_mae(y, pred, groups, counts)
        rows.append(dict(architecture=arch, dimension=dim, seed=seed, alpha=state["alpha"], mae=mae))
        paired[arch, dim, seed] = mae
    seeds = cfg["ae_conditions"]["seeds"]
    summary = {}
    for dim in cfg["ae_conditions"]["latent_dims"]:
        pair = {arch: [paired[arch, dim, seed] for seed in seeds] for arch in ("mlp", "cnn")}
        pair["cnn_minus_mlp"] = [c - m for c, m in zip(pair["cnn"], pair["mlp"], strict=True)]
        summary[str(dim)] = pair
    save_atomic(OUT / "results.json",
                dict(**record, rows=len(y), groups=len(counts),
                     matched_rows=int(counts[counts >= 2].sum()), seeds=seeds,
                     baseline_mae=baseline, runs=rows, summary=summary))
    plot(summary, baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "test"))
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    runs = read_inputs(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        if (OUT / "selection.json").exists():
            raise FileExistsError("Ridge selection is already fixed")
        fit(cfg, runs)
    else:
        score(cfg, runs)


if __name__ == "__main__":
    main()
