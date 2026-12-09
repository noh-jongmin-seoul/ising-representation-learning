"""Compare batch-64 pilot curves and simulate the proposed stopping rule."""
import json
from math import ceil, isfinite

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ising.data.dataset import ROOT
from ising.training.checkpoint import save_atomic


def stopping_epoch(history, *, minimum_epochs=8, patience=5, min_delta=0.0001):
    """Count consecutive epochs without meaningful improvement from epoch one."""
    reference = float("inf")
    stale = 0
    for row in history:
        score = row["validation_mse"]
        if reference - score >= min_delta:
            reference, stale = score, 0
        else:
            stale += 1
        if row["epoch"] >= minimum_epochs and stale >= patience:
            return row["epoch"]
    return None


def load_history(model, batch):
    run_id = f"pilot_{model}_d16_lr0.001_s42" + ("_b64" if batch == 64 else "")
    folder = ROOT / "outputs/logs/pilot" / run_id
    cfg = json.loads((folder / "config.json").read_text())
    history = json.loads((folder / "history.json").read_text())
    if (cfg["batch_sizes"] != [batch, batch] or cfg["samples"] != [35700, 15300]
            or cfg["device"] != "mps" or cfg["lr"] != .001
            or cfg["run_config"]["seed"] != 42
            or cfg["run_config"]["latent_dim"] != 16
            or [r["epoch"] for r in history] != list(range(1, 31))
            or not all(isfinite(r[k]) for r in history
                       for k in ("train_mse", "validation_mse", "seconds"))):
        raise ValueError(f"Pilot configuration or history differs: {run_id}")
    return cfg, history


def main():
    policy = dict(minimum_epochs=8, patience=5, min_delta=.0001)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    outcomes = {}
    for ax, model in zip(axes, ("mlp", "cnn"), strict=True):
        old_cfg, old = load_history(model, 256)
        new_cfg, new = load_history(model, 64)
        if old_cfg["run_config"]["split_manifest_sha256"] != new_cfg["run_config"]["split_manifest_sha256"]:
            raise ValueError("Pilot splits differ")
        stop = stopping_epoch(new, **policy)
        budget = stop or len(new)
        best = min(new, key=lambda row: row["validation_mse"])
        at_stop = min(new[:budget], key=lambda row: row["validation_mse"])
        outcomes[model] = dict(
            old_epoch30_mse=old[-1]["validation_mse"],
            batch64_epoch8_mse=new[7]["validation_mse"],
            batch64_epoch30_mse=new[-1]["validation_mse"],
            batch64_best_epoch=best["epoch"],
            batch64_best_mse=best["validation_mse"],
            simulated_stop_epoch=stop,
            simulated_selected_epoch=at_stop["epoch"],
            simulated_best_mse=at_stop["validation_mse"],
            mse_gap_vs_full_budget=at_stop["validation_mse"]-best["validation_mse"],
            simulated_seconds=sum(r["seconds"] for r in new[:budget]),
            total_seconds=sum(r["seconds"] for r in new),
            train_updates_per_epoch=ceil(35700 / 64),
        )
        for batch, rows in ((256, old), (64, new)):
            ax.plot([r["epoch"] for r in rows], [r["validation_mse"] for r in rows],
                    label=f"Batch {batch}")
        ax.axvline(8, color=".5", linestyle=":", label="Epoch 8")
        if stop is not None:
            ax.axvline(stop, color="#bc5a23", linestyle="--", label="Simulated stop")
        ax.set(xlabel="Epoch", ylabel="Validation reconstruction MSE", title=model.upper())
        ax.legend()

    out = ROOT / "outputs/metrics/pilot/batch64_comparison.json"
    save_atomic(out, dict(early_stopping_simulation=policy, outcomes=outcomes))
    fig.savefig(ROOT / "outputs/figures/batch64_pilot.png", dpi=150)
    plt.close(fig)
    print(json.dumps(outcomes, indent=2))


if __name__ == "__main__":
    main()
