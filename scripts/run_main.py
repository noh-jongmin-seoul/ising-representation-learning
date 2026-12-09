"""Train the fixed 18-condition grid and record immutable checkpoint identities."""
from itertools import product
import json
import math
from pathlib import Path

import torch
import yaml

from ising.data.dataset import ROOT
from ising.data.splits import digest
from ising.training.checkpoint import save_atomic
from ising.training.runner import run_experiment
from ising.utils.config import load_config
from ising.utils.device import resolve_device

from select_learning_rates import select


def verify_inputs(cfg, selection, candidates):
    split_path = ROOT / cfg["split"]["manifest"]
    split_hash = digest(split_path)
    split = json.loads(split_path.read_text())
    metadata = ROOT / "data/metadata"
    audit = json.loads((metadata / "dataset_audit.json").read_text())
    audited = {name: record["sha256"] for group in audit["datasets"].values()
               for name, record in group["files"].items()}
    sources = split["source_sha256"]
    if len(sources) != 4 or sources != audited:
        raise ValueError("Split and audit source fingerprints disagree")
    for name, expected in sources.items():
        if digest(ROOT / "data/raw" / name) != expected:
            raise ValueError(f"Source fingerprint changed: {name}")
    for name, record in split["artifacts"].items():
        if digest(ROOT / "data" / name) != record["sha256"]:
            raise ValueError(f"Split or preprocessed artifact changed: {name}")
    report = json.loads(candidates.read_text())
    if (selection["spec_version"] != cfg["spec_version"]
            or selection["search_seed"] != cfg["lr_search"]["seed"]
            or selection["split_manifest_sha256"] != split_hash
            or selection["candidates_sha256"] != digest(candidates)
            or selection["selected"] != select(cfg, report, split_hash)):
        raise ValueError("Selected learning rates disagree with the fixed candidate report")
    return split_hash, sources


def verify_run(output, run_id, history, best_epoch, epochs):
    if ([row["epoch"] for row in history] != list(range(1, epochs + 1))
            or any(not math.isfinite(row[key]) for row in history
                   for key in ("train_mse", "validation_mse", "seconds"))):
        raise ValueError(f"Incomplete or nonfinite run: {run_id}")
    best = min(history, key=lambda row: row["validation_mse"])
    paths = {name: output / "checkpoints/main" / run_id / f"{name}.pt"
             for name in ("best", "last")}
    for name, epoch in (("best", best["epoch"]), ("last", epochs)):
        state = torch.load(paths[name], map_location="cpu", weights_only=True)
        if state["epoch"] != epoch or any(not torch.isfinite(t).all() for t in state["model"].values()):
            raise ValueError(f"Invalid {name} checkpoint: {run_id}")
        if name == "best" and (epoch != best_epoch or state["validation_mse"] != best["validation_mse"]):
            raise ValueError(f"Best checkpoint disagrees with Validation history: {run_id}")
        if name == "last" and state["history"] != history:
            raise ValueError(f"Last checkpoint disagrees with epoch history: {run_id}")
    return dict(best_epoch=best_epoch, best_validation_mse=best["validation_mse"],
                final_validation_mse=history[-1]["validation_mse"],
                epoch_seconds=sum(row["seconds"] for row in history),
                checkpoint=str(paths["best"].relative_to(ROOT)),
                checkpoint_sha256=digest(paths["best"]))


def main():
    cfg = load_config()
    training, model = cfg["training"], cfg["model"]
    epochs = training["epochs"]
    if not training["budget_confirmed"]:
        raise ValueError("Confirm the common training budget first")
    output = ROOT / "outputs"
    candidates = output / "metrics/lr_search/candidates.json"
    selection_path = ROOT / "configs/selected_lr.yaml"
    selection = yaml.safe_load(selection_path.read_text())
    split_hash, sources = verify_inputs(cfg, selection, candidates)
    selection_hash = digest(selection_path)
    target = output / "metrics/main/checkpoint_manifest.json"
    if target.exists():
        frozen = json.loads(target.read_text())
        if (frozen["split_manifest_sha256"] != split_hash
                or frozen["selected_lr_sha256"] != selection_hash
                or len(frozen["runs"]) != 18 or any(
                    digest(ROOT / r["checkpoint"]) != r["checkpoint_sha256"] for r in frozen["runs"])):
            raise ValueError("Frozen checkpoint manifest no longer matches current inputs")
        print("Verified all 18 frozen checkpoints.")
        return
    resolve_device("mps")
    runs = []
    grid = list(product(model["architectures"], model["latent_dims"], training["seeds"]))
    if len(grid) != 18 or len(set(grid)) != 18:
        raise ValueError("Expected 18 distinct conditions")
    for architecture, dimension, seed in grid:
        lr = selection["selected"][architecture][dimension]["lr"]
        run_id = f"main_{architecture}_d{dimension}_lr{lr:g}_s{seed}"
        last = output / "checkpoints/main" / run_id / "last.pt"
        print(f"Running {run_id}", flush=True)
        result = run_experiment(
            architecture=architecture, latent_dim=dimension, lr=lr, seed=seed, epochs=epochs,
            run_id=run_id, output_dir=output, stage="main", device="mps",
            resume=last.is_file(), probe=False,
        )
        record = verify_run(output, run_id, result["history"], result["best_epoch"], epochs)
        runs.append(dict(run_id=run_id, architecture=architecture, latent_dim=dimension,
                         seed=seed, lr=lr, epochs=epochs, **record))
        print(f"Completed {len(runs)}/18. Best epoch {record['best_epoch']}, "
              f"Validation MSE {record['best_validation_mse']:.8f}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(target, dict(spec_version=cfg["spec_version"], device="mps", dtype=cfg["dtype"],
                            batch_size=training["batch_size"], epochs=epochs,
                            source_sha256=sources, split_manifest_sha256=split_hash,
                            selected_lr_sha256=selection_hash, runs=runs))


if __name__ == "__main__":
    main()
