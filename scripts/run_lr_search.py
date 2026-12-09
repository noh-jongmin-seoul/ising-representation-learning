"""Execute the fixed learning-rate grid sequentially on MPS."""
from itertools import product
import json
import math
from pathlib import Path

from ising.data.dataset import ROOT
from ising.data.splits import digest
from ising.training.checkpoint import save_atomic
from ising.training.runner import run_experiment
from ising.utils.config import load_config
from ising.utils.device import resolve_device


def main():
    cfg = load_config()
    training, search, models = cfg["training"], cfg["lr_search"], cfg["model"]
    if not training["budget_confirmed"]:
        raise ValueError("Confirm the common learning budget before LR search")
    resolve_device("mps")
    epochs = training["epochs"]
    output = ROOT / "outputs"
    manifest_hash = digest(ROOT / cfg["split"]["manifest"])
    results = []
    failures = []
    for architecture, dimension, lr in product(
            models["architectures"], models["latent_dims"], search["candidates"]):
        seed = search["seed"]
        run_id = f"lr_search_{architecture}_d{dimension}_lr{lr:g}_s{seed}"
        log = output / "logs/lr_search" / run_id
        last = output / "checkpoints/lr_search" / run_id / "last.pt"
        print(f"Running {run_id}", flush=True)
        try:
            # On rerun the trainer validates compatibility and resumes or verifies a completed run.
            result = run_experiment(
                architecture=architecture, latent_dim=dimension, lr=lr, seed=seed, epochs=epochs,
                run_id=run_id, output_dir=output, stage="lr_search", device="mps",
                resume=last.is_file(), probe=False,
            )
        except FloatingPointError as error:
            failures.append(dict(run_id=run_id, error=str(error)))
            print(f"{run_id} failed: {error}", flush=True)
            continue
        history = result["history"]
        best = min(history, key=lambda row: row["validation_mse"])
        config = json.loads((log / "config.json").read_text())
        if ([row["epoch"] for row in history] != list(range(1, epochs + 1))
                or any(not math.isfinite(row[key]) for row in history
                       for key in ("train_mse", "validation_mse"))
                or result["best_epoch"] != best["epoch"]
                or config["run_config"]["split_manifest_sha256"] != manifest_hash
                or config["samples"] != [35700, 15300]
                or config["batch_sizes"] != [training["batch_size"]] * 2):
            raise RuntimeError(f"Invalid run record: {run_id}")
        results.append(dict(run_id=run_id, architecture=architecture, latent_dim=dimension,
                            lr=lr, seed=seed, epochs=epochs, best_epoch=best["epoch"],
                            best_validation_mse=best["validation_mse"],
                            final_validation_mse=history[-1]["validation_mse"],
                            epoch_seconds=sum(row["seconds"] for row in history)))
        print(f"Completed {len(results)} candidates. Best epoch {best['epoch']}, "
              f"Validation MSE {best['validation_mse']:.8f}", flush=True)
    metrics = output / "metrics/lr_search"
    metrics.mkdir(parents=True, exist_ok=True)
    save_atomic(metrics / "candidates.json",
                dict(split_manifest_sha256=manifest_hash, runs=results, failures=failures))
    if failures:
        raise SystemExit("Some LR candidates had nonfinite losses. See the candidate report.")


if __name__ == "__main__":
    main()
