"""Select one learning rate per condition using only Validation reconstruction MSE."""
from itertools import product
import json
import math

import yaml

from ising.data.dataset import ROOT
from ising.data.splits import digest
from ising.utils.config import load_config


def select(cfg, report, split_hash):
    models, search, training = cfg["model"], cfg["lr_search"], cfg["training"]
    conditions = list(product(models["architectures"], models["latent_dims"]))
    rates = search["candidates"]
    expected = {(a, d, lr) for a, d in conditions for lr in rates}
    runs = report["runs"]
    by_key = {(r["architecture"], r["latent_dim"], r["lr"]): r for r in runs}
    if (report["failures"] or report["split_manifest_sha256"] != split_hash
            or len(runs) != len(expected) or by_key.keys() != expected):
        raise ValueError("Expected one successful search run per candidate on the fixed split")
    for run in runs:
        if (run["seed"] != search["seed"] or run["epochs"] != training["epochs"]
                or not 1 <= run["best_epoch"] <= run["epochs"]
                or not math.isfinite(run["best_validation_mse"])):
            raise ValueError(f"Invalid candidate: {run['run_id']}")

    selected = {}
    for architecture, dim in conditions:
        candidates = [by_key[architecture, dim, lr] for lr in rates]
        best = min(candidates, key=lambda r: (r["best_validation_mse"], r["lr"]))
        selected.setdefault(architecture, {})[dim] = {
            key: best[key] for key in ("lr", "best_validation_mse", "best_epoch", "run_id")
        }
    return selected


def main():
    cfg = load_config()
    report_path = ROOT / "outputs/metrics/lr_search/candidates.json"
    split_hash = digest(ROOT / cfg["split"]["manifest"])
    report = json.loads(report_path.read_text())
    selected = select(cfg, report, split_hash)
    output = dict(spec_version=cfg["spec_version"], search_seed=cfg["lr_search"]["seed"],
                  split_manifest_sha256=split_hash, candidates_sha256=digest(report_path),
                  selection_rule="minimum_validation_reconstruction_mse_then_lower_lr",
                  selected=selected)
    path = ROOT / "configs/selected_lr.yaml"
    content = yaml.safe_dump(output, sort_keys=False)
    if path.exists() and path.read_text() != content:
        raise ValueError("Existing selection differs from the verified candidate report")
    path.write_text(content)
    print(content, end="")


if __name__ == "__main__":
    main()
