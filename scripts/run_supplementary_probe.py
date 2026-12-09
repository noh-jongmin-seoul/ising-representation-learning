"""Fit on Train and select on Validation, then separately score frozen Test fits."""
import argparse
from datetime import datetime
from itertools import product
import json
from zoneinfo import ZoneInfo

import numpy as np
import torch
import yaml

from ising.data.dataset import ROOT, load_dataset
from ising.data.eda import load_train_source
from ising.data.splits import digest
from ising.evaluation.metrics import regression_metrics
from ising.evaluation.supplementary import (
    features, nonlinear_fit, predict, ridge_candidates, standardize,
)
from ising.training.checkpoint import save_atomic
from ising.utils.config import load_config

from evaluate import read_frozen, test_observables

CONFIG = ROOT / "configs/nonlinear_probe.yaml"


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def read_inputs(cfg):
    base = load_config()
    frozen = read_frozen(base)
    grid = set(product(*(cfg["ae_conditions"][key] for key in
                         ("architectures", "latent_dims", "seeds"))))
    runs = {}
    for r in frozen["runs"]:
        key = (r["architecture"], r["latent_dim"], r["seed"])
        score_file = ROOT / cfg["reference_metrics"] / f"{r['run_id']}.json"
        score = json.loads(score_file.read_text())
        if score["checkpoint_sha256"] != r["checkpoint_sha256"] or score["distances"] != cfg["distances"]:
            raise ValueError(f"Frozen score metadata differs: {r['run_id']}")
        for split, n in (("train", 35700), ("validation", 15300), ("test", 51000)):
            artifact = score["latent_artifacts"][split]
            path = ROOT / cfg["latent_root"] / r["run_id"] / f"{split}.npy"
            if artifact["shape"] != [n, r["latent_dim"]] or digest(path) != artifact["sha256"]:
                raise ValueError(f"Latent integrity error: {path}")
        runs[key] = score
    if set(runs) != grid or cfg["distances"] != base["physics"]["distances"]:
        raise ValueError("Expected the fixed evaluation grid")
    return runs


def latent(cfg, run, split):
    path = ROOT / cfg["latent_root"] / run["run_id"] / f"{split}.npy"
    values = np.load(path, allow_pickle=False)
    if values.shape != tuple(run["latent_artifacts"][split]["shape"]) or not np.isfinite(values).all():
        raise ValueError(f"Invalid latent array: {path}")
    return values


def jobs(runs, family, seeds):
    for seed in (seeds if family == "nonlinear" else [None]):
        yield f"{family}_shared" + (f"_s{seed}" if seed is not None else ""), None, "magnetization", seed
    for (arch, dim, seed), run in runs.items():
        for kind in ("latent", "controlled"):
            yield f"{family}_{kind}_{arch}_d{dim}_s{seed}", run, kind, seed


def diagnostic(y, pred):
    err = (y - pred)**2
    total = err.sum(axis=0)
    return dict(max_abs_error=np.abs(y-pred).max(axis=0).tolist(),
                top10_sse_share=np.divide(np.sort(err, axis=0)[-10:].sum(axis=0), total,
                                          out=np.zeros_like(total), where=total > 0).tolist())


def fit(cfg, runs, out):
    _, obs, _, train, val = load_train_source()
    train, val = obs[train], obs[val]
    state_dir = out / "models"
    state_dir.mkdir(parents=True, exist_ok=True)
    logs = out / "validation"
    logs.mkdir(exist_ok=True)
    # Each stage uses only Train and Validation arrays. Test files are hashed for integrity.
    for family in ("ridge", "nonlinear"):
        for run_id, run, kind, seed in jobs(runs, family, cfg["ae_conditions"]["seeds"]):
            x = features(train[:, 0], latent(cfg, run, "train") if run else None, kind)
            v = features(val[:, 0], latent(cfg, run, "validation") if run else None, kind)
            xs, vs, mean, scale = standardize(x, v)
            if family == "ridge":
                weights, selected, history = ridge_candidates(
                    xs, train[:, 2:], vs, val[:, 2:], cfg["ridge"]["alphas"])
            else:
                weights, selected, history = nonlinear_fit(
                    xs, train[:, 2:], vs, val[:, 2:], seed, cfg["nonlinear"])
            state = dict(model=weights, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale))
            pred = predict(family, state, v, cfg["nonlinear"])
            path = state_dir / f"{run_id}.pt"
            save_atomic(path, state)
            save_atomic(logs / f"{run_id}.json", dict(
                run_id=run_id, family=family, feature_set=kind, seed=seed, selected=selected,
                history=history, validation=regression_metrics(val[:, 2:], pred),
                diagnostics=diagnostic(val[:, 2:], pred), model_sha256=digest(path),
                checkpoint_sha256=run["checkpoint_sha256"] if run else None,
                latent_sha256={k: run["latent_artifacts"][k]["sha256"]
                               for k in ("train", "validation")} if run else None,
            ))
            print(run_id, selected, flush=True)


def fit_manifest(cfg, runs, out):
    entries = []
    for family in ("ridge", "nonlinear"):
        for run_id, _, _, _ in jobs(runs, family, cfg["ae_conditions"]["seeds"]):
            log = out / "validation" / f"{run_id}.json"
            path = out / "models" / f"{run_id}.pt"
            row = json.loads(log.read_text())
            if digest(path) != row["model_sha256"]:
                raise ValueError(f"Selected model changed: {run_id}")
            entries.append(dict(run_id=run_id, family=family, model_sha256=digest(path),
                                selection_sha256=digest(log)))
    base = load_config()
    return dict(config_sha256=digest(CONFIG), checkpoint_manifest_sha256=digest(ROOT / cfg["checkpoint_manifest"]),
                split_manifest_sha256=digest(ROOT / base["split"]["manifest"]), entries=entries)


def score(cfg, runs, out):
    lock = out / "selection.json"
    if fit_manifest(cfg, runs, out) != json.loads(lock.read_text()):
        raise ValueError("Validation selection disagrees with the frozen records")
    audit = out / "test_access.json"
    access = dict(purpose=cfg["test_status"], selection_sha256=digest(lock))
    if not audit.exists():
        save_atomic(audit, dict(timestamp=now(), **access))
    elif any(json.loads(audit.read_text()).get(key) != value for key, value in access.items()):
        raise ValueError("Saved Test access record refers to a different selection")
    test = load_dataset("test", final_evaluation=True)
    targets = test_observables(test, load_config()["physics"]["boundary"])
    m, y = targets[:, 0], targets[:, 1:]
    rows = {key: {"run_id": run["run_id"], "architecture": key[0], "latent_dim": key[1],
                  "seed": key[2], "ols_Q": run["scores"]["Q"], "families": {}}
            for key, run in runs.items()}
    for family in ("ridge", "nonlinear"):
        common = {}
        for run_id, run, kind, seed in jobs(runs, family, cfg["ae_conditions"]["seeds"]):
            path = out / "models" / f"{run_id}.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            x = features(m, latent(cfg, run, "test") if run else None, kind)
            pred = predict(family, state, x, cfg["nonlinear"])
            scores = regression_metrics(y, pred)
            if not np.isfinite(scores["r2"]).all():
                raise ValueError(f"Undefined score: {run_id}")
            if run is None:
                common[seed] = scores
                continue
            key = (run["architecture"], run["latent_dim"], seed)
            baseline = common[seed if family == "nonlinear" else None]
            result = rows[key]["families"].setdefault(family, {"baseline": baseline})
            result[kind] = scores
            if kind == "controlled":
                delta = np.array(scores["r2"]) - result["baseline"]["r2"]
                result.update(incremental_r2=delta.tolist(), Q=float(delta.mean()),
                              diagnostics=diagnostic(y, pred))
    save_atomic(out / "test_results.json", dict(test_rows=len(test), scope=cfg["test_status"],
                                                distances=cfg["distances"], runs=list(rows.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "test"))
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    runs = read_inputs(cfg)
    out = ROOT / cfg["output_root"]
    torch.set_num_threads(1)
    if args.phase == "fit":
        if (out / "selection.json").exists():
            raise FileExistsError("Frozen selection already exists")
        fit(cfg, runs, out)
        save_atomic(out / "selection.json", fit_manifest(cfg, runs, out))
    else:
        score(cfg, runs, out)


if __name__ == "__main__":
    main()
