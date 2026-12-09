"""Evaluate frozen main-experiment models on the complete provided Test set."""
from datetime import datetime
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import numpy as np
import torch

from ising.data.dataloader import make_loader
from ising.data.dataset import ROOT, load_dataset
from ising.data.eda import load_train_source
from ising.data.splits import digest
from ising.evaluation import ProbeSuite, evaluate, grouped_rmse, reconstruction_mse
from ising.models import CNNAutoencoder, MLPAutoencoder
from ising.physics.observables import DISTANCES, observables
from ising.training.checkpoint import save_atomic
from ising.utils.config import load_config
from ising.utils.device import resolve_device

OUTPUT = ROOT / "outputs"
CHECKPOINTS = OUTPUT / "metrics/main/checkpoint_manifest.json"


def read_frozen(cfg):
    manifest = json.loads(CHECKPOINTS.read_text())
    split_path = ROOT / cfg["split"]["manifest"]
    split = json.loads(split_path.read_text())
    runs = manifest["runs"]
    expected = set(product(cfg["model"]["architectures"], cfg["model"]["latent_dims"],
                           cfg["training"]["seeds"]))
    actual = {(r["architecture"], r["latent_dim"], r["seed"]) for r in runs}
    if (len(runs) != len(expected) or actual != expected
            or manifest["spec_version"] != cfg["spec_version"]
            or manifest["dtype"] != cfg["dtype"]
            or manifest["batch_size"] != cfg["training"]["batch_size"]
            or manifest["epochs"] != cfg["training"]["epochs"]
            or manifest["split_manifest_sha256"] != digest(split_path)
            or manifest["selected_lr_sha256"] != digest(ROOT / "configs/selected_lr.yaml")
            or manifest["source_sha256"] != split["source_sha256"]):
        raise ValueError("Final evaluation inputs disagree with the fixed manifest")
    for name, sha in manifest["source_sha256"].items():
        if digest(ROOT / "data/raw" / name) != sha:
            raise ValueError(f"Source fingerprint changed: {name}")
    for run in runs:
        path = ROOT / run["checkpoint"]
        if digest(path) != run["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint fingerprint changed: {run['run_id']}")
    return manifest


@torch.inference_mode()
def extract(model, loader, device, *, reconstruct=False):
    latent, errors = [], []
    for batch in loader:
        spins = batch.to(device)
        z = model.encode(spins)
        latent.append(z.cpu().numpy())
        if reconstruct:
            err = (model.decode(z) - spins).square().mean(dim=(1, 2, 3))
            errors.append(err.cpu().numpy())
    z = np.concatenate(latent)
    mse = np.concatenate(errors).astype(np.float64) if reconstruct else None
    if not np.isfinite(z).all() or (mse is not None and not np.isfinite(mse).all()):
        raise ValueError("Nonfinite latent or reconstruction error")
    return z, mse


def save_array(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.save(stream, values, allow_pickle=False)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def test_observables(dataset, boundary):
    parts = []
    for indices in np.array_split(dataset.indices, 51):
        m, _, corr = observables(dataset.spins[indices], boundary=boundary)
        parts.append(np.column_stack((m, corr)))
    return np.concatenate(parts).astype(np.float64)


def main():
    cfg = load_config()
    manifest = read_frozen(cfg)
    device = resolve_device(manifest["device"])
    train = load_dataset("train")
    validation = load_dataset("validation")
    _, train_source, _, train_rows, validation_rows = load_train_source()
    np.testing.assert_array_equal(train.indices, train_rows)
    np.testing.assert_array_equal(validation.indices, validation_rows)
    a = train_source[train_rows]
    suite = ProbeSuite(a[:, 0], a[:, 2:])
    metrics = OUTPUT / "metrics/final"
    metrics.mkdir(parents=True, exist_ok=True)
    audit = metrics / "test_access.json"
    access = dict(timestamp=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                  purpose="final reconstruction and linear probe evaluation",
                  checkpoint_manifest_sha256=digest(CHECKPOINTS),
                  split_manifest_sha256=manifest["split_manifest_sha256"])
    if not audit.exists():
        save_atomic(audit, access)
    elif any(json.loads(audit.read_text())[k] != v for k, v in access.items() if k != "timestamp"):
        raise ValueError("Saved Test access record refers to different inputs")
    test = load_dataset("test", final_evaluation=True)
    temperature = np.load(ROOT / "data/raw/ising-test-32x32-lbl.npy",
                          allow_pickle=False)[test.indices, 1]
    if not np.isfinite(temperature).all():
        raise ValueError("Nonfinite Test temperatures")
    targets = test_observables(test, cfg["physics"]["boundary"])
    m, y = targets[:, 0], targets[:, 1:]
    bins = np.searchsorted([.25, .50, .75], np.abs(m), side="right")
    baseline_mse = float(reconstruction_mse(m).mean())

    loaders = {ds.split: make_loader(ds, seed=cfg["split"]["seed"])
               for ds in (train, validation, test)}
    results = []
    for run in manifest["runs"]:
        run_id, dim = run["run_id"], run["latent_dim"]
        model = (CNNAutoencoder(dim, padding_mode=cfg["model"]["cnn_padding"])
                 if run["architecture"] == "cnn" else MLPAutoencoder(dim))
        state = torch.load(ROOT / run["checkpoint"], map_location="cpu", weights_only=True)
        if state["epoch"] != run["best_epoch"] or state["validation_mse"] != run["best_validation_mse"]:
            raise ValueError(f"Checkpoint metadata changed: {run_id}")
        model.load_state_dict(state["model"])
        model.to(device).eval().requires_grad_(False)
        latents = {}
        for split, loader in loaders.items():
            z, mse = extract(model, loader, device, reconstruct=split == "test")
            if z.shape != (len(loader.dataset), dim):
                raise ValueError(f"Unexpected latent shape for {run_id}/{split}")
            latents[split] = z
            if mse is not None:
                test_mse = float(mse.mean())
        probe = suite.fit_latent(latents["train"])
        predictions = probe.predict(m, latents["test"])
        scores = evaluate(y, predictions)
        out = OUTPUT / "latents" / run_id
        latent_artifacts = {}
        for split, z in latents.items():
            path = out / f"{split}.npy"
            save_array(path, z)
            latent_artifacts[split] = dict(shape=list(z.shape), dtype=str(z.dtype), sha256=digest(path))
        report = dict(
            run_id=run_id, architecture=run["architecture"], latent_dim=dim, seed=run["seed"],
            checkpoint_sha256=run["checkpoint_sha256"], best_epoch=run["best_epoch"],
            distances=list(DISTANCES), fit_split="train", score_split="test",
            test_rows=len(test), reconstruction_mse=test_mse,
            magnetization_reconstruction_mse=baseline_mse, latent_artifacts=latent_artifacts,
            latent_variance={k: z.var(axis=0, dtype=np.float64).tolist() for k, z in latents.items()},
            fits=probe.diagnostics, scores=scores, abs_m_bin_edges=[0, .25, .50, .75, 1],
            grouped={name: dict(temperature=grouped_rmse(y, pred, temperature),
                                abs_m_bin=grouped_rmse(y, pred, bins))
                     for name, pred in predictions.items()},
        )
        save_atomic(metrics / f"{run_id}.json", report)
        results.append({k: report[k] for k in ("run_id", "architecture", "latent_dim", "seed",
                                               "test_rows", "reconstruction_mse")})
        print(f"{len(results)}/18 {run_id} · Test reconstruction MSE {test_mse:.8f}", flush=True)
    save_atomic(metrics / "summary.json", dict(
        checkpoint_manifest_sha256=digest(CHECKPOINTS), device=str(device),
        magnetization_reconstruction_mse=baseline_mse, runs=results))


if __name__ == "__main__":
    main()
