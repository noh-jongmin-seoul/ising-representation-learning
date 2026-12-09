"""Run a single configured AE experiment on the fixed Train/Validation split."""
import json
from pathlib import Path

import numpy as np
import torch

from ising.data.dataloader import make_loader
from ising.data.dataset import ROOT, IsingDataset, load_dataset
from ising.data.eda import load_train_source
from ising.data.splits import digest
from ising.evaluation import ProbeSuite, evaluate
from ising.models import CNNAutoencoder, MLPAutoencoder
from ising.utils.config import load_config
from ising.utils.device import resolve_device
from ising.utils.reproducibility import model_init_rng

from .checkpoint import save_atomic
from .trainer import AutoencoderTrainer


def _integration_subset(dataset, limit):
    if limit is None or limit >= len(dataset):
        return dataset
    positions = np.linspace(0, len(dataset) - 1, num=limit, dtype=int)
    return IsingDataset(dataset.spins, dataset.indices[positions], dataset.split)


@torch.inference_mode()
def _encode(model, loader, device):
    model.eval()
    return torch.cat([model.encode(batch.to(device)).cpu() for batch in loader]).numpy()


def _validation_probe(model, train, validation, seed, device, batch_size):
    _, observables, _, _, _ = load_train_source()
    a, b = observables[train.indices], observables[validation.indices]
    train_z = _encode(model, make_loader(train, seed=seed, batch_size=batch_size), device)
    validation_z = _encode(model, make_loader(validation, seed=seed, batch_size=batch_size), device)
    probe = ProbeSuite(a[:, 0], a[:, 2:]).fit_latent(train_z)
    scores = evaluate(b[:, 2:], probe.predict(b[:, 0], validation_z))
    scores.update(fit_split="train", score_split="validation", fits=probe.diagnostics)
    return scores


def run_experiment(*, architecture, latent_dim, lr, seed, epochs, run_id, output_dir,
                   stage="integration", device="cpu", resume=False, sample_limit=None,
                   probe=True, batch_size=None):
    """Train one model and optionally run a Train-fitted Validation diagnostic."""
    cfg = load_config()
    model_cfg = cfg["model"]
    if architecture not in model_cfg["architectures"] or latent_dim not in model_cfg["latent_dims"]:
        raise ValueError("Architecture or latent dimension outside the configured grid")
    if stage not in ("integration", "pilot", "lr_search", "main"):
        raise ValueError("Unknown experiment stage")
    if batch_size is not None and (stage not in ("pilot", "integration")
                                   or type(batch_size) is not int or batch_size < 1):
        raise ValueError("A positive batch override is available for pilot and integration only")
    if sample_limit is not None and (stage != "integration" or type(sample_limit) is not int
                                     or sample_limit < 2):
        raise ValueError("A sample limit of at least two is available for integration only")
    if probe and stage not in ("integration", "pilot"):
        raise ValueError("Validation probe diagnostics are available for integration and pilot")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a finite positive learning rate")
    if cfg["dtype"] != "float32":
        raise ValueError("Ising experiment requires float32")
    device = resolve_device(device)
    manifest = ROOT / cfg["split"]["manifest"]
    source_hashes = json.loads(manifest.read_text())["source_sha256"]
    if stage == "main":
        for name, expected in source_hashes.items():
            if digest(ROOT / "data" / "raw" / name) != expected:
                raise ValueError(f"Source SHA-256 mismatch: {name}")
    train = _integration_subset(load_dataset("train"), sample_limit)
    validation = _integration_subset(load_dataset("validation"), sample_limit)
    padding = model_cfg["cnn_padding"] if architecture == "cnn" else None
    with model_init_rng(seed):
        model = (CNNAutoencoder(latent_dim, padding_mode=padding) if architecture == "cnn"
                 else MLPAutoencoder(latent_dim))
    model.float()
    trainer = AutoencoderTrainer(model, lr=float(lr), device=device)
    run_config = {
        "spec_version": cfg["spec_version"], "architecture": architecture,
        "latent_dim": latent_dim, "seed": seed, "padding": padding,
        "sample_limit": sample_limit, "probe": probe,
        "split_manifest_sha256": digest(manifest), "source_sha256": source_hashes,
    }
    history = trainer.fit(
        make_loader(train, seed=seed, training=True, batch_size=batch_size),
        make_loader(validation, seed=seed, batch_size=batch_size),
        epochs=epochs, output_dir=output_dir,
        stage=stage, run_id=run_id, run_config=run_config, resume=resume,
    )
    best_epoch = trainer.load_best()
    scores = None
    if probe:
        scores = _validation_probe(model, train, validation, seed, device, batch_size)
        path = Path(output_dir) / "metrics" / stage / run_id / "validation_probe.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_atomic(path, dict(best_epoch=best_epoch, **scores))
    return dict(history=history, best_epoch=best_epoch, probe=scores)
