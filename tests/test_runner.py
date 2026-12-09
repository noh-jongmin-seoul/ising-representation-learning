import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ising.training import runner

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(
    not all((DATA / relative).is_file() for relative in (
        "raw/ising-32x32.npy", "processed/base_spins.npy", "processed/base_observables.npy",
        "splits/train.npy", "splits/validation.npy",
    )),
    reason="requires local Train and Validation artifacts",
)
@pytest.mark.parametrize("architecture", ["mlp", "cnn"])
def test_experiment_with_real_splits_and_checkpoint_resume(tmp_path, monkeypatch, architecture):
    opened_splits = []
    probe_training_rows = []
    load_dataset = runner.load_dataset
    probe_suite = runner.ProbeSuite

    def track_split(split, **kwargs):
        assert split in ("train", "validation")
        opened_splits.append(split)
        return load_dataset(split, **kwargs)

    def track_probe(magnetization, targets):
        probe_training_rows.append(np.column_stack((magnetization, targets)))
        return probe_suite(magnetization, targets)

    monkeypatch.setattr(runner, "load_dataset", track_split)
    monkeypatch.setattr(runner, "ProbeSuite", track_probe)
    settings = dict(
        architecture=architecture, latent_dim=16, lr=.001, seed=42, stage="integration",
        output_dir=tmp_path, device="cpu", sample_limit=40,
    )
    direct = runner.run_experiment(**settings, run_id="direct", epochs=2)
    runner.run_experiment(**settings, run_id="resumed", epochs=1)
    resumed = runner.run_experiment(**settings, run_id="resumed", epochs=2, resume=True)

    assert set(opened_splits) == {"train", "validation"}
    assert [row["epoch"] for row in resumed["history"]] == [1, 2]
    for loss in ("train_mse", "validation_mse"):
        actual = [row[loss] for row in resumed["history"]]
        assert all(math.isfinite(value) for value in actual)
        assert actual == [row[loss] for row in direct["history"]]
    expected_best = min(resumed["history"], key=lambda row: row["validation_mse"])["epoch"]
    assert resumed["best_epoch"] == direct["best_epoch"] == expected_best

    checkpoints = tmp_path / "checkpoints/integration"
    for filename in ("best.pt", "last.pt"):
        continuous = torch.load(checkpoints / "direct" / filename, weights_only=True)
        restored = torch.load(checkpoints / "resumed" / filename, weights_only=True)
        assert restored["epoch"] == continuous["epoch"]
        for name, tensor in restored["model"].items():
            torch.testing.assert_close(tensor, continuous["model"][name], rtol=0, atol=0)

    logs = tmp_path / "logs/integration/resumed"
    assert json.loads((logs / "history.json").read_text()) == resumed["history"]
    assert json.loads((logs / "summary.json").read_text())["best_epoch"] == expected_best
    config = json.loads((logs / "config.json").read_text())
    assert config["samples"] == [40, 40]
    assert config["epochs"] == 2
    assert config["lr"] == .001
    probe = resumed["probe"]
    assert probe == direct["probe"]
    assert probe["fit_split"] == "train"
    assert probe["score_split"] == "validation"
    train_indices = np.load(DATA / "splits/train.npy", mmap_mode="r", allow_pickle=False)
    positions = np.linspace(0, len(train_indices) - 1, num=40, dtype=int)
    observables = np.load(DATA / "processed/base_observables.npy", mmap_mode="r", allow_pickle=False)
    expected_probe_rows = observables[train_indices[positions]][:, [0, 2, 3, 4, 5]]
    assert len(probe_training_rows) == 3
    for rows in probe_training_rows:
        np.testing.assert_array_equal(rows, expected_probe_rows)
    for readout in ("baseline", "latent", "controlled", "baseline_5", "controlled_5"):
        scores = probe[readout]
        assert scores["n"] == 40
        assert len(scores["rmse"]) == len(scores["r2"]) == 4
        assert all(math.isfinite(value) for value in scores["rmse"] + scores["r2"])
    assert all(math.isfinite(probe[score]) for score in ("Q", "Q_5"))
    metrics = tmp_path / "metrics/integration/resumed/validation_probe.json"
    assert json.loads(metrics.read_text()) == dict(best_epoch=expected_best, **probe)


def test_sample_limit_is_reserved_for_integration(tmp_path):
    with pytest.raises(ValueError, match="integration"):
        runner.run_experiment(
            architecture="mlp", latent_dim=16, lr=.001, seed=42, epochs=1,
            run_id="invalid", output_dir=tmp_path, stage="pilot", device="cpu",
            sample_limit=40,
        )
    assert not list(tmp_path.iterdir())
