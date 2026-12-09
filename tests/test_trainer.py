import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from ising.training import AutoencoderTrainer
from ising.utils.reproducibility import loader_rng, model_init_rng


def setup_run(root, seed=42):
    x = torch.arange(68, dtype=torch.float32).reshape(17, 4) / 34 - 1
    train = DataLoader(x, batch_size=6, shuffle=True, generator=loader_rng(seed))
    validation = DataLoader(x[:7], batch_size=6, generator=loader_rng(seed + 1))
    with model_init_rng(seed):
        model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 4))
    trainer = AutoencoderTrainer(model, lr=.001, device="cpu")
    kwargs = dict(output_dir=root, stage="unit", run_id="ae", run_config={"seed": seed})
    return trainer, train, validation, kwargs


def test_resume_matches_uninterrupted_training(tmp_path):
    direct, train, validation, kwargs = setup_run(tmp_path / "direct")
    expected = direct.fit(train, validation, epochs=4, **kwargs)
    paused, train, validation, kwargs = setup_run(tmp_path / "paused")
    paused.fit(train, validation, epochs=2, **kwargs)
    # Simulate an interruption after last.pt was published and before best.pt was written.
    (paused.checkpoints / "best.pt").unlink()
    new, train, validation, kwargs = setup_run(tmp_path / "paused")
    actual = new.fit(train, validation, epochs=4, resume=True, **kwargs)
    for key in ("train_mse", "validation_mse"):
        assert [row[key] for row in expected] == [row[key] for row in actual]
    for a, b in zip(new.model.parameters(), direct.model.parameters(), strict=True):
        assert torch.equal(a, b)
    assert new.load_best() == min(expected, key=lambda r: r["validation_mse"])["epoch"]
    logs = tmp_path / "paused/logs/unit/ae"
    assert json.loads((logs / "history.json").read_text()) == actual
    assert json.loads((logs / "summary.json").read_text())["completed_epochs"] == 4
    config = json.loads((logs / "config.json").read_text())
    assert config["epochs"] == 4
    assert config["optimizer"] == dict(name="adam", betas=[.9, .999], eps=1e-8, weight_decay=0)
    assert json.loads((logs / "environment.json").read_text())["device"] == "cpu"
    with pytest.raises(FileExistsError):
        new.fit(train, validation, epochs=4, **kwargs)
    kwargs["run_config"]["seed"] = 123
    with pytest.raises(ValueError, match="Resume"):
        new.fit(train, validation, epochs=5, resume=True, **kwargs)


def test_sample_weighting_eval_mode_and_earliest_tie(tmp_path):
    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)
    flags = []
    model.register_forward_hook(lambda m, x, y: flags.append((m.training, torch.is_grad_enabled())))
    trainer = AutoencoderTrainer(model, lr=.001, device="cpu")
    train = DataLoader(torch.zeros(3, 1), batch_size=2, generator=loader_rng(42))
    val = DataLoader(torch.tensor([[0.], [0.], [3.]]), batch_size=2)
    history = trainer.fit(train, val, epochs=2, output_dir=tmp_path, stage="unit",
                          run_id="ties", run_config={})
    assert flags == ([(True, True)] * 2 + [(False, False)] * 2) * 2
    assert [row["validation_mse"] for row in history] == [3., 3.]
    assert trainer.load_best() == 1
    assert not model.training


def test_nonfinite_validation_preserves_last_complete_epoch(tmp_path):
    trainer, train, validation, kwargs = setup_run(tmp_path)
    trainer.fit(train, validation, epochs=1, **kwargs)
    validation = DataLoader(torch.full((7, 4), float("nan")), batch_size=6, generator=loader_rng(43))
    with pytest.raises(FloatingPointError):
        trainer.fit(train, validation, epochs=2, resume=True, **kwargs)
    state = torch.load(trainer.checkpoints / "last.pt", weights_only=True)
    assert state["epoch"] == 1


@pytest.mark.parametrize("roles", [("test", "validation"), ("train", "test"), ("validation", "train")])
def test_reject_wrong_source_roles_before_training(tmp_path, roles):
    trainer, train, val, kwargs = setup_run(tmp_path)
    train.dataset.split, val.dataset.split = roles
    with pytest.raises(ValueError, match="loader"):
        trainer.fit(train, val, epochs=1, **kwargs)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
@pytest.mark.parametrize("architecture", ["mlp", "cnn"])
def test_mps_checkpoint_resume(tmp_path, architecture):
    from ising.models import CNNAutoencoder, MLPAutoencoder

    kind = {"mlp": MLPAutoencoder, "cnn": CNNAutoencoder}[architecture]
    spins = torch.randint(2, (47, 1, 32, 32), generator=loader_rng(123)).float() * 2 - 1

    def run(epochs, run_id, resume=False):
        with model_init_rng(42):
            model = kind(16)
        trainer = AutoencoderTrainer(model, lr=.001, device="mps")
        train = DataLoader(spins[:32], batch_size=8, shuffle=True, generator=loader_rng(42))
        val = DataLoader(spins[32:], batch_size=8, generator=loader_rng(43))
        history = trainer.fit(train, val, epochs=epochs, output_dir=tmp_path,
                              stage="test", run_id=run_id, run_config={"seed": 42},
                              resume=resume)
        return trainer, history

    direct, expected = run(2, "direct")
    run(1, "resumed")
    resumed, actual = run(2, "resumed", resume=True)
    for key in ("train_mse", "validation_mse"):
        assert [row[key] for row in actual] == [row[key] for row in expected]
    for a, b in zip(direct.model.parameters(), resumed.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert resumed.load_best() == direct.load_best()
    for a, b in zip(direct.model.parameters(), resumed.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
