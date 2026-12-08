import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from ising.utils.config import load_config
from ising.utils.device import resolve_device
from ising.utils.reproducibility import loader_rng, model_init_rng, split_rng


def test_base_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config["split"]["seed"] == 42
    assert config["split"]["train_fraction"] == 0.7
    assert config["training"]["seeds"] == [42, 123, 2026]
    assert config["training"]["optimizer"]["eps"] == 1e-8
    assert config["lr_search"]["candidates"] == [0.0003, 0.001, 0.003]
    path = tmp_path / "old.yaml"
    path.write_text("spec_version: v1.0")
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize("available", [True, False])
def test_device_selection(available, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device().type == ("mps" if available else "cpu")
    if not available:
        with pytest.raises(RuntimeError):
            resolve_device("mps")
    with pytest.raises(ValueError):
        resolve_device("unknown")


def test_device_gradient():
    x = torch.tensor([2.0], device=resolve_device(load_config()["device"]),
                     dtype=torch.float32, requires_grad=True)
    x.square().sum().backward()
    assert x.grad.item() == 4.0


def test_independent_random_states():
    seed = load_config()["split"]["seed"]
    original = torch.get_rng_state()
    split = split_rng(seed)
    expected = split_rng(seed).permutation(100)
    weights = []
    for training_seed in (42, 123, 42):
        with model_init_rng(training_seed):
            weights.append(torch.nn.Linear(16, 4).weight.detach())
        torch.randperm(100, generator=loader_rng(training_seed))
    assert torch.equal(original, torch.get_rng_state())
    assert torch.equal(weights[0], weights[2])
    assert not torch.equal(weights[0], weights[1])
    np.testing.assert_array_equal(split.permutation(100), expected)


def batch_orders(seed, width):
    settings = load_config()["training"]
    generator = loader_rng(seed)
    with model_init_rng(seed):
        torch.nn.Linear(32, width)
    loader = DataLoader(range(35_700), batch_size=settings["batch_size"],
                        shuffle=settings["shuffle_train"], generator=generator,
                        drop_last=settings["drop_last"])
    orders = []
    for _ in range(2):
        batches = list(loader)
        assert len(batches) == 140 and len(batches[-1]) == 116
        order = torch.cat(batches)
        assert torch.equal(order.sort().values, torch.arange(35_700))
        orders.append(order)
    return torch.stack(orders)


def test_batch_order_across_initializations():
    first = batch_orders(42, 4)
    assert torch.equal(first, batch_orders(42, 128))
    assert not torch.equal(first[0], first[1])
    assert not torch.equal(first[0], batch_orders(123, 4)[0])
