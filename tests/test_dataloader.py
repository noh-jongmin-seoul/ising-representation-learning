from pathlib import Path

import numpy as np
import pytest
import torch

from ising.data.dataloader import make_loader
from ising.data.dataset import IsingDataset, load_dataset
from ising.utils.reproducibility import model_init_rng

DATA = Path(__file__).resolve().parents[1] / "data"


def test_test_access_and_conversion():
    with pytest.raises(ValueError, match="final evaluation"):
        load_dataset("test")
    with pytest.raises(ValueError, match="Unknown"):
        load_dataset("other")
    # Exercise Test scale and encoding entirely with synthetic arrays.
    bits = (np.arange(51000) % 2).astype(np.int8)
    raw = np.broadcast_to(bits[:, None, None], (51000, 32, 32))
    ds = IsingDataset(raw, np.arange(51000), "test")
    with pytest.raises(ValueError):
        make_loader(ds, seed=42, training=True)
    with pytest.raises(ValueError):
        IsingDataset(raw, np.arange(50999), "test")
    loader = make_loader(ds, seed=42)
    assert len(loader) == 200
    for batch in loader:
        assert batch.shape[1:] == (1, 32, 32) and batch.dtype == torch.float32
        assert torch.all(batch[::2] == -1) and torch.all(batch[1::2] == 1)
    assert len(batch) == 56


def test_reproducible_order_independent_of_initialization_and_validation():
    spins = np.zeros((37, 1, 32, 32), dtype=np.float32)
    spins.reshape(37, -1)[:, :6] = ((np.arange(37)[:, None] >> np.arange(6)) & 1)
    spins = 2 * spins - 1
    ds = IsingDataset(spins, np.arange(37), "train")

    def epochs(seed, width):
        with model_init_rng(seed):
            torch.nn.Linear(12, width)
        loader = make_loader(ds, training=True, seed=seed, batch_size=8)
        first = torch.cat(list(loader))
        if width == 4:
            ordered = make_loader(ds, seed=seed)
            torch.testing.assert_close(next(iter(ordered)), torch.from_numpy(spins))
        return first, torch.cat(list(loader))

    a, b = epochs(42, 4)
    c, d = epochs(42, 128)
    assert torch.equal(a, c) and torch.equal(b, d)
    assert not torch.equal(a, b) and not torch.equal(a, epochs(123, 4)[0])


@pytest.mark.skipif(not (DATA / "processed/base_spins.npy").exists(), reason="local Train data")
def test_real_batches():
    for split, n, steps, last in [("train", 35700, 140, 116), ("validation", 15300, 60, 196)]:
        ds = load_dataset(split)
        assert len(ds) == n
        loader = make_loader(ds, training=split == "train", seed=42)
        assert len(loader) == steps
        if split == "train":
            replica = make_loader(ds, training=True, seed=42)
            first_order = list(loader.sampler)
            assert first_order == list(replica.sampler)
            assert sorted(first_order) == list(range(n))
            assert first_order != list(loader.sampler)
        seen = 0
        for batch in loader:
            assert batch.shape[1:] == (1, 32, 32) and batch.dtype == torch.float32
            assert torch.all(batch.abs() == 1)
            if split == "validation":
                np.testing.assert_array_equal(batch.numpy(), ds.spins[ds.indices[seen:seen+len(batch)]])
            seen += len(batch)
        assert seen == n and len(batch) == last
        if split == "validation":
            with pytest.raises(ValueError):
                make_loader(ds, training=True, seed=42)
