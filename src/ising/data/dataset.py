"""Source-local AE inputs. Temperature, phase and probe targets stay outside batches."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ising.data.splits import digest
from ising.physics.observables import to_spins
from ising.utils.config import load_config

ROOT = Path(__file__).resolve().parents[3]


class IsingDataset(Dataset):
    """Keep the source row mapping available for ordered latent extraction."""

    def __init__(self, spins, indices, split):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown split: {split}")
        raw = split == "test"
        expected = (32, 32) if raw else (1, 32, 32)
        if spins.shape[1:] != expected or spins.dtype != (np.int8 if raw else np.float32):
            raise ValueError("Unexpected spin shape or dtype")
        if (indices.ndim != 1 or indices.dtype != np.int64 or not len(indices)
                or indices[0] < 0 or indices[-1] >= len(spins)
                or np.any(indices[1:] <= indices[:-1])):
            raise ValueError("Expected sorted, unique source row indices")
        if raw and len(indices) != len(spins):
            raise ValueError("Final evaluation requires the entire Test source")
        self.spins = spins
        self.indices = indices
        self.split = split

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.spins[self.indices[index]]
        if self.split == "test":
            return torch.from_numpy(to_spins(row)[None])
        # Copy a single row so PyTorch cannot write through the read-only map.
        return torch.from_numpy(row.copy())


def load_dataset(split, *, final_evaluation=False):
    """Verify the selected source and its indices before opening a split."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split: {split}")
    if split == "test" and not final_evaluation:
        raise ValueError("Test is reserved for final evaluation")
    cfg = load_config()
    meta = json.loads((ROOT / cfg["split"]["manifest"]).read_text())
    entry = meta["splits"][split]
    source = "ising-test-32x32.npy" if split == "test" else "ising-32x32.npy"
    if (meta["spec_version"] != cfg["spec_version"] or meta["seed"] != cfg["split"]["seed"]
            or meta["policy_sha256"] != digest(ROOT / cfg["split"]["policy"])
            or entry["source"] != source or entry["index"] != f"splits/{split}.npy"):
        raise ValueError("Split metadata disagrees with the configured source or policy")
    data = ROOT / "data"
    raw = data / "raw" / source
    if digest(raw) != meta["source_sha256"][source]:
        raise ValueError(f"Source SHA-256 mismatch: {source}")

    def artifact(name):
        path = data / name
        if digest(path) != meta["artifacts"][name]["sha256"]:
            raise ValueError(f"Artifact SHA-256 mismatch: {name}")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    indices = artifact(entry["index"])
    spins = (np.load(raw, mmap_mode="r", allow_pickle=False) if split == "test"
             else artifact("processed/base_spins.npy"))
    if len(indices) != entry["rows"] or len(spins) != 51000:
        raise ValueError("Unexpected row count")
    return IsingDataset(spins, indices, split)
