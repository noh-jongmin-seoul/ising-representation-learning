"""Epoch-boundary checkpoint helpers for CPU and MPS experiments."""
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def save_atomic(path: Path, value):
    """Publish a complete checkpoint or JSON log on the same filesystem."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            if path.suffix == ".pt":
                torch.save(value, stream)
            else:
                stream.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def capture_rng(device, loaders):
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
        "cpu": torch.get_rng_state(),
        "mps": torch.mps.get_rng_state() if device.type == "mps" else None,
        "loaders": [loader.generator.get_state() if loader.generator is not None else None
                    for loader in loaders],
    }


def restore_rng(state, loaders):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["mps"] is not None:
        torch.mps.set_rng_state(state["mps"])
    for loader, rng in zip(loaders, state["loaders"], strict=True):
        if rng is not None:
            loader.generator.set_state(rng)
