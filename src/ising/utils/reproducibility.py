from contextlib import contextmanager

import numpy as np
import torch


def split_rng(seed: int) -> np.random.Generator:
    """Create a local generator for splitting the provided Train source."""
    return np.random.Generator(np.random.PCG64(seed))


@contextmanager
def model_init_rng(training_seed: int):
    """Construct and initialize the model on CPU here, then move it to device."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(training_seed)
        yield


def loader_rng(training_seed: int) -> torch.Generator:
    """Pass one generator per run to the training DataLoader, across epochs."""
    return torch.Generator(device="cpu").manual_seed(training_seed)
