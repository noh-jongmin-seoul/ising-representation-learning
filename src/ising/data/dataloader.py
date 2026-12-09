"""One independent generator per loader, retained across epochs."""
from torch.utils.data import DataLoader

from ising.data.dataset import IsingDataset
from ising.utils.config import load_config
from ising.utils.reproducibility import loader_rng


def make_loader(dataset: IsingDataset, *, seed: int, training=False, batch_size=None):
    """Use training=True only for optimizer steps. Other passes preserve source order."""
    if training and dataset.split != "train":
        raise ValueError("Only Train may be shuffled for training")
    settings = load_config()["training"]
    if settings["drop_last"] or not settings["shuffle_train"]:
        raise ValueError("Training requires shuffle and all splits require the last batch")
    return DataLoader(dataset, batch_size=settings["batch_size"] if batch_size is None else batch_size,
                      shuffle=training, drop_last=False, generator=loader_rng(seed))
