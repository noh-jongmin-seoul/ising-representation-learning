from torch import nn

from .autoencoder import Autoencoder


class MLPAutoencoder(Autoencoder):
    def __init__(self, latent_dim: int):
        super().__init__(latent_dim)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1024),
            nn.Unflatten(1, (1, 32, 32)),
        )
        self.initialize()
