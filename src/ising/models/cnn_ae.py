from torch import nn

from .autoencoder import Autoencoder


class CNNAutoencoder(Autoencoder):
    def __init__(self, latent_dim: int, padding_mode: str = "zeros"):
        super().__init__(latent_dim)
        if padding_mode not in ("zeros", "circular"):
            raise ValueError("Expected zeros or circular padding")

        def conv(inputs, outputs, stride=1):
            return nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1,
                             padding_mode=padding_mode)

        self.encoder = nn.Sequential(
            conv(1, 16, 2), nn.ReLU(),
            conv(16, 32, 2), nn.ReLU(),
            conv(32, 64, 2), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1024, 128), nn.ReLU(),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 1024), nn.ReLU(),
            nn.Unflatten(1, (64, 4, 4)),
            nn.Upsample(scale_factor=2, mode="nearest"),
            conv(64, 32), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            conv(32, 16), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            conv(16, 1),
        )
        self.initialize()
