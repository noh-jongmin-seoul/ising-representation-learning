"""Shared spin autoencoder interface and initialization (specification §§5, 8)."""
from torch import Tensor, nn


class Autoencoder(nn.Module):
    encoder: nn.Sequential
    decoder: nn.Sequential

    def __init__(self, latent_dim: int):
        super().__init__()
        if latent_dim not in (4, 16, 64):
            raise ValueError("Expected latent dimension 4, 16 or 64")
        self.latent_dim = latent_dim

    def initialize(self):
        """Each stack ends in a linear projection, possibly followed by reshaping."""
        for stack in (self.encoder, self.decoder):
            layers = [m for m in stack if isinstance(m, (nn.Linear, nn.Conv2d))]
            for layer in layers[:-1]:
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            nn.init.xavier_normal_(layers[-1].weight, gain=1.0)
            for layer in layers:
                nn.init.zeros_(layer.bias)

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1:] != (1, 32, 32):
            raise ValueError("Expected spin inputs of shape (B, 1, 32, 32)")
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(f"Expected latent shape (B, {self.latent_dim})")
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))
