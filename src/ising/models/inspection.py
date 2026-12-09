"""Static operation counts for one sample through the sequential AE stacks."""
import torch
from torch import nn

from .autoencoder import Autoencoder


@torch.no_grad()
def inspect_layers(model: Autoencoder) -> list[dict]:
    """Count one MAC per input weight per output, excluding bias and activation."""
    x = next(model.parameters()).new_zeros((1, 1, 32, 32))
    rows = []
    for name, stack in (("encoder", model.encoder), ("decoder", model.decoder)):
        for layer in stack:
            x = layer(x)
            macs = 0
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                macs = layer.weight[0].numel() * x.numel()
            rows.append(dict(stack=name, layer=type(layer).__name__, shape=tuple(x.shape[1:]),
                             parameters=sum(p.numel() for p in layer.parameters() if p.requires_grad),
                             macs=macs))
    return rows
