import pytest
import torch
from torch import nn

from ising.models import CNNAutoencoder, MLPAutoencoder
from ising.models.inspection import inspect_layers
from ising.utils.reproducibility import model_init_rng


@pytest.mark.parametrize("kind", [MLPAutoencoder, CNNAutoencoder])
@pytest.mark.parametrize("d", [4, 16, 64])
def test_autoencoder(kind, d):
    with model_init_rng(42):
        model = kind(d)
    with model_init_rng(42):
        replica = kind(d)
    rows = inspect_layers(model)
    cnn = kind is CNNAutoencoder
    expected = {"encoder": (154496 if cnn else 147712) + 129*d,
                "decoder": (155457 if cnn else 148736) + 128*d}
    for stack, count in expected.items():
        assert sum(r["parameters"] for r in rows if r["stack"] == stack) == count
    assert sum(r["macs"] for r in rows) == (3395584 if cnn else 294912) + 256*d
    if cnn:
        assert [r["shape"] for r in rows if r["layer"] == "Conv2d"] == [
            (16, 16, 16), (32, 8, 8), (64, 4, 4), (32, 8, 8), (16, 16, 16), (1, 32, 32)]
    for param, copy in zip(model.parameters(), replica.parameters(), strict=True):
        assert torch.equal(param, copy)
    x = torch.randint(2, (3, 1, 32, 32), generator=torch.Generator().manual_seed(1)).float()*2 - 1
    z = model.encode(x)
    y = model(x)
    assert z.shape == (len(x), d)
    assert y.shape == x.shape
    torch.testing.assert_close(y, model.decode(z))
    loss = (y - x).square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert model(x[:1]).shape == (1, 1, 32, 32)


@pytest.mark.parametrize("kind", [MLPAutoencoder, CNNAutoencoder])
def test_initialization_and_input_contract(kind):
    with pytest.raises(ValueError):
        kind(8)
    with model_init_rng(123):
        model = kind(16)
    # Replay the prescribed initialization with a separate local RNG scope.
    with model_init_rng(2026):
        model.initialize()
    with model_init_rng(2026):
        for stack in (model.encoder, model.decoder):
            layers = [m for m in stack if isinstance(m, (nn.Linear, nn.Conv2d))]
            for i, layer in enumerate(layers):
                expected = torch.empty_like(layer.weight)
                if i == len(layers) - 1:
                    nn.init.xavier_normal_(expected)
                else:
                    nn.init.kaiming_normal_(expected, nonlinearity="relu")
                assert torch.equal(layer.weight, expected)
                assert torch.count_nonzero(layer.bias) == 0
    with pytest.raises(ValueError):
        model(torch.zeros(2, 1, 16, 64))
    with pytest.raises(ValueError):
        model.decode(torch.zeros(2, 4))


def test_cnn_padding_and_upsampling():
    for mode in ("zeros", "circular"):
        model = CNNAutoencoder(16, padding_mode=mode)
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        assert all(m.padding_mode == mode and m.padding == (1, 1) for m in convs)
        up = [m for m in model.modules() if isinstance(m, nn.Upsample)]
        assert len(up) == 3 and all(m.scale_factor == 2 and m.mode == "nearest" for m in up)
        assert model(torch.ones(1, 1, 32, 32)).shape == (1, 1, 32, 32)
    with pytest.raises(ValueError):
        CNNAutoencoder(16, padding_mode="reflect")
