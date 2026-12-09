"""Train-only fitting for the exploratory Ridge and nonlinear probes."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from ising.utils.reproducibility import loader_rng, model_init_rng


def features(m, z, kind):
    u = np.abs(m)
    controls = np.column_stack((u, u ** 2))
    if kind == "magnetization":
        return controls
    if kind == "latent":
        return z
    if kind == "controlled":
        return np.column_stack((controls, z))
    raise ValueError(f"Unknown feature set: {kind}")


def standardize(train, validation):
    mean = train.mean(axis=0, dtype=np.float64)
    scale = train.std(axis=0, dtype=np.float64)
    scale[np.ptp(train, axis=0) == 0] = 0
    return transform(train, mean, scale), transform(validation, mean, scale), mean, scale


def transform(x, mean, scale):
    return np.divide(x - mean, scale, out=np.zeros(x.shape, dtype=np.float64), where=scale > 0)


def ridge_candidates(x, y, validation, target, alphas):
    center = x.mean(axis=0)
    intercept = y.mean(axis=0)
    u, s, vt = np.linalg.svd(x - center, full_matrices=False)
    projected = u.T @ (y - intercept)
    history = []
    best = None
    for alpha in sorted(alphas):
        beta = vt.T @ ((s / (s*s + len(x) * alpha))[:, None] * projected)
        bias = intercept - center @ beta
        pred = validation @ beta + bias
        mse = float(np.mean((pred - target)**2))
        if not np.isfinite(mse):
            raise FloatingPointError("Nonfinite Ridge loss")
        history.append(dict(alpha=alpha, validation_mse=mse))
        if best is None or mse < best[0]:
            best = (mse, alpha, beta, bias)
    _, alpha, beta, bias = best
    return dict(weight=torch.from_numpy(beta), bias=torch.from_numpy(bias)), dict(alpha=alpha), history


def nonlinear(width, inputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, 4))


def nonlinear_fit(x, y, validation, target, seed, cfg):
    tx, ty, vx, vy = (torch.as_tensor(a, dtype=torch.float32) for a in (x, y, validation, target))
    with model_init_rng(seed):
        model = nonlinear(cfg["hidden_width"], x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    rng = loader_rng(seed)
    history = []
    best = None
    for epoch in range(1, cfg["epochs"]+1):
        model.train()
        total = 0.
        for part in torch.randperm(len(tx), generator=rng).split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(tx[part]) - ty[part]).square().mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(part)
        model.eval()
        with torch.inference_mode():
            score = float((model(vx) - vy).square().mean())
        if not np.isfinite([score, total]).all():
            raise FloatingPointError("Nonfinite nonlinear probe loss")
        history.append(dict(epoch=epoch, train_mse=total / len(tx), validation_mse=score))
        if best is None or score < best[0]:
            best = (score, epoch, deepcopy(model.state_dict()))
    return best[2], dict(epoch=best[1]), history


def predict(family, state, x, cfg):
    x = transform(x, state["mean"].numpy(), state["scale"].numpy())
    if family == "ridge":
        return x @ state["model"]["weight"].numpy() + state["model"]["bias"].numpy()
    model = nonlinear(cfg["hidden_width"], x.shape[1])
    model.load_state_dict(state["model"])
    model.eval()
    with torch.inference_mode():
        return model(torch.as_tensor(x, dtype=torch.float32)).numpy().astype(np.float64)
