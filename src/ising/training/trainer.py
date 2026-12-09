"""Reconstruction training with independent run directories and epoch-level recovery."""
from copy import deepcopy
import json
import math
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import mse_loss

from .checkpoint import capture_rng, restore_rng, save_atomic


def _environment(device):
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                         capture_output=True, text=True, check=False)
    return dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                os=platform.platform(), device=str(device), git_commit=git.stdout.strip() or None,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


class AutoencoderTrainer:
    """Train one model per instance. The runner supplies the run's data and model metadata."""

    def __init__(self, model, *, lr, device):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, betas=(0.9, 0.999),
                                          eps=1e-8, weight_decay=0)
        self.lr = lr

    def _epoch(self, loader, *, training):
        self.model.train(training)
        total, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for batch in loader:
                x = batch.to(self.device)
                prediction = self.model(x)
                if prediction.shape != x.shape:
                    raise ValueError("Reconstruction shape must match the input")
                loss = mse_loss(prediction, x)
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError("Non-finite reconstruction MSE")
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()
                total += value * len(x)
                count += len(x)
                if self.device.type == "mps":
                    self._mps_peak_bytes = max(self._mps_peak_bytes, torch.mps.driver_allocated_memory())
        if not count:
            raise ValueError("Empty data loader")
        return total / count

    def load_best(self):
        best = torch.load(self.checkpoints / "best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(best["model"])
        self.model.eval()
        return best["epoch"]

    def fit(self, train_loader, validation_loader, *, epochs, output_dir, stage, run_id,
            run_config, resume=False):
        """Run through the requested total epoch, resuming only from a completed epoch."""
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError("Expected positive epoch count")
        if any(not name or name in (".", "..") or Path(name).name != name for name in (stage, run_id)):
            raise ValueError("Stage and run ID must be individual directory names")
        loaders = (train_loader, validation_loader)
        for role, loader in zip(("train", "validation"), loaders, strict=True):
            split = getattr(loader.dataset, "split", None)
            if isinstance(split, str) and split != role:
                raise ValueError(f"Expected {role} loader, got {split}")
        if any(loader.drop_last for loader in loaders) or train_loader.generator is None:
            raise ValueError("Include partial batches and provide a training generator")
        self.checkpoints = Path(output_dir) / "checkpoints" / stage / run_id
        logs = Path(output_dir) / "logs" / stage / run_id
        last_path = self.checkpoints / "last.pt"
        adam = self.optimizer.defaults
        config = dict(stage=stage, run_id=run_id, model=type(self.model).__name__,
                      optimizer=dict(name="adam", betas=list(adam["betas"]), eps=adam["eps"],
                                     weight_decay=adam["weight_decay"]),
                      loss="mse", samplers=[type(loader.sampler).__name__ for loader in loaders],
                      architecture=str(self.model), lr=self.lr, dtype=str(next(self.model.parameters()).dtype),
                      device=str(self.device), batch_sizes=[loader.batch_size for loader in loaders],
                      samples=[len(loader.dataset) for loader in loaders],
                      generators=[loader.generator is not None for loader in loaders],
                      run_config=json.loads(json.dumps(run_config, allow_nan=False)))
        history = []
        best = None
        if resume:
            state = torch.load(last_path, map_location="cpu", weights_only=True)
            if state["config"] != config or epochs < state["epoch"]:
                raise ValueError("Resume configuration or target epoch mismatch")
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            restore_rng(state["rng"], loaders)
            history, best = state["history"], state["best"]
            # last.pt is authoritative if a previous interruption left derived files stale.
            save_atomic(self.checkpoints / "best.pt", best)
            logs.mkdir(parents=True, exist_ok=True)
            self._write_logs(logs, history, best, config, epochs)
        else:
            if logs.exists() or self.checkpoints.exists():
                raise FileExistsError("Run exists. Resume it or use a new run ID.")
            self.checkpoints.mkdir(parents=True)
            logs.mkdir(parents=True)
            save_atomic(logs / "environment.json", _environment(self.device))
            save_atomic(logs / "config.json", dict(config, epochs=epochs))

        for epoch in range(len(history) + 1, epochs + 1):
            start = perf_counter()
            self._mps_peak_bytes = 0
            train_mse = self._epoch(train_loader, training=True)
            validation_mse = self._epoch(validation_loader, training=False)
            history.append(dict(epoch=epoch, train_mse=train_mse, validation_mse=validation_mse,
                                seconds=perf_counter() - start))
            if self.device.type == "mps":
                history[-1]["mps_driver_peak_sampled_bytes"] = self._mps_peak_bytes
            improved = best is None or validation_mse < best["validation_mse"]
            if improved:
                best = dict(epoch=epoch, validation_mse=validation_mse,
                            model=deepcopy(self.model.state_dict()))
            save_atomic(last_path, dict(epoch=epoch, config=config, history=history, best=best,
                                        model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                                        rng=capture_rng(self.device, loaders)))
            if improved:
                save_atomic(self.checkpoints / "best.pt", best)
            self._write_logs(logs, history, best, config, epochs)
        return history

    @staticmethod
    def _write_logs(logs, history, best, config, epochs):
        save_atomic(logs / "config.json", dict(config, epochs=epochs))
        save_atomic(logs / "history.json", history)
        save_atomic(logs / "summary.json", dict(completed_epochs=len(history),
                    best_epoch=best["epoch"], best_validation_mse=best["validation_mse"],
                    training_validation_seconds=sum(row["seconds"] for row in history)))
