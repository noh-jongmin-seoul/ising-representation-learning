"""Run one Ising AE condition using configs/base.yaml and explicit run parameters."""
import argparse
from pathlib import Path

from ising.training.runner import run_experiment
from ising.utils.config import load_config


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("integration", "pilot", "lr_search", "main"),
                        default="integration")
    parser.add_argument("--architecture", choices=cfg["model"]["architectures"], required=True)
    parser.add_argument("--latent-dim", type=int, choices=cfg["model"]["latent_dims"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=cfg["training"]["epochs"])
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default=cfg["device"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sample-limit", type=int)
    parser.add_argument("--batch-size", type=int, help="Override batch size for pilot or integration")
    parser.add_argument("--probe", action="store_true", help="Fit on Train and score Validation")
    result = run_experiment(**vars(parser.parse_args()))
    print(f"Completed {len(result['history'])} epochs. Best epoch {result['best_epoch']}.")


if __name__ == "__main__":
    main()
