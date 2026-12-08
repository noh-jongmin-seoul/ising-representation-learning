from pathlib import Path

import yaml

BASE_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "base.yaml"


def load_config(path: Path = BASE_CONFIG) -> dict:
    """Read the checkout's common settings without resolving pending decisions."""
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or config.get("spec_version") != "v1.1":
        raise ValueError("Expected a v1.1 research configuration")
    return config
