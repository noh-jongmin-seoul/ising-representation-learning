"""Rebuild aggregate EDA outputs without reading the provided Test source."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ising.data.eda import ROOT, load_train_source, summarize
from ising.data.splits import digest
from ising.utils.config import load_config
from ising.visualization.data_plots import overview, relationships


def main():
    t, x, _, train, val = load_train_source()
    report = summarize(t, x, train, val)
    cfg = load_config()
    report.update(spec_version=cfg["spec_version"], source="ising-32x32.npy",
                  split_manifest_sha256=digest(ROOT / cfg["split"]["manifest"]),
                  boundary=cfg["physics"]["boundary"], numpy=np.__version__)
    out = ROOT / "outputs"
    for folder in ("metrics", "figures"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    (out / "metrics/train_eda.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    for name, fig in [("train_temperature", overview(report)), ("train_relationships", relationships(x, report))]:
        fig.savefig(out / f"figures/{name}.png", dpi=150)
        plt.close(fig)
    print({k: v for k, v in report.items() if k != "by_temperature"})


if __name__ == "__main__":
    main()
