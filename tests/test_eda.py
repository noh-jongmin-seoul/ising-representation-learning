import json

import numpy as np
import pytest

from ising.data.eda import ROOT, load_train_source, summarize
from ising.data.splits import digest


def test_plot_labels():
    import matplotlib
    matplotlib.use("Agg")
    from ising.visualization.data_plots import overview, relationships, snapshots, plt

    report = json.loads((ROOT / "outputs/metrics/train_eda.json").read_text())
    t = np.array([1., 2., 2.25, 2.29, 3.5])
    figures = [snapshots(t, np.ones((5, 1, 32, 32)), np.arange(5)),
               overview(report), relationships(np.zeros((5, 6)), report)]
    try:
        for fig in figures:
            for ax in fig.axes:
                assert ax.axison and ax.get_ylabel().strip()
                if ax.get_label() != "<colorbar>":
                    assert ax.get_xlabel().strip()
    finally:
        for fig in figures:
            plt.close(fig)


def test_summary_respects_strata_and_split():
    t = np.repeat(np.arange(51), 1000)
    group = np.tile(np.arange(1000), 51)
    train, val = np.flatnonzero(group < 700), np.flatnonzero(group >= 700)
    y = (group - 500) / 1000
    x = np.column_stack([y, abs(y), abs(y) + t, -abs(y), y, -y])
    r = summarize(t, x, train, val)
    assert r["by_temperature"][0]["train"]["n"] == 700
    assert r["by_temperature"][0]["validation"]["n"] == 300
    assert r["mean_absolute_split_gap"][0] == pytest.approx(.5)
    assert r["within_temperature_centered_pearson"][:2] == pytest.approx([1, -1])
    assert r["pearson_abs_m_vs_C"][0] < .1
    with pytest.raises(ValueError, match="split"):
        summarize(t, x, train[1:], val)


@pytest.mark.skipif(not (ROOT / "data/processed/base_spins.npy").exists(), reason="local EDA inputs")
def test_saved_eda_matches_train_audit():
    t, x, _, train, val = load_train_source()
    report = json.loads((ROOT / "outputs/metrics/train_eda.json").read_text())
    assert report["split_manifest_sha256"] == digest(ROOT / "data/metadata/split_manifest.json")
    audit = json.loads((ROOT / "data/metadata/dataset_audit.json").read_text())
    rows = report["by_temperature"]
    assert len(rows) == 51
    for r, a in zip(rows, audit["datasets"]["base"]["by_temperature"], strict=True):
        assert r["temperature"] == a["stored_temperature"]
        expected = [a["magnetization_mean"], a["absolute_magnetization_mean"],
                    *[a["open_correlation_mean"][str(i)] for i in (1, 2, 4, 8)]]
        np.testing.assert_allclose(r["source"]["mean"], expected, atol=1e-7)
        for name, ids in [("train", train), ("validation", val)]:
            block = x[ids[t[ids] == r["temperature"]]]
            np.testing.assert_allclose(r[name]["mean"], block.mean(0))
            np.testing.assert_allclose(r[name]["median"], np.median(block, axis=0))
