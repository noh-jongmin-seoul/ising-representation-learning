import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ising.data.splits import ALIGNED, digest, stratify

DATA = Path(__file__).resolve().parents[1] / "data"
REPORT = json.loads((DATA / "metadata/split_manifest.json").read_text())


def test_grouping_with_cross_temperature_duplicate():
    t = np.repeat(np.arange(51), 1000)
    patterns = list(range(len(t)))
    patterns[0:10] = [ALIGNED[0]] * 10
    patterns[10:15] = [ALIGNED[1]] * 5
    patterns[1000] = patterns[20]
    # Integer keys are synthetic, and only the repeated integer goes into the shuffle.
    train, val = stratify(patterns, t, 42)
    assert (20 in val) == (1000 in val)
    assert sum(val < 10) == 3 and sum((val >= 10) & (val < 15)) == 2
    assert np.all(np.bincount(t[val]) == 300)
    assert np.all(np.bincount(t[train]) == 700)
    with pytest.raises(ValueError):
        stratify(patterns, t[:-1], 42)


def test_manifest_consistency():
    assert REPORT["policy_sha256"] == digest(DATA / "metadata/split_policy.json")
    assert len(REPORT["strata"]) == 51
    assert all((r["train"], r["validation"]) == (700, 300) for r in REPORT["strata"])
    assert REPORT["overlap"]["train_validation"]["non_aligned"] == 0
    assert REPORT["overlap"]["train_validation"]["shared"] == 2


@pytest.mark.skipif(not (DATA / "splits/train.npy").exists(), reason="requires local prepared data")
def test_saved_data():
    for name, expected in REPORT["source_sha256"].items():
        assert digest(DATA / "raw" / name) == expected
    for name, item in REPORT["artifacts"].items():
        assert digest(DATA / name) == item["sha256"]
    train, val, test = [np.load(DATA / f"splits/{k}.npy") for k in ("train", "validation", "test")]
    np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(51000))
    np.testing.assert_array_equal(test, np.arange(51000))
    x = np.load(DATA / "raw/ising-32x32.npy", mmap_mode="r")
    t = np.load(DATA / "raw/ising-32x32-lbl.npy")[:, 1]
    for ids, n in ((train, 700), (val, 300)):
        assert np.all(np.unique(t[ids], return_counts=True)[1] == n)
    # Independent raw byte comparison, without the production packing routine.
    other = np.load(DATA / "raw/ising-test-32x32.npy", mmap_mode="r")
    groups = [Counter(arr[i].tobytes() for i in ids) for arr, ids in
              ((x, train), (x, val), (other, test))]
    for name, i, j in (("train_validation", 0, 1), ("train_test", 0, 2), ("validation_test", 1, 2)):
        left, right = groups[i], groups[j]
        common = set(left) & set(right)
        stats = REPORT["overlap"][name]
        assert len(common) == stats["shared"]
        assert sum(left[k] for k in common) == stats["left_rows"]
        assert sum(right[k] for k in common) == stats["right_rows"]
        if i == 0 and j == 1:
            assert common == {bytes(1024), bytes([1])*1024}
    spins = np.load(DATA / "processed/base_spins.npy", mmap_mode="r")
    features = np.load(DATA / "processed/base_observables.npy")
    assert spins.dtype == features.dtype == np.float32
    assert spins.shape == (51000, 1, 32, 32)
    for start in range(0, len(x), 1000):
        rows = slice(start, start + 1000)
        s = x[rows].astype(float)*2 - 1
        np.testing.assert_array_equal(spins[rows, 0], s)
        m = s.mean((1, 2))
        cols = [m, abs(m)]
        for r in [1, 2, 4, 8]:
            mismatch = (s[:, r:] != s[:, :-r]).sum((1, 2)) + (s[:, :, r:] != s[:, :, :-r]).sum((1, 2))
            cols.append(1 - mismatch / (32 * (32 - r)))
        np.testing.assert_allclose(features[rows], np.column_stack(cols), atol=1e-7)
