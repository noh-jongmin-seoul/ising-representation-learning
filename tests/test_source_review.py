import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from ising.physics.observables import DISTANCES
from ising.utils.config import load_config
from scripts.verify_source import verify_members

ROOT = Path(__file__).resolve().parents[1]


def test_member_verification(tmp_path):
    path = tmp_path / "source.tar.gz"
    raw = tmp_path / "sample.npy"
    raw.write_bytes(b"abc")
    expected = {raw.name: {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}}
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(raw.name)
        info.size = 3
        archive.addfile(info, io.BytesIO(b"abc"))
    assert verify_members(path, expected)[raw.name] == expected[raw.name]["sha256"]
    with pytest.raises(ValueError, match="Unexpected"):
        verify_members(path, {})
    with pytest.raises(ValueError, match="Missing"):
        verify_members(path, {**expected, "missing.npy": {}})
    raw.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_members(path, expected)


def test_policy_and_evidence():
    config = load_config()
    policy = json.loads((ROOT / config["split"]["policy"]).read_text())
    manifest = json.loads((ROOT / "data/metadata/dataset_manifest.json").read_text())
    assert config["physics"]["boundary"] == policy["boundary"] == "open"
    assert config["model"]["cnn_padding"] == policy["cnn_padding"] == "zeros"
    assert tuple(config["physics"]["distances"]) == DISTANCES
    assert config["split"]["seed"] == policy["seed"] == 42
    assert policy["train_per_stratum"] * 51 == 35700
    assert policy["validation_per_stratum"] * 51 == 15300
    assert policy["test"]["retain_all"] and policy["test"]["rows"] == 51000
    review = manifest["train_review"]
    low, second = review["lowest_two_strata"]
    assert low["all_zero"] > 300 and second["all_one"] > 300
    assert low["all_zero"] + low["all_one"] == 703
    assert review["aligned_exception_feasible"] and review["minimum_singleton_slack"] == 32
    assert review["truncation_hypothesis_matches_all"]
    assert len(manifest["verified_member_and_local_sha256"]) == 4
    assert manifest["md5_matches"] == (manifest["observed_md5"] == manifest["published_md5"])
    if not manifest["md5_matches"]:
        assert policy["main_experiment_hold"]
