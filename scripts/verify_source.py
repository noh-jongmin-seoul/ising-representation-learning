"""Verify the release without extracting it or generating split indices."""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
META = ROOT / "data/metadata"
ASSET = "ising-32x32-npy.tar.gz"
URL = "https://github.com/quantumdata/data/releases/download/v0.1-ising-npy/" + ASSET
EXPECTED = "3032be59ab009080b69117ff5bece567"


def verify_members(path, expected):
    hashes = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name
            if not member.isfile() or name not in expected or name in hashes:
                raise ValueError(f"Unexpected archive member: {name}")
            if member.size != expected[name]["bytes"]:
                raise ValueError(f"Size mismatch: {name}")
            with archive.extractfile(member) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            with (path.parent / name).open("rb") as stream:
                local = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != local or local != expected[name]["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {name}")
            hashes[name] = digest
    if hashes.keys() != expected.keys():
        raise ValueError("Missing archive members")
    return hashes


def review_train(x, labels):
    temperatures = np.unique(labels[:, 1])
    nominal = [i / 100 for i in range(100, 351, 5)]
    if len(temperatures) != 51 or not np.array_equal(labels[:, 0], labels[:, 1] > 2.269):
        raise ValueError("Unexpected temperature or phase labels")
    if len(x) != len(labels) or not np.all(np.unique(labels[:, 1], return_counts=True)[1] == 1000):
        raise ValueError("Unexpected stratum size")
    return {
        "phase_threshold_consistent": True,
        "truncation_hypothesis_matches_all": all(
            int(candidate * 100) / 100 == stored
            for candidate, stored in zip(nominal, temperatures, strict=True)
        ),
    }


def check_release(report, baseline, split):
    hashes = report["verified_member_and_local_sha256"]
    if (len(hashes) != 4 or hashes != baseline["verified_member_and_local_sha256"]
            or hashes != split["source_sha256"]):
        raise ValueError("Source SHA-256 differs from fixed dataset or split")
    if any(report[key] != baseline[key] for key in ("archive_sha256", "archive_bytes")):
        raise ValueError("Unreviewed release archive")
    if not report["md5_matches"]:
        print("Warning: ISS-001 published MD5 mismatch; four source SHA-256 values verified.",
              file=sys.stderr)


def main():
    audit = json.loads((META / "dataset_audit.json").read_text())
    files = {k: v for dataset in audit["datasets"].values() for k, v in dataset["files"].items()}
    path = RAW / ASSET
    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    report = {
        "source_documentation": audit["source_documentation"],
        "verification_download": {"url": URL, "date": "2026-12-09", "release_bytes": 8991976},
        "original_download_history": None,
        "archive_bytes": len(data), "published_md5": EXPECTED, "observed_md5": md5,
        "md5_matches": md5 == EXPECTED, "archive_sha256": hashlib.sha256(data).hexdigest(),
        "verified_member_and_local_sha256": verify_members(path, files),
        "train_review": review_train(np.load(RAW / "ising-32x32.npy"),
                                     np.load(RAW / "ising-32x32-lbl.npy")),
        "spin_conversion": "2 * x.astype(np.float32) - 1",
        "license": None, "generation_boundary": None, "chain_ids": None,
        "test_access": "Archive member and local file hashes only. No Test observables or scores.",
    }
    baseline = json.loads((META / "dataset_manifest.json").read_text())
    split = json.loads((META / "split_manifest.json").read_text())
    check_release(report, baseline, split)
    if any(baseline["train_review"][k] != v for k, v in report["train_review"].items()):
        raise ValueError("Train review differs from recorded results")
    print(f"Member hashes verified. Published MD5 matches: {md5 == EXPECTED}")


if __name__ == "__main__":
    main()
