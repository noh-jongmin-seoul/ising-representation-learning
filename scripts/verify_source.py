"""Verify the release without extracting it or generating split indices."""
import hashlib
import json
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
    # Count groups globally, including repeats across temperature blocks.
    flat = x.reshape(len(x), -1)
    _, ids, counts = np.unique(np.packbits(flat, axis=1), axis=0,
                               return_inverse=True, return_counts=True)
    temperatures = np.unique(labels[:, 1])
    nominal = [i / 100 for i in range(100, 351, 5)]
    if len(temperatures) != 51 or not np.array_equal(labels[:, 0], labels[:, 1] > 2.269):
        raise ValueError("Unexpected temperature or phase labels")
    aligned = [np.all(flat == value, axis=1) for value in (0, 1)]
    rows = []
    for t, candidate in zip(temperatures, nominal, strict=True):
        mask = labels[:, 1] == t
        if mask.sum() != 1000:
            raise ValueError("Unexpected stratum size")
        zeros, ones = [int((mask & group).sum()) for group in aligned]
        # Nearest integer, ties up. Remaining slots can use global singletons.
        slots = 300 - sum((3 * n + 5) // 10 for n in (zeros, ones))
        singles = int((counts[ids[mask]] == 1).sum())
        rows.append(dict(stored=float(t), nominal=candidate, all_zero=zeros,
                         all_one=ones, singletons=singles, remaining_val_slots=slots))
    return {
        "phase_threshold_consistent": True,
        "truncation_hypothesis_matches_all": all(int(r["nominal"] * 100) / 100 == r["stored"] for r in rows),
        "temperature_exceptions": [r for r in rows if r["stored"] != r["nominal"]],
        "lowest_two_strata": rows[:2],
        "aligned_exception_feasible": all(0 <= r["remaining_val_slots"] <= r["singletons"] for r in rows),
        "minimum_singleton_slack": min(r["singletons"] - r["remaining_val_slots"] for r in rows),
    }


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
    (META / "dataset_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Member hashes verified. Published MD5 matches: {md5 == EXPECTED}")
    if md5 != EXPECTED or len(data) != 8991976:
        raise SystemExit("Release discrepancy: hold main experiments")


if __name__ == "__main__":
    main()
