"""Build source-local indices and Train-source features; never score Test."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ising.data.splits import counts, digest, keys, overlap, stratify
from ising.physics.observables import DISTANCES, observables, to_spins
from ising.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def prepare():
    cfg = load_config()
    policy_path = ROOT / cfg["split"]["policy"]
    policy = json.loads(policy_path.read_text())
    source = json.loads((DATA / "metadata/dataset_manifest.json").read_text())
    hashes = source["verified_member_and_local_sha256"]
    audit = json.loads((DATA / "metadata/dataset_audit.json").read_text())
    expected = {k: v["sha256"] for d in audit["datasets"].values() for k, v in d["files"].items()}
    if len(hashes) != 4 or hashes != expected or any(
            digest(DATA / "raw" / k) != v for k, v in hashes.items()):
        raise ValueError("Source fingerprints changed")
    seed = cfg["split"]["seed"]
    if not (seed == policy["seed"] == 42 and cfg["split"]["train_fraction"] == 0.7
            and policy["train_per_stratum"] == 700 and policy["validation_per_stratum"] == 300
            and policy["test"]["retain_all"] and policy["test"]["rows"] == 51000
            and policy["exceptions"] == ["all_zero", "all_one"]
            and cfg["physics"]["boundary"] == policy["boundary"] == "open"
            and tuple(cfg["physics"]["distances"]) == DISTANCES):
        raise ValueError("Review split policy and physics settings")
    base, test = policy["source"], policy["test"]["source"]
    if (base, test) != ("ising-32x32.npy", "ising-test-32x32.npy"):
        raise ValueError("Unexpected source roles")
    x = np.load(DATA / "raw" / base, mmap_mode="r")
    t = np.load(DATA / "raw" / base.replace(".npy", "-lbl.npy"))[:, 1]
    patterns = keys(x)
    train, val = stratify(patterns, t, seed)
    test_keys = keys(np.load(DATA / "raw" / test, mmap_mode="r"))
    if len(test_keys) != 51000 or not np.array_equal(np.sort(np.r_[train, val]), np.arange(51000)):
        raise ValueError("Incomplete partition")
    indices = {"train": train, "validation": val, "test": np.arange(len(test_keys))}
    groups = {k: counts(test_keys if k == "test" else patterns, idx) for k, idx in indices.items()}
    pairs = {a + "_" + b: overlap(groups[a], groups[b]) for a, b in
             (("train", "validation"), ("train", "test"), ("validation", "test"))}
    if pairs["train_validation"]["non_aligned"]:
        raise ValueError("Unexpected Train/Validation overlap")
    report = dict(spec_version=cfg["spec_version"], seed=seed, numpy=np.__version__,
                  rng="PCG64", policy_sha256=digest(policy_path), source_sha256=hashes,
                  stratification="stored_temperature", boundary="open", distances=list(DISTANCES),
                  algorithm="v1.1-B: zero then one by ascending temperature, shuffled sorted duplicate keys, then shuffled singletons per ascending temperature. Sorted zero-based source rows.",
                  test_access="2026-12-09: source hashes, row count, exact overlaps and full indices only",
                  artifacts={}, splits={}, overlap=pairs)
    for k, idx in indices.items():
        name = test if k == "test" else base
        report["splits"][k] = dict(source=name, labels=name.replace(".npy", "-lbl.npy"),
            rows=len(idx), unique=len(groups[k]), duplicate_excess=len(idx)-len(groups[k]),
            repeated_rows=sum(n for n in groups[k].values() if n > 1),
            index=f"splits/{k}.npy")
    report["strata"] = [{"stored": float(z), "train": int((t[train] == z).sum()),
                         "validation": int((t[val] == z).sum())} for z in np.unique(t)]
    with TemporaryDirectory(dir=DATA / "processed") as tmp:
        stage = Path(tmp)
        for k, idx in indices.items():
            np.save(stage / f"{k}.npy", idx.astype("<i8"))
        # Keep original base order so the same source indices address all arrays.
        spins = np.lib.format.open_memmap(stage / "base_spins.npy", "w+", np.float32,
                                         (len(x), 1, 32, 32))
        features = np.empty((len(x), 6), dtype=np.float32)
        for start in range(0, len(x), 1000):
            rows = slice(start, start + 1000)
            spins[rows, 0] = to_spins(x[rows])
            m, a, c = observables(x[rows], boundary="open")
            features[rows] = np.column_stack((m, a, c))
        del spins
        np.save(stage / "base_observables.npy", features)
        report["base_columns"] = ["m", "abs_m", "C1", "C2", "C4", "C8"]
        for p in sorted(stage.glob("*.npy")):
            folder = "splits" if p.stem in indices else "processed"
            arr = np.load(p, mmap_mode="r")
            report["artifacts"][f"{folder}/{p.name}"] = dict(sha256=digest(p),
                                                             shape=list(arr.shape), dtype=str(arr.dtype))
        manifest = ROOT / cfg["split"]["manifest"]
        if manifest.exists() and json.loads(manifest.read_text()) != report:
            raise ValueError("Existing manifest differs; preserve prior run")
        for rel, item in report["artifacts"].items():
            if (DATA / rel).exists() and digest(DATA / rel) != item["sha256"]:
                raise ValueError(f"Existing artifact differs: {rel}")
        for rel in report["artifacts"]:
            if not (DATA / rel).exists():
                (stage / Path(rel).name).rename(DATA / rel)
        if not manifest.exists():
            manifest.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    result = prepare()
    print(result["splits"], result["overlap"])
