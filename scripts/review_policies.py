"""Train-source diagnostics only. Persist no row indices or Test measurements."""
import json
from pathlib import Path

import numpy as np

from ising.data.splits import counts, digest, keys, overlap, stratify
from ising.physics.observables import observables, to_spins

DATA = Path(__file__).resolve().parents[1] / "data"


def load_train():
    expected = json.loads((DATA / "metadata/dataset_manifest.json").read_text())
    paths = [DATA / "raw" / name for name in ("ising-32x32.npy", "ising-32x32-lbl.npy")]
    for p in paths:
        if digest(p) != expected["verified_member_and_local_sha256"][p.name]:
            raise ValueError(f"Changed source: {p.name}")
    return np.load(paths[0], mmap_mode="r"), np.load(paths[1])[:, 1]


def diagnostics(x, t):
    m, absolute, corr = observables(x, boundary="open")
    strata = np.unique(t)
    probes = []
    for temp in (1.5, 2.25, 2.29, 3.0, 3.5):
        mask = t == temp
        s = to_spins(x[mask])
        seam = (np.mean(s[:, 0] * s[:, -1]) + np.mean(s[:, :, 0] * s[:, :, -1])) / 2
        distant = (np.mean(s[:, 0] * s[:, 16]) + np.mean(s[:, :, 0] * s[:, :, 16])) / 2
        mag = m[mask]
        probes.append(dict(temperature=temp, seam=float(seam), nearest=float(corr[mask, 0].mean()),
                           distance16=float(distant), file_lag1_m=float(np.corrcoef(mag[:-1], mag[1:])[0, 1])))
    report = dict(seed=42, numpy=np.__version__, train_only=True, boundary_probes=probes)
    patterns = keys(x)
    for name, grouped in (("A_random", False), ("B_grouped", True)):
        train, val = stratify(patterns, t, 42, grouped=grouped)
        result = overlap(counts(patterns, train), counts(patterns, val))
        low = strata[strata <= 1.5]
        for label, values in (("abs_m", absolute), ("m", m), ("C1", corr[:, 0]),
                              ("aligned_fraction", absolute == 1)):
            gaps = [abs(float(values[train][t[train] == z].mean()) -
                        float(values[val][t[val] == z].mean())) for z in low]
            result["low_mean_absolute_gap_" + label] = float(np.mean(gaps))
        report[name] = result
    return report


if __name__ == "__main__":
    result = diagnostics(*load_train())
    (DATA / "metadata/policy_review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
