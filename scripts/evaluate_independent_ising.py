"""Audit new simulation data and evaluate frozen Ridge probes without refitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ising.data.dataset import ROOT
from ising.data.eda import load_train_source
from ising.data.splits import digest
from ising.evaluation.supplementary import features, predict
from ising.models import CNNAutoencoder, MLPAutoencoder
from ising.physics.observables import DISTANCES, observables, to_spins
from ising.training.checkpoint import save_atomic
from ising.utils.config import load_config

from evaluate import save_array
from evaluate_matched_magnetization import score_grouped
from run_supplementary_probe import CONFIG, fit_manifest, latent, now, read_inputs

TEMPERATURES = (1.50, 1.90, 2.10, 2.20, 2.27, 2.35, 2.50, 3.00, 3.50)
CHAINS = 384
OUT = ROOT / "outputs/independent_ising"
GRIDS = ROOT / "data/processed/independent_ising.npy"
HEADING = "## 독립 확인 평가 · 동일 절대자화 Ridge"


def protocol_hash():
    text = (ROOT / "docs/experiment_protocol.md").read_text().split(HEADING, 1)[1]
    return hashlib.sha256(text.split("\n## ", 1)[0].strip().encode()).hexdigest()


def comparison(first, second):
    gap = np.abs(first.mean(axis=0) - second.mean(axis=0))
    se = np.sqrt(first.var(0, ddof=1)/len(first) + second.var(0, ddof=1)/len(second))
    threshold = np.maximum(.05, 4 * se)
    return dict(gap=gap.tolist(), limit=threshold.tolist(), passed=bool(np.all(gap <= threshold)))


def prepare(path):
    snapshots = np.fromfile(path, dtype=np.uint8)
    snapshots = snapshots.reshape(len(TEMPERATURES), CHAINS, 2, 32, 32)
    m, _, corr = observables(snapshots, boundary="open")
    summary = np.stack((np.abs(m), corr[..., 0]), axis=-1).astype(float)
    diagnostics = []
    for t, stats in zip(TEMPERATURES, summary, strict=True):
        diagnostics.append(dict(temperature=t,
                                late_vs_final=comparison(stats[:, 0], stats[:, 1]),
                                starting_states=comparison(stats[::2, 1], stats[1::2, 1]),
                                final_mean=stats[:, 1].mean(0).tolist()))
    final = snapshots[:, :, 1].reshape(-1, 32, 32)
    save_array(GRIDS, final)
    save_atomic(OUT / "generation.json", dict(
        protocol_sha256=protocol_hash(), generator_sha256=digest(ROOT / "scripts/ising_heat_bath.c"),
        raw_sha256=digest(path), grids_sha256=digest(GRIDS), rows=len(final),
        master_seed=20261209204751, sweep_count=1024, diagnostic_sweep=768, wolff_interval=8,
        chains_per_temperature=CHAINS, temperatures=list(TEMPERATURES), diagnostics=diagnostics,
        passed=all(d[key]["passed"] for d in diagnostics for key in ("late_vs_final", "starting_states")),
    ))


def fingerprints(spins):
    packed = np.packbits(spins.reshape(-1, 1024), axis=1)
    return packed.view(np.dtype("V128")).ravel()


@torch.inference_mode()
def encode(model, spins):
    return np.concatenate([model.encode(batch).numpy() for batch in spins.split(256)])


def score():
    generation = json.loads((OUT / "generation.json").read_text())
    if (not generation["passed"] or generation["grids_sha256"] != digest(GRIDS)
            or generation["protocol_sha256"] != protocol_hash()):
        raise ValueError("Independent data failed its frozen generation checks")
    cfg = yaml.safe_load(CONFIG.read_text())
    base = load_config()
    runs = read_inputs(cfg)
    probes = ROOT / cfg["output_root"]
    selection = probes / "selection.json"
    if fit_manifest(cfg, runs, probes) != json.loads(selection.read_text()):
        raise ValueError("Frozen Ridge selection mismatch")
    manifest_file = ROOT / cfg["checkpoint_manifest"]
    checkpoints = {row["run_id"]: row for row in json.loads(manifest_file.read_text())["runs"]}

    _, train_obs, source, _, validation = load_train_source()
    val_positions = np.linspace(0, len(validation)-1, 64, dtype=int)
    val_m = train_obs[validation[val_positions], 0].astype(float)
    val_spins = torch.from_numpy(source[validation[val_positions]].copy())
    cpu_checks = []
    models = {}
    for (arch, dim, seed), run in runs.items():
        model = (CNNAutoencoder(dim, padding_mode=base["model"]["cnn_padding"])
                 if arch == "cnn" else MLPAutoencoder(dim))
        checkpoint = torch.load(ROOT / checkpoints[run["run_id"]]["checkpoint"],
                                map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        probe = torch.load(probes / "models" / f"ridge_controlled_{arch}_d{dim}_s{seed}.pt",
                           map_location="cpu", weights_only=True)
        computed = encode(model, val_spins)
        stored = latent(cfg, run, "validation")[val_positions]
        np.testing.assert_allclose(computed, stored, atol=1e-4, rtol=1e-4)
        actual = predict("ridge", probe, features(val_m, computed, "controlled"), cfg["nonlinear"])
        expected = predict("ridge", probe, features(val_m, stored, "controlled"), cfg["nonlinear"])
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        cpu_checks.append(dict(architecture=arch, dimension=dim, seed=seed,
                               max_prediction_difference=float(np.abs(actual-expected).max())))
        models[arch, dim, seed] = model, probe

    access = OUT / "test_access.json"
    provenance = dict(generation_sha256=digest(OUT / "generation.json"),
                      checkpoint_manifest_sha256=digest(manifest_file),
                      selection_sha256=digest(selection), evaluator_sha256=digest(Path(__file__)))
    if access.exists():
        if any(json.loads(access.read_text()).get(k) != v for k, v in provenance.items()):
            raise ValueError("Independent evaluation was already opened with different inputs")
    else:
        save_atomic(access, dict(timestamp=now(), **provenance))

    grids = np.load(GRIDS, allow_pickle=False)
    m, _, y = observables(grids, boundary="open")
    m, y = m.astype(float), y.astype(float)
    grid_keys = fingerprints(grids)
    overlaps = {}
    for name in ("ising-32x32.npy", "ising-test-32x32.npy"):
        original = np.load(ROOT / "data/raw" / name, mmap_mode="r", allow_pickle=False)
        overlaps[name] = int(np.isin(grid_keys, fingerprints(original)).sum())
    spin_tensors = torch.from_numpy(to_spins(grids)[:, None])
    results, scores = [], {}
    counts = None
    for (arch, dim, seed), (model, probe) in models.items():
        z = encode(model, spin_tensors)
        prediction = predict("ridge", probe, features(m, z, "controlled"), cfg["nonlinear"])
        counts = score_grouped(y, {"ridge": prediction}, m)
        metrics = counts.pop("scores")["ridge"]
        scores[arch, dim, seed] = metrics["mean_score"]
        results.append(dict(architecture=arch, dimension=dim, seed=seed, **metrics))
    seeds = cfg["ae_conditions"]["seeds"]
    dims = cfg["ae_conditions"]["latent_dims"]
    summary = {str(d): {a: [scores[a, d, s] for s in seeds] for a in ("mlp", "cnn")} for d in dims}
    per_seed = [[scores["cnn", d, s]-scores["mlp", d, s] for d in dims] for s in seeds]
    paired = np.array(per_seed).mean(axis=1)
    cnn_mean = np.mean([scores["cnn", d, s] for d in dims for s in seeds])
    decision = "mixed"
    if np.all(paired < 0):
        decision = "against"
    elif np.all(paired > 0) and cnn_mean > 0:
        decision = "supports"
    save_atomic(OUT / "results.json", dict(**provenance, group_stats=counts, overlaps=overlaps,
                unique_grids=len(np.unique(grid_keys)), validation_cpu_checks=cpu_checks,
                distances=list(DISTANCES), seeds=seeds, runs=results, summary=summary,
                paired_by_seed=paired.tolist(), mean_difference=float(paired.mean()), decision=decision))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score"))
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        if args.raw is None:
            parser.error("prepare requires --raw")
        prepare(args.raw)
    else:
        score()


if __name__ == "__main__":
    main()
