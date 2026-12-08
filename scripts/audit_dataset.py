"""Inspect local Ising arrays without modifying originals or creating splits."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inspect(stem, observables=False):
    path = ROOT / 'data/raw' / f'{stem}.npy'
    label_path = path.with_name(f'{stem}-lbl.npy')
    x = np.load(path, mmap_mode='r', allow_pickle=False)
    labels = np.load(label_path, allow_pickle=False)
    assert x.shape == (51000, 32, 32)
    assert labels.shape == (len(x), 2)
    assert np.isfinite(x).all() and np.isfinite(labels).all()
    assert np.isin(x, [0, 1]).all()
    assert np.isin(labels[:, 0], [0, 1]).all()
    # Exact packed bit strings, rather than probabilistic hashes, identify duplicates.
    keys = [row.tobytes() for row in np.packbits(x.reshape(len(x), -1), axis=1)]
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    temperatures = np.unique(labels[:, 1])
    by_temperature = []
    for t in temperatures:
        ids = np.flatnonzero(labels[:, 1] == t)
        nominal = round(1 + 0.05 * round((float(t) - 1) / 0.05), 2)
        row = {
            'stored_temperature': float(t),
            'nearest_nominal_temperature_candidate': nominal,
            'temperature_difference': round(float(t) - nominal, 8),
            'count': len(ids),
            'phases': np.unique(labels[ids, 0]).tolist(),
            'first_index': int(ids[0]), 'last_index': int(ids[-1]),
            'contiguous_block': bool(np.all(np.diff(ids) == 1)),
            'unique_configurations': len({keys[i] for i in ids}),
        }
        if observables:
            s = 2 * x[ids].astype(np.float64) - 1
            m = s.mean(axis=(1, 2))
            row['magnetization_mean'] = float(m.mean())
            row['absolute_magnetization_mean'] = float(np.abs(m).mean())
            row['magnetization_std'] = float(m.std())
            row['fully_aligned_count'] = int((np.abs(m) == 1).sum())
            row['open_correlation_mean'] = {
                str(r): float(((s[:, :-r, :] * s[:, r:, :]).sum(axis=(1, 2))
                               + (s[:, :, :-r] * s[:, :, r:]).sum(axis=(1, 2))).mean()
                              / (2 * 32 * (32 - r)))
                for r in (1, 2, 4, 8)
            }
        by_temperature.append(row)
    files = {p.name: {'bytes': p.stat().st_size, 'sha256': checksum(p)}
             for p in (path, label_path)}
    summary = {
        'files': files, 'snapshot_shape': list(x.shape), 'snapshot_dtype': str(x.dtype),
        'label_shape': list(labels.shape), 'label_dtype': str(labels.dtype),
        'spin_values': [0, 1], 'finite': True,
        'unique_configurations': len(counts),
        'duplicate_excess_samples': len(x) - len(counts),
        'samples_in_repeated_groups': sum(n for n in counts.values() if n > 1),
        'largest_duplicate_group': max(counts.values()),
        'adjacent_identical_pairs': sum(a == b for a, b in zip(keys, keys[1:])),
        'by_temperature': by_temperature,
    }
    return summary, counts, keys, labels


def main():
    base, a, ak, al = inspect('ising-32x32', observables=True)
    test, b, bk, bl = inspect('ising-test-32x32')
    common = a.keys() & b.keys()
    temperature_sets = {}
    for key, label in zip(ak + bk, np.concatenate([al, bl])):
        temperature_sets.setdefault(key, set()).add(float(label[1]))
    report = {
        'audit_date': '2026-12-09', 'numpy_version': np.__version__,
        'source_documentation': 'https://github.com/quantumdata/docs/blob/master/ising.md',
        'archive_md5_verified': False,
        'archive_md5_note': 'Original tar.gz is absent; per-file SHA-256 is a local fingerprint, not provider verification.',
        'unresolved': ['boundary conditions', 'generator and chain IDs', 'sample independence',
                       'data license', 'provider test split semantics', 'temperature label provenance'],
        'test_inspection_scope': 'Structure, labels, checksums, exact duplicate overlap only; no test observables or model scores.',
        'datasets': {'base': base, 'named_test': test},
        'split_status': 'Not created. v1.1 plans base 70/30 and the entire named test source; overlap resolution pending.',
        'label_alignment_status': 'Matching row counts and temperature/phase blocks verified; physical provenance of each row is unverified.',
        'cross_file': {
            'labels_identical': bool(np.array_equal(al, bl)),
            'same_index_identical_configurations': sum(x == y for x, y in zip(ak, bk)),
            'shared_unique_configurations': len(common),
            'base_samples_matching_test': sum(a[k] for k in common),
            'test_samples_matching_base': sum(b[k] for k in common),
            'combined_unique_configurations': len(a.keys() | b.keys()),
            'configurations_at_multiple_stored_temperatures': sum(len(ts) > 1 for ts in temperature_sets.values()),
        },
    }
    target = ROOT / 'data/metadata/dataset_audit.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({
        'report': str(target),
        'datasets': {k: {field: value for field, value in v.items() if field != 'by_temperature'}
                     for k, v in report['datasets'].items()},
        'cross_file': report['cross_file'],
        'temperature_anomalies': [r for r in base['by_temperature'] if r['temperature_difference']],
        'base_selected_temperatures': [r for r in base['by_temperature']
                                       if r['stored_temperature'] in (1, 1.5, 2, 2.25, 2.29, 2.5, 3.5)],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
