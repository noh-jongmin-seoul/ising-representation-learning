import json
from itertools import product

import numpy as np
import pytest

from ising.evaluation import (
    ProbeSuite, aggregate_hypothesis, evaluate, grouped_rmse, reconstruction_mse,
    regression_metrics,
)


def test_shared_controls_standardization_and_no_clipping():
    rng = np.random.default_rng(13)
    m = rng.uniform(-1, 1, 100)
    z = rng.normal(size=(100, 4))
    z[:, 3] = .1
    y = np.column_stack((abs(m), m**2, abs(m)**5, z[:, 0] * .1))
    suite = ProbeSuite(m, y)
    probe = suite.fit_latent(z)
    second = suite.fit_latent(z[:, :1])
    assert second.fits["baseline"] is probe.fits["baseline"]
    assert probe.diagnostics["latent"] == dict(rank=4, columns=5, finite=True)
    assert probe.diagnostics["controlled_5"]["rank"] == 9
    np.testing.assert_allclose(probe.mean, z.mean(0))
    np.testing.assert_allclose(probe.scale[:3], z.std(0)[:3])
    assert probe.scale[-1] == 0

    new_z = z[:8].copy()
    new_z[:, 0] += 20
    new_z[:, 3] = 5000
    pred = probe.predict(-m[:8], new_z)
    np.testing.assert_allclose(pred["baseline"][:, :2], y[:8, :2], atol=1e-12)
    np.testing.assert_allclose(pred["baseline_5"][:, :3], y[:8, :3], atol=1e-12)
    assert not np.allclose(pred["baseline"][:, 2], y[:8, 2])
    for name in ("latent", "controlled", "controlled_5"):
        np.testing.assert_allclose(pred[name][:, 3], new_z[:, 0] * .1)
    metrics = evaluate(y, probe.predict(m, z))
    assert metrics["incremental_r2"][3] > .8
    assert metrics["Q"] == pytest.approx(np.mean(metrics["incremental_r2"]))
    assert metrics["controlled_5"]["r2"] == pytest.approx([1]*4)
    json.dumps(metrics, allow_nan=False)
    with pytest.raises(ValueError):
        suite.fit_latent(np.full_like(z, np.nan))
    with pytest.raises(ValueError):
        probe.predict(m, new_z)


def test_reconstruction_and_group_scores():
    spins = np.array([[-1, -1], [-1, 1], [1, 1]])
    m = spins.mean(axis=1)
    np.testing.assert_allclose(reconstruction_mse(m), ((spins - m[:, None])**2).mean(1))
    y = np.repeat(m[:, None], 4, axis=1)
    scores = regression_metrics(y, y + 1)
    assert scores["r2"] == pytest.approx([-.5]*4)
    assert scores["rmse"] == [1]*4
    assert grouped_rmse(y, y*0, abs(m)) == [
        dict(group=0, n=1, rmse=[0]*4), dict(group=1, n=2, rmse=[1]*4)]


def test_constant_target_and_negative_increment():
    y = np.tile(np.arange(6.)[:, None], (1, 4))
    y[:, 1] = .1
    predictions = {key: y for key in ("latent", "baseline", "baseline_5")}
    predictions.update(controlled=y+2, controlled_5=y+1)
    scores = evaluate(y, predictions)
    assert scores["controlled"]["reason"][1] == "SST=0"
    assert scores["controlled"]["rmse"][1] == 2
    assert scores["incremental_r2"][0] < 0
    assert scores["incremental_r2"][1] is None
    assert scores["Q"] is scores["Q_5"] is None
    json.dumps(scores, allow_nan=False)


def test_paired_equal_weights_and_undefined():
    grid = product(("mlp", "cnn"), (4, 16, 64), (42, 123, 2026))
    scores = {k: [0.]*4 for k in grid}
    for i, seed in enumerate((42, 123, 2026), 1):
        scores["cnn", 16, seed] = [.12*i, 0, 0, 0]
    report = aggregate_hypothesis(scores)
    assert report["D_by_seed"] == pytest.approx([.01, .02, .03])
    assert report["D_mean"] == pytest.approx(.02)
    assert report["D_sample_sd"] == pytest.approx(.01)
    assert report["nonpositive_dimensions"] == [4, 64]
    scores["cnn", 16, 42][0] = None
    invalid = aggregate_hypothesis(scores)
    assert invalid == dict(decision="not_evaluable",
                           undefined=[dict(run=["cnn", 16, 42], distance=1)])
    scores.pop(("mlp", 4, 42))
    with pytest.raises(ValueError):
        aggregate_hypothesis(scores)


@pytest.mark.parametrize("cnn,mlp,decision", [
    ([.2, .1, .3], .05, "exploratory_support"),
    ([.2, .1, -.1], .05, "inconclusive"),
    ([-.2, -.1, -.3], -.4, "inconclusive"),
    ([.2, .1, .3], .4, "exploratory_against"),
])
def test_hypothesis_rules(cnn, mlp, decision):
    scores = {}
    for seed, value in zip((42, 123, 2026), cnn):
        for d in (4, 16, 64):
            scores["cnn", d, seed] = [value]*4
            scores["mlp", d, seed] = [mlp]*4
    assert aggregate_hypothesis(scores)["decision"] == decision
