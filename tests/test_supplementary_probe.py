import numpy as np
import torch

from ising.evaluation.supplementary import (
    features, nonlinear_fit, predict, ridge_candidates, standardize,
)


def test_train_only_features_and_ridge_selection():
    train = features(np.array([-1., 0., .5]), np.ones((3, 1)), "controlled")
    val = features(np.array([.8, 1.]), np.full((2, 1), 9.), "controlled")
    x, v, mean, scale = standardize(train, val)
    np.testing.assert_allclose(mean, train.mean(0))
    assert np.all(v[:, 2] == 0)
    y = np.ones((3, 4)) * 2
    target = np.ones((2, 4)) * 2
    model, pick, history = ridge_candidates(x, y, v, target, [1., .01])
    state = dict(model=model, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale))
    assert pick["alpha"] == .01 and len(history) == 2
    np.testing.assert_allclose(predict("ridge", state, val, {}), target)


def test_nonlinear_reproducibility_and_earliest_checkpoint():
    x = np.zeros((6, 2))
    y = np.zeros((6, 4))
    cfg = dict(hidden_width=32, epochs=3, batch_size=4, learning_rate=0.)
    first, pick, history = nonlinear_fit(x, y, x, y, 42, cfg)
    again, pick2, history2 = nonlinear_fit(x, y, x, y, 42, cfg)
    assert pick == pick2 == {"epoch": 1} and history == history2
    assert all(torch.equal(first[k], again[k]) for k in first)
