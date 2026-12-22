"""Checks on the M3 features and model.

These do not test that the MLP is accurate - that is what the benchmark is for.
They test that it learns at all, that it stops when it should, that it is
reproducible, and above all that no test information reaches training, which is
the failure this whole project exists to measure.
"""

from __future__ import annotations

import numpy as np
import pytest

from dpb.features import MAX_RESIDUES, fingerprint_matrix, truncate
from dpb.mlp import MLPRegressor

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def toy(n: int = 400, drug_dim: int = 8, protein_dim: int = 4, seed: int = 0):
    """A learnable problem: the label depends on an interaction between blocks."""
    rng = np.random.default_rng(seed)
    drug = rng.integers(0, 2, size=(n, drug_dim)).astype(np.float32)
    protein = rng.normal(size=(n, protein_dim)).astype(np.float32)
    y = 5.0 + 2.0 * drug[:, 0] * protein[:, 0] + 0.5 * protein[:, 1]
    return np.hstack([drug, protein]), y.astype(float), drug_dim


# --- features ---------------------------------------------------------------


def test_truncate_cuts_at_the_positional_limit():
    assert len(truncate("M" * 2000)) == MAX_RESIDUES
    assert truncate("MKTA") == "MKTA"


def test_fingerprint_matrix_is_binary_and_right_shaped():
    out = fingerprint_matrix(["CCO", "c1ccccc1"])
    assert out.shape == (2, 2048)
    assert set(np.unique(out)).issubset({0.0, 1.0})
    assert out.sum() > 0


def test_fingerprint_matrix_rejects_unparseable_smiles():
    with pytest.raises(ValueError, match="could not parse SMILES"):
        fingerprint_matrix(["CCO", "not-a-molecule"])


def test_different_molecules_get_different_fingerprints():
    out = fingerprint_matrix(["CCO", "c1ccccc1"])
    assert not np.array_equal(out[0], out[1])


# --- model ------------------------------------------------------------------


def test_mlp_learns_something_better_than_the_mean():
    x, y, drug_dim = toy()
    model = MLPRegressor(hidden=(32,), max_epochs=200, learning_rate=0.01, seed=1)
    model.fit(x[:300], y[:300], x[300:], y[300:], drug_dim)
    pred = model.predict(x[300:])
    mlp_rmse = float(np.sqrt(np.mean((y[300:] - pred) ** 2)))
    mean_rmse = float(np.sqrt(np.mean((y[300:] - y[:300].mean()) ** 2)))
    assert mlp_rmse < mean_rmse * 0.8


def test_training_is_reproducible_given_a_seed():
    x, y, drug_dim = toy()
    preds = []
    for _ in range(2):
        model = MLPRegressor(hidden=(16,), max_epochs=20, seed=7)
        model.fit(x[:300], y[:300], x[300:], y[300:], drug_dim)
        preds.append(model.predict(x[300:]))
    assert np.allclose(preds[0], preds[1])


def test_different_seeds_give_different_models():
    """Why the brief asks for five seeds: one run is one sample, not a result."""
    x, y, drug_dim = toy()
    out = []
    for seed in (1, 2):
        model = MLPRegressor(hidden=(16,), max_epochs=20, seed=seed)
        model.fit(x[:300], y[:300], x[300:], y[300:], drug_dim)
        out.append(model.predict(x[300:]))
    assert not np.allclose(out[0], out[1])


def test_early_stopping_records_its_own_behaviour():
    """On unlearnable labels validation stops improving, so patience fires.

    Deliberately NOT tested on the learnable toy above: there validation keeps
    improving for hundreds of epochs, and an early stop would be the bug.
    """
    x, _, drug_dim = toy()
    rng = np.random.default_rng(0)
    y = rng.normal(loc=5.0, size=len(x))
    model = MLPRegressor(
        hidden=(16,), max_epochs=200, patience=3, learning_rate=0.05, seed=3
    )
    model.fit(x[:300], y[:300], x[300:], y[300:], drug_dim)
    r = model.result_
    assert r.stopped_early, "noise labels should stop improving quickly"
    assert r.epochs_run < 200
    assert r.best_epoch <= r.epochs_run
    assert r.best_valid_rmse == pytest.approx(min(r.history))


def test_scaler_is_fitted_on_training_rows_only():
    """Standardising over train+test would leak the test distribution."""
    x, y, drug_dim = toy()
    model = MLPRegressor(hidden=(16,), max_epochs=5, seed=0)
    model.fit(x[:300], y[:300], x[300:], y[300:], drug_dim)
    assert np.allclose(model._mu, x[:300].mean(axis=0))
    assert not np.allclose(model._mu, x.mean(axis=0))


def test_constant_feature_columns_do_not_produce_nan():
    x, y, drug_dim = toy()
    x[:, 2] = 1.0  # a fingerprint bit set in every molecule
    model = MLPRegressor(hidden=(16,), max_epochs=10, seed=0)
    model.fit(x[:300], y[:300], x[300:], y[300:], drug_dim)
    assert np.isfinite(model.predict(x[300:])).all()


def test_predict_before_fit_raises():
    x, _, _ = toy()
    with pytest.raises(RuntimeError, match="fit"):
        MLPRegressor().predict(x)


def test_empty_training_set_raises():
    x, y, drug_dim = toy()
    with pytest.raises(ValueError, match="non-empty"):
        MLPRegressor().fit(x[:0], y[:0], x, y, drug_dim)
