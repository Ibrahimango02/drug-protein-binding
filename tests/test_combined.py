"""Tests for the M5 combined model."""

from __future__ import annotations

import numpy as np
import pytest

from dpb.combined import IsotonicRecalibration, SimilarityBlend, gate_weights
from dpb.metrics import rmse, spearman


# --- the gate ---------------------------------------------------------------


def test_constant_gate_ignores_similarity():
    s = np.array([0.0, 0.5, 1.0])
    w = gate_weights(s, "constant", midpoint=0.4)
    assert np.allclose(w, 0.4)


def test_linear_gate_rises_with_similarity_and_saturates():
    s = np.array([0.0, 0.1, 0.2, 0.9])
    w = gate_weights(s, "linear", midpoint=0.2)
    assert np.allclose(w, [0.0, 0.5, 1.0, 1.0])


def test_logistic_gate_is_a_soft_switch_centred_on_the_midpoint():
    w = gate_weights(np.array([0.3]), "logistic", midpoint=0.3, steepness=10.0)
    assert w[0] == pytest.approx(0.5)
    low = gate_weights(np.array([0.0]), "logistic", midpoint=0.3)
    high = gate_weights(np.array([1.0]), "logistic", midpoint=0.3)
    assert low[0] < 0.1 and high[0] > 0.9


def test_every_gate_stays_within_zero_and_one():
    s = np.linspace(0, 1, 50)
    for kind in ("constant", "linear", "logistic"):
        w = gate_weights(s, kind, midpoint=0.35)
        assert np.all(w >= 0.0) and np.all(w <= 1.0)


def test_unknown_gate_is_refused():
    with pytest.raises(ValueError, match="unknown gate"):
        gate_weights(np.array([0.5]), "quadratic", midpoint=0.3)  # type: ignore[arg-type]


# --- the blend --------------------------------------------------------------


def test_blend_returns_each_model_at_the_extremes():
    neighbour = np.array([1.0, 2.0, 3.0])
    model = np.array([9.0, 9.0, 9.0])
    similarity = np.array([0.5, 0.5, 0.5])

    all_neighbour = SimilarityBlend(kind="constant", midpoint=1.0)
    assert np.allclose(
        all_neighbour.predict(neighbour, model, similarity), neighbour
    )
    all_model = SimilarityBlend(kind="constant", midpoint=0.0)
    assert np.allclose(all_model.predict(neighbour, model, similarity), model)


def test_blend_follows_similarity_per_pair():
    """A high-similarity pair leans to the neighbour, a low one to the model."""
    neighbour = np.array([1.0, 1.0])
    model = np.array([5.0, 5.0])
    similarity = np.array([0.95, 0.05])
    out = SimilarityBlend(kind="logistic", midpoint=0.5).predict(
        neighbour, model, similarity
    )
    assert out[0] < 2.0
    assert out[1] > 4.0


def test_blend_refuses_mismatched_shapes():
    with pytest.raises(ValueError, match="shapes differ"):
        SimilarityBlend().predict(np.zeros(3), np.zeros(4), np.zeros(3))
    with pytest.raises(ValueError, match="one value per pair"):
        SimilarityBlend().predict(np.zeros(3), np.zeros(3), np.zeros(2))


def test_blend_can_beat_both_when_each_is_right_somewhere():
    """The case M5 is testing for: each model wins on its own half."""
    rng = np.random.default_rng(0)
    y = rng.normal(6.0, 1.5, size=400)
    similarity = np.concatenate([np.full(200, 0.9), np.full(200, 0.1)])
    # neighbour is accurate on the similar half, noise on the other
    neighbour = np.where(
        similarity > 0.5, y + rng.normal(0, 0.2, 400), y + rng.normal(0, 2.0, 400)
    )
    model = np.where(
        similarity > 0.5, y + rng.normal(0, 2.0, 400), y + rng.normal(0, 0.6, 400)
    )
    blended = SimilarityBlend(kind="logistic", midpoint=0.5, steepness=20.0).predict(
        neighbour, model, similarity
    )
    assert rmse(y, blended) < rmse(y, neighbour)
    assert rmse(y, blended) < rmse(y, model)


# --- recalibration ----------------------------------------------------------


def test_recalibration_never_reverses_an_order():
    """The real invariant, and it is weaker than "Spearman cannot change".

    Isotonic regression is NON-DECREASING, not strictly increasing: it fits
    flat segments, and a flat segment maps two different predictions to the
    same value. That creates ties, and ties move Spearman - measured at
    0.9821 -> 0.9846 on this fixture when the first version of this test
    asserted equality and failed.

    What genuinely cannot happen is an order being REVERSED. That is the
    property the M5 argument needs, and it is what this asserts.
    """
    rng = np.random.default_rng(1)
    y = rng.normal(size=300)
    prediction = 3.0 * y + 4.0 + rng.normal(scale=0.5, size=300)
    recalibrated = IsotonicRecalibration().fit(prediction, y).predict(prediction)

    order = np.argsort(prediction, kind="stable")
    mapped = recalibrated[order]
    assert np.all(np.diff(mapped) >= -1e-12), "a pair's order was reversed"

    # ties are the only way the ranking moves, and the movement is small
    assert len(np.unique(recalibrated)) <= len(np.unique(prediction))
    assert spearman(y, recalibrated) == pytest.approx(
        spearman(y, prediction), abs=0.01
    )


def test_recalibration_fixes_a_pure_scale_error():
    """Ranking perfect, magnitudes wrong - exactly the M3 MLP's profile."""
    rng = np.random.default_rng(2)
    y = rng.normal(6.0, 1.5, size=500)
    miscalibrated = 6.0 + 0.3 * (y - 6.0)  # correct order, compressed range
    model = IsotonicRecalibration().fit(miscalibrated, y)
    assert rmse(y, model.predict(miscalibrated)) < rmse(y, miscalibrated)


def test_recalibration_clamps_outside_the_fitted_range():
    model = IsotonicRecalibration().fit(
        np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])
    )
    out = model.predict(np.array([-50.0, 50.0]))
    assert out[0] == pytest.approx(10.0)
    assert out[1] == pytest.approx(30.0)


def test_recalibration_refuses_empty_and_unfitted_use():
    with pytest.raises(ValueError, match="empty validation set"):
        IsotonicRecalibration().fit(np.array([]), np.array([]))
    with pytest.raises(RuntimeError, match="fit\\(\\) must be called"):
        IsotonicRecalibration().predict(np.array([1.0]))
