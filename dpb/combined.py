"""M5: combine the nearest-neighbour baseline and the MLP by similarity.

The idea the brief asks for: trust the nearest-neighbour prediction when a test
pair closely resembles something in training, and the MLP when it does not,
weighting by how similar the closest training pair actually is.

    prediction = w(s) * nearest_neighbour + (1 - w(s)) * mlp

where `s` is that pair's similarity to its single most similar training pair,
measured by `NearestNeighbour.best_similarity_`.

Three gate shapes are offered, deliberately simple, because the point is to
test the idea and not to find the best possible gate:

    constant   w(s) = w0                  ignores s; the control
    linear     w(s) = clip(s / midpoint)  trust grows with similarity
    logistic   w(s) = 1 / (1 + exp(-k(s - midpoint)))   a soft switch

**The constant gate is the control and it matters.** A similarity-weighted
blend can beat both models for two quite different reasons: because blending
helps at all (plain averaging reduces variance, which is free and has nothing
to do with similarity), or because *gating on similarity* helps. Without the
constant gate to compare against, the first would be reported as the second.
That distinction is the whole experimental content of this milestone.

A second idea, logged in M3 and testable here: the MLP ranks pairs acceptably
while scoring them badly, which is the profile a monotone recalibration
addresses. `IsotonicRecalibration` fits a monotone map from MLP prediction to
label on validation. It can never REVERSE two predictions' order, so any RMSE
it gains is calibration rather than new signal - which makes it a clean test
rather than a hopeful one.

One correction to the obvious version of that claim, found by its own test:
isotonic regression is non-decreasing, **not** strictly increasing. Its flat
segments map distinct predictions to one value, creating ties, and ties do move
Spearman slightly (measured: 0.9821 -> 0.9846 on the test fixture). So the
honest statement is "cannot reverse an order", not "cannot change Spearman".

Everything here is fitted on validation predictions and applied unchanged to
test predictions. Nothing in this module ever sees a test label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

GateKind = Literal["constant", "linear", "logistic"]


def gate_weights(
    similarity: np.ndarray,
    kind: GateKind,
    midpoint: float,
    steepness: float = 10.0,
) -> np.ndarray:
    """Weight on the nearest-neighbour prediction, in [0, 1], per pair."""
    s = np.asarray(similarity, dtype=float)
    if kind == "constant":
        return np.full(s.shape, float(np.clip(midpoint, 0.0, 1.0)))
    if kind == "linear":
        if midpoint <= 0:
            raise ValueError("linear gate needs a positive midpoint")
        return np.clip(s / midpoint, 0.0, 1.0)
    if kind == "logistic":
        return 1.0 / (1.0 + np.exp(-steepness * (s - midpoint)))
    raise ValueError(f"unknown gate kind: {kind!r}")


@dataclass
class SimilarityBlend:
    """Blend two prediction vectors by a gate on nearest-pair similarity.

    Holds no model: it combines predictions that already exist, which is why
    M5 costs minutes rather than another training run.
    """

    kind: GateKind = "logistic"
    midpoint: float = 0.3
    steepness: float = 10.0

    def predict(
        self,
        neighbour: np.ndarray,
        model: np.ndarray,
        similarity: np.ndarray,
    ) -> np.ndarray:
        neighbour = np.asarray(neighbour, dtype=float)
        model = np.asarray(model, dtype=float)
        if neighbour.shape != model.shape:
            raise ValueError(
                f"prediction shapes differ: {neighbour.shape} vs {model.shape}"
            )
        if neighbour.shape != np.asarray(similarity).shape:
            raise ValueError("similarity must have one value per pair")
        w = gate_weights(similarity, self.kind, self.midpoint, self.steepness)
        return w * neighbour + (1.0 - w) * model


@dataclass
class IsotonicRecalibration:
    """Monotone map from a model's prediction to the label, fitted on validation.

    Never reverses two predictions' order, so it isolates calibration error
    from ranking error. It can still nudge Spearman, because its flat segments
    create ties - see the module docstring. `test_recalibration_never_reverses
    _an_order` pins the real invariant.
    """

    increasing: bool = True
    _x: np.ndarray | None = field(default=None, repr=False)
    _y: np.ndarray | None = field(default=None, repr=False)

    def fit(self, prediction: np.ndarray, label: np.ndarray) -> "IsotonicRecalibration":
        from sklearn.isotonic import IsotonicRegression

        prediction = np.asarray(prediction, dtype=float)
        label = np.asarray(label, dtype=float)
        if prediction.shape != label.shape:
            raise ValueError("prediction and label must have the same shape")
        if prediction.size == 0:
            raise ValueError("cannot fit on an empty validation set")
        iso = IsotonicRegression(increasing=self.increasing, out_of_bounds="clip")
        order = np.argsort(prediction, kind="stable")
        self._x = prediction[order]
        self._y = iso.fit_transform(self._x, label[order])
        return self

    def predict(self, prediction: np.ndarray) -> np.ndarray:
        if self._x is None or self._y is None:
            raise RuntimeError("fit() must be called before predict()")
        # np.interp clamps outside the fitted range, which is what we want:
        # a test prediction beyond anything seen in validation maps to the
        # nearest fitted value rather than extrapolating a trend that was
        # never measured.
        return np.interp(np.asarray(prediction, dtype=float), self._x, self._y)
