"""The three M4 metrics, in one place so every model is scored identically.

  RMSE     - root mean squared error, in pKd units. How far off the predictions
             are on average, in the same units as the label, so 1.0 means
             "typically wrong by one log unit of affinity". Lower is better.
  Pearson  - straight-line correlation between prediction and truth. Sensitive
             to the size of the errors.
  Spearman - the same on ranks only. Answers "does the model put the pairs in
             the right order?", ignoring whether the values are calibrated.

Spearman and Pearson are both UNDEFINED for a constant predictor: the
correlation formula divides by the standard deviation of the predictions, which
is zero. The baseline that predicts the training mean is exactly that case, so
these functions return NaN there rather than a number, and the results table
prints the gap honestly instead of a 0.0 that looks like a measurement.
"""

from __future__ import annotations

import numpy as np

CONSTANT_TOLERANCE = 1e-12


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _checked(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _checked(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Linear correlation, or NaN if either side is constant."""
    y_true, y_pred = _checked(y_true, y_pred)
    if _is_constant(y_pred) or _is_constant(y_true):
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Rank correlation, or NaN if either side is constant."""
    from scipy.stats import spearmanr

    y_true, y_pred = _checked(y_true, y_pred)
    if _is_constant(y_pred) or _is_constant(y_true):
        return float("nan")
    return float(spearmanr(y_true, y_pred).statistic)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """All metrics at once, plus n, which the CI width depends on."""
    return {
        "n": int(len(y_true)),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "pearson": pearson(y_true, y_pred),
        "spearman": spearman(y_true, y_pred),
    }


def bootstrap_rmse_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    resamples: int = 2000,
    seed: int = 20251222,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval for RMSE.

    Present because the hardest split's validation set is small enough that a
    difference between two models can easily be smaller than the noise. A
    results table without this invites reading rankings that are not there.
    """
    y_true, y_pred = _checked(y_true, y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    squared = (y_true - y_pred) ** 2
    draws = rng.integers(0, n, size=(resamples, n))
    stats = np.sqrt(squared[draws].mean(axis=1))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return float(np.quantile(stats, lo)), float(np.quantile(stats, hi))


def _is_constant(values: np.ndarray) -> bool:
    return bool(np.ptp(values) <= CONSTANT_TOLERANCE)


def _checked(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("cannot score an empty set")
    if not np.isfinite(y_pred).all():
        raise ValueError("predictions contain NaN or infinity")
    return y_true, y_pred
