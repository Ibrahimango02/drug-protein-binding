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


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric,
    resamples: int = 2000,
    seed: int = 20251222,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval for any metric, by resampling test pairs."""
    y_true, y_pred = _checked(y_true, y_pred)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(y_true), size=(resamples, len(y_true)))
    stats = np.array([metric(y_true[d], y_pred[d]) for d in draws], dtype=float)
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        # Every resample was undefined - a constant predictor under Spearman,
        # for instance. NaN is the answer; a number would be invented.
        return float("nan"), float("nan")
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return float(np.quantile(stats, lo)), float(np.quantile(stats, hi))


def paired_bootstrap_difference(
    y_true: np.ndarray,
    pred_a,
    pred_b: np.ndarray,
    metric,
    resamples: int = 2000,
    seed: int = 20251222,
    level: float = 0.95,
) -> dict[str, float]:
    """Interval for metric(a) - metric(b), resampling the SAME pairs for both.

    Paired, because the two models are scored on one test set: resampling them
    independently would add variation that does not exist and widen the
    interval for no reason.

    `pred_a` may be a list of prediction arrays - one per seed - in which case
    each resample also draws a seed uniformly, so the interval covers both
    sampling noise and seed noise. That is the honest interval for "is this
    model better", when the model is not deterministic.
    """
    y_true = np.asarray(y_true, dtype=float)
    variants = [np.asarray(p, dtype=float) for p in
                (pred_a if isinstance(pred_a, (list, tuple)) else [pred_a])]
    pred_b = np.asarray(pred_b, dtype=float)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(resamples):
        idx = rng.integers(0, n, size=n)
        a = variants[rng.integers(0, len(variants))]
        value = metric(y_true[idx], a[idx]) - metric(y_true[idx], pred_b[idx])
        if np.isfinite(value):
            diffs.append(value)
    diffs = np.array(diffs, dtype=float)
    if diffs.size == 0:
        return {
            "difference_mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "excludes_zero": False,
            "resamples": 0,
            "seeds_pooled": len(variants),
        }
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    low, high = float(np.quantile(diffs, lo)), float(np.quantile(diffs, hi))
    return {
        "difference_mean": float(diffs.mean()),
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(low > 0 or high < 0),
        "resamples": int(len(diffs)),
        "seeds_pooled": len(variants),
    }


#: Bootstrap RNG seeds a verdict must agree across. A conclusion that depends
#: on which one was picked is Monte-Carlo noise, not a result. Seed 12345 is
#: kept deliberately: it is the one that exposed this, and dropping it would be
#: choosing the seeds that give the answer we liked.
VERDICT_SEEDS = (0, 1, 2, 3, 4, 7, 2026, 12345, 99999)


def robust_difference(
    y_true: np.ndarray,
    pred_a,
    pred_b: np.ndarray,
    metric,
    resamples: int = 2000,
    rng_seeds=VERDICT_SEEDS,
    level: float = 0.95,
) -> dict:
    """`paired_bootstrap_difference` repeated over several bootstrap RNG seeds.

    A 95% interval whose bound sits a thousandth from zero is decided by the
    Monte-Carlo error of the resampling itself, not by the data: re-running it
    with a different RNG seed flips the verdict. That happened here - the MLP's
    +0.034 Spearman edge over nearest-neighbour on protein_cluster "excluded
    zero" under eight seeds and crossed it under a ninth. Raised by the other
    session and reproduced.

    So a difference counts as resolved only when EVERY seed agrees. Reporting
    `seed_agreement` below 1.0 is the honest output; picking the agreeable
    seeds would not be.
    """
    runs = [
        paired_bootstrap_difference(
            y_true, pred_a, pred_b, metric,
            resamples=resamples, seed=s, level=level,
        )
        for s in rng_seeds
    ]
    finite = [r for r in runs if np.isfinite(r["difference_mean"])]
    if not finite:
        return {
            "difference_mean": float("nan"), "ci_low": float("nan"),
            "ci_high": float("nan"), "resolved": False,
            "seed_agreement": float("nan"), "seeds_tried": len(runs),
            "seed_dependent": False,
        }
    excluding = [r["excludes_zero"] for r in finite]
    return {
        "difference_mean": float(np.mean([r["difference_mean"] for r in finite])),
        # the widest interval seen, so the reported bound is not the luckiest one
        "ci_low": float(min(r["ci_low"] for r in finite)),
        "ci_high": float(max(r["ci_high"] for r in finite)),
        "resolved": all(excluding),
        "seed_agreement": float(np.mean(excluding)),
        "seeds_tried": len(finite),
        "seed_dependent": any(excluding) and not all(excluding),
    }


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
