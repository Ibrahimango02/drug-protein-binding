"""Proofs that each baseline does what it claims, on fixtures small enough to check by hand.

The point of a baseline is to be a trustworthy bar. If the bar itself is wrong,
every later comparison is wrong, so these check behaviour rather than just that
the code runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dpb.baselines import EntityMean, GlobalMean, NearestNeighbour
from dpb.metrics import (
    bootstrap_rmse_ci,
    evaluate,
    pearson,
    rmse,
    spearman,
)

ETHANOL = "CCO"
BENZENE = "c1ccccc1"
TOLUENE = "Cc1ccccc1"
SEQ_A = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKA"
SEQ_B = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGK"
UNRELATED = "WWWWWWWWWWYYYYYYYYYYCCCCCCCCCCHHHHHHHHHHWWWWWWWWWWYYYYYYYYYY"


SEQUENCES = {"P1": SEQ_A, "P2": SEQ_B, "P9": SEQ_A[:30] + "GGGG", "PX": UNRELATED}


def frame(rows) -> pd.DataFrame:
    """Rows are (Drug_ID, Drug, Protein_Key, pKd); the sequence follows the key.

    Protein_Key is a hash in the real table, so the sequence is carried in its
    own column and similarity is computed from that - see dpb.baselines.
    """
    df = pd.DataFrame(rows, columns=["Drug_ID", "Drug", "Protein_Key", "pKd"])
    df.insert(3, "Target", df["Protein_Key"].map(SEQUENCES))
    return df


@pytest.fixture
def train() -> pd.DataFrame:
    return frame(
        [
            ("D1", ETHANOL, "P1", 5.0),
            ("D1", ETHANOL, "P2", 7.0),
            ("D2", BENZENE, "P1", 9.0),
            ("D2", BENZENE, "P2", 11.0),
        ]
    )


# --- metrics ----------------------------------------------------------------


def test_rmse_is_in_label_units():
    assert rmse(np.array([5.0, 7.0]), np.array([6.0, 8.0])) == pytest.approx(1.0)


def test_correlations_are_nan_for_a_constant_predictor():
    """A constant predictor has no correlation, and 0.0 would be a lie."""
    y = np.array([5.0, 6.0, 7.0])
    const = np.full(3, 6.0)
    assert np.isnan(pearson(y, const))
    assert np.isnan(spearman(y, const))


def test_spearman_ignores_calibration_but_pearson_does_not():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    squashed = np.array([10.0, 20.0, 30.0, 41.0])
    assert spearman(y, squashed) == pytest.approx(1.0)
    assert pearson(y, squashed) < 1.0


def test_evaluate_reports_n_and_rejects_bad_input():
    out = evaluate(np.array([1.0, 2.0]), np.array([1.0, 3.0]))
    assert out["n"] == 2
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="NaN or infinity"):
        evaluate(np.array([1.0]), np.array([np.nan]))


def test_bootstrap_interval_brackets_the_point_estimate_and_narrows_with_n():
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    pred = y + rng.normal(scale=1.0, size=2000)
    lo, hi = bootstrap_rmse_ci(y, pred, resamples=400)
    assert lo < rmse(y, pred) < hi
    small_lo, small_hi = bootstrap_rmse_ci(y[:50], pred[:50], resamples=400)
    assert (small_hi - small_lo) > (hi - lo), "smaller sets must give wider intervals"


# --- baseline 1: global mean ------------------------------------------------


def test_global_mean_predicts_the_training_mean(train):
    model = GlobalMean().fit(train)
    out = model.predict(train)
    assert out == pytest.approx(np.full(4, 8.0))


def test_global_mean_rmse_equals_the_label_spread(train):
    """Its error IS the standard deviation of the test labels, by definition."""
    model = GlobalMean().fit(train)
    y = train["pKd"].to_numpy()
    assert rmse(y, model.predict(train)) == pytest.approx(y.std())


def test_no_constant_beats_the_training_mean_on_rmse(train):
    """Why a constant-5.0 baseline could never have won: the mean is optimal."""
    y = train["pKd"].to_numpy()
    best = rmse(y, GlobalMean().fit(train).predict(train))
    for guess in (5.0, 6.0, 7.5, 9.0, 11.0):
        assert rmse(y, np.full(len(y), guess)) >= best - 1e-12


def test_unfitted_model_raises(train):
    with pytest.raises(RuntimeError, match="fit"):
        GlobalMean().predict(train)


def test_empty_training_set_raises():
    with pytest.raises(ValueError, match="empty"):
        GlobalMean().fit(frame([]))


# --- baseline 2: entity means -----------------------------------------------


def test_entity_mean_averages_the_two_known_means(train):
    """D1 averages 6.0, P1 averages 7.0, so the pair predicts 6.5."""
    out = EntityMean().fit(train).predict(frame([("D1", ETHANOL, "P1", 0.0)]))
    assert out[0] == pytest.approx(6.5)


def test_entity_mean_uses_whichever_entity_is_known(train):
    model = EntityMean().fit(train)
    unseen_drug = model.predict(frame([("D9", TOLUENE, "P1", 0.0)]))
    assert unseen_drug[0] == pytest.approx(7.0)  # P1's mean alone
    assert model.coverage_["protein_only"] == 1

    unseen_protein = model.predict(frame([("D1", ETHANOL, "P9", 0.0)]))
    assert unseen_protein[0] == pytest.approx(6.0)  # D1's mean alone
    assert model.coverage_["drug_only"] == 1


def test_entity_mean_falls_back_to_global_when_both_are_new(train):
    """The both_new split's situation: this baseline has nothing to go on."""
    model = EntityMean().fit(train)
    out = model.predict(frame([("D9", TOLUENE, "P9", 0.0)]))
    assert out[0] == pytest.approx(8.0)
    assert model.coverage_["neither"] == 1


def test_entity_mean_weight_shifts_between_drug_and_protein(train):
    query = frame([("D1", ETHANOL, "P1", 0.0)])
    all_drug = EntityMean(drug_weight=1.0).fit(train).predict(query)
    all_protein = EntityMean(drug_weight=0.0).fit(train).predict(query)
    assert all_drug[0] == pytest.approx(6.0)
    assert all_protein[0] == pytest.approx(7.0)


def test_entity_mean_rejects_a_weight_outside_the_unit_interval(train):
    with pytest.raises(ValueError, match="drug_weight"):
        EntityMean(drug_weight=1.5).fit(train)


# --- baseline 3: nearest neighbour ------------------------------------------


def test_nearest_neighbour_recovers_an_exact_training_pair(train):
    """A test pair identical to a training pair must return that label."""
    model = NearestNeighbour().fit(train)
    out = model.predict(frame([("D2", BENZENE, "P2", 0.0)]))
    assert out[0] == pytest.approx(11.0, abs=0.05)
    assert model.fallbacks_ == 0


def test_nearest_neighbour_needs_both_sides_to_be_similar(train):
    """A known drug against a wholly unrelated protein should not be confident.

    Benzene is in training, but only against P1 and P2. Queried against a
    sequence unlike either, the protein side of every weight is small, so the
    model should fall back rather than report a neighbour's label.
    """
    model = NearestNeighbour(min_weight=0.5).fit(train)
    out = model.predict(frame([("D2", BENZENE, "PX", 0.0)]))
    assert model.fallbacks_ == 1
    assert out[0] == pytest.approx(float(train["pKd"].mean()))


def test_nearest_neighbour_falls_back_to_the_mean_for_an_unknown_drug(train):
    model = NearestNeighbour(min_weight=0.9).fit(train)
    out = model.predict(frame([("D9", "N#Cc1ccncc1C(F)(F)F", "PX", 0.0)]))
    assert model.fallbacks_ == 1
    assert out[0] == pytest.approx(8.0)


def test_nearest_neighbour_predictions_are_always_finite(train):
    model = NearestNeighbour().fit(train)
    query = frame(
        [
            ("D1", ETHANOL, "P1", 0.0),
            ("D9", TOLUENE, "PX", 0.0),
            ("D2", BENZENE, "P2", 0.0),
        ]
    )
    out = model.predict(query)
    assert np.isfinite(out).all()


def test_nearest_neighbour_rejects_bad_input(train):
    with pytest.raises(ValueError, match="missing required columns"):
        NearestNeighbour().fit(train.drop(columns=["Drug"]))
    with pytest.raises(ValueError, match="missing required columns"):
        NearestNeighbour().fit(train.drop(columns=["Target"]))
    with pytest.raises(ValueError, match="could not parse SMILES"):
        bad = frame([("D1", "not-a-molecule", "P1", 5.0)])
        NearestNeighbour().fit(bad)


def test_all_three_share_one_interface(train):
    for model in (GlobalMean(), EntityMean(), NearestNeighbour()):
        out = model.fit_predict(train, train)
        assert out.shape == (len(train),)
        assert np.isfinite(out).all()


# --- bootstrap comparison machinery -----------------------------------------


def test_paired_bootstrap_finds_a_real_difference():
    from dpb.metrics import paired_bootstrap_difference

    rng = np.random.default_rng(0)
    y = rng.normal(size=600)
    good = y + rng.normal(scale=0.3, size=600)
    poor = y + rng.normal(scale=2.0, size=600)
    out = paired_bootstrap_difference(y, good, poor, spearman, resamples=300)
    assert out["difference_mean"] > 0
    assert out["excludes_zero"]


def test_paired_bootstrap_calls_a_tiny_difference_unresolved():
    """The point of the whole exercise: 'highest measured' is not 'better'."""
    from dpb.metrics import paired_bootstrap_difference

    rng = np.random.default_rng(1)
    y = rng.normal(size=400)
    a = y + rng.normal(scale=1.0, size=400)
    b = y + rng.normal(scale=1.02, size=400)
    out = paired_bootstrap_difference(y, a, b, spearman, resamples=300)
    assert not out["excludes_zero"]


def test_paired_bootstrap_pools_seeds_when_given_several_predictions():
    from dpb.metrics import paired_bootstrap_difference

    rng = np.random.default_rng(2)
    y = rng.normal(size=300)
    seeds = [y + rng.normal(scale=0.5, size=300) for _ in range(5)]
    single = paired_bootstrap_difference(
        y, seeds[0], y + rng.normal(scale=2.0, size=300), spearman, resamples=300
    )
    pooled = paired_bootstrap_difference(
        y, seeds, y + rng.normal(scale=2.0, size=300), spearman, resamples=300
    )
    assert pooled["seeds_pooled"] == 5
    assert single["seeds_pooled"] == 1
    # pooling seed noise must not make the interval narrower
    pooled_width = pooled["ci_high"] - pooled["ci_low"]
    single_width = single["ci_high"] - single["ci_low"]
    assert pooled_width >= single_width * 0.9


def test_bootstrap_returns_nan_for_a_constant_predictor():
    """Spearman is undefined there, so every resample is - and NaN is honest."""
    from dpb.metrics import bootstrap_metric_ci, paired_bootstrap_difference

    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    const = np.full(5, 3.0)
    lo, hi = bootstrap_metric_ci(y, const, spearman, resamples=50)
    assert np.isnan(lo) and np.isnan(hi)
    out = paired_bootstrap_difference(y, const, const, spearman, resamples=50)
    assert np.isnan(out["difference_mean"])
    assert out["excludes_zero"] is False


def test_robust_difference_refuses_a_seed_dependent_verdict():
    """The bug this exists for: a verdict that flips with the bootstrap RNG.

    Built so the true difference is tiny relative to the noise, which is the
    regime where one RNG seed excludes zero and the next does not.
    """
    from dpb.metrics import robust_difference

    rng = np.random.default_rng(7)
    y = rng.normal(size=250)
    a = y + rng.normal(scale=1.5, size=250)
    b = y + rng.normal(scale=1.55, size=250)
    out = robust_difference(
        y, a, b, spearman, resamples=200, rng_seeds=tuple(range(6))
    )
    assert not out["resolved"]
    assert 0.0 <= out["seed_agreement"] <= 1.0
    assert out["seeds_tried"] == 6


def test_robust_difference_keeps_a_difference_that_holds_everywhere():
    from dpb.metrics import robust_difference

    rng = np.random.default_rng(8)
    y = rng.normal(size=400)
    good = y + rng.normal(scale=0.2, size=400)
    poor = y + rng.normal(scale=3.0, size=400)
    out = robust_difference(
        y, good, poor, spearman, resamples=200, rng_seeds=tuple(range(6))
    )
    assert out["resolved"]
    assert out["seed_agreement"] == 1.0
    assert not out["seed_dependent"]


def test_robust_difference_reports_the_widest_interval_not_the_luckiest():
    from dpb.metrics import paired_bootstrap_difference, robust_difference

    rng = np.random.default_rng(9)
    y = rng.normal(size=200)
    a = y + rng.normal(scale=1.0, size=200)
    b = y + rng.normal(scale=1.3, size=200)
    seeds = tuple(range(5))
    out = robust_difference(y, a, b, spearman, resamples=200, rng_seeds=seeds)
    singles = [
        paired_bootstrap_difference(y, a, b, spearman, resamples=200, seed=s)
        for s in seeds
    ]
    assert out["ci_low"] == pytest.approx(min(s["ci_low"] for s in singles))
    assert out["ci_high"] == pytest.approx(max(s["ci_high"] for s in singles))


def test_nearest_neighbour_records_similarity_to_the_closest_training_pair(train):
    """The M5 gate. Zero where the row fell back, which is the honest value."""
    model = NearestNeighbour(top_k=1, power=1.0, min_weight=0.0)
    model.fit(train)

    # an exact repeat of a training pair must score similarity 1
    exact = frame([("D1", ETHANOL, "P1", 0.0)])
    model.predict(exact)
    assert model.best_similarity_ is not None
    assert model.best_similarity_[0] == pytest.approx(1.0, abs=1e-6)

    # a pair unlike anything in training must score lower, and every row must
    # get a value in [0, 1]
    both = frame([("D1", ETHANOL, "P1", 0.0), ("DX", "c1ccccc1Br", "PX", 0.0)])
    model.predict(both)
    assert len(model.best_similarity_) == 2
    assert np.all(model.best_similarity_ >= 0.0)
    assert np.all(model.best_similarity_ <= 1.0 + 1e-6)
    assert model.best_similarity_[0] > model.best_similarity_[1]
