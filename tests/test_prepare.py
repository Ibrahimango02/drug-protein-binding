"""Proofs that each cleaning decision does what it claims, on a tiny fixture.

Every test here targets one decision in dpb/prepare.py by number. The fixture is
built so that each decision changes the answer: remove any one step and at least
one test fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dpb.prepare import (
    CEILING_NM,
    CENSORED_NM,
    IMPLAUSIBLE_PKD,
    clean,
    kd_nm_to_pkd,
    protein_key,
)

SEQ_A = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
SEQ_B = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF"
SEQ_C = "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGS"
SMI_1 = "CCO"
SMI_2 = "c1ccccc1"


def _row(id1, smi, id2, seq, y):
    return {"ID1": id1, "X1": smi, "ID2": id2, "X2": seq, "Y": y}


@pytest.fixture
def raw() -> pd.DataFrame:
    """A fixture containing one instance of every problem in the real file."""
    return pd.DataFrame(
        [
            # a pair recorded twice, byte-identical (decision 1)
            _row(1.0, SMI_1, "P1", SEQ_A, 10.0),
            _row(1.0, SMI_1, "P1", SEQ_A, 10.0),
            # Kd = 0, where pKd does not exist (decision 2)
            _row(2.0, SMI_2, "P1", SEQ_A, 0.0),
            # exactly at the assay ceiling (decision 3)
            _row(3.0, SMI_1, "P2", SEQ_B, CEILING_NM),
            # a pair with three conflicting measurements, one wild (decision 5)
            _row(4.0, SMI_2, "P2", SEQ_B, 1.0),
            _row(4.0, SMI_2, "P2", SEQ_B, 10.0),
            _row(4.0, SMI_2, "P2", SEQ_B, 1_000_000.0),
            # SAME protein sequence as P2, but its Target_ID is missing
            # (decision 6) - the row the real file has 4,938 of
            _row(5.0, SMI_1, np.nan, SEQ_B, 100.0),
            # implausibly tight binding, the open eighth decision
            _row(6.0, SMI_2, "P3", SEQ_A + "W", 1e-5),
            # a pair whose ONLY reading is the 10 uM screening cut-off
            # (decision 7) - it should vanish entirely
            _row(7.0, SMI_1, "P4", SEQ_C, CENSORED_NM),
            # a pair with one censored reading and one genuine one. The genuine
            # value must survive untouched: this is why decision 7 is applied
            # before pairs are collapsed, not after.
            _row(8.0, SMI_2, "P4", SEQ_C, CENSORED_NM),
            _row(8.0, SMI_2, "P4", SEQ_C, 1.0),
        ]
    )


def test_decision_1_identical_rows_collapse(raw):
    df, report = clean(raw)
    step = next(s for s in report.steps if s.name == "drop_identical_rows")
    assert step.removed == 1
    assert len(df[(df.Drug == SMI_1) & (df.Target == SEQ_A)]) == 1


def test_decision_2_zero_kd_removed(raw):
    df, _ = clean(raw)
    assert not np.isinf(df["pKd"]).any()
    assert df["pKd"].notna().all()
    # the Kd=0 pair is gone entirely, not clamped to a plausible-looking value
    assert df[(df.Drug == SMI_2) & (df.Target == SEQ_A)].empty


def test_decision_2_conversion_refuses_non_positive():
    with pytest.raises(ValueError, match="non-positive"):
        kd_nm_to_pkd(np.array([1.0, 0.0]))


def test_decision_3_assay_ceiling_removed(raw):
    df, report = clean(raw)
    step = next(s for s in report.steps if s.name == "drop_assay_ceiling")
    assert step.removed == 1
    assert (df["pKd"] > 2.0).all()  # 10 mM would be exactly pKd 2


def test_decision_4_no_pseudocount():
    """The whole point of decision 4: 1 nM is pKd 9.0 exactly, not 8.9586."""
    assert kd_nm_to_pkd(np.array([1.0]))[0] == pytest.approx(9.0, abs=1e-12)
    assert kd_nm_to_pkd(np.array([0.1]))[0] == pytest.approx(10.0, abs=1e-12)
    # and nothing is capped at 10
    assert kd_nm_to_pkd(np.array([1e-3]))[0] == pytest.approx(12.0, abs=1e-12)


def test_decision_5_median_not_mean(raw):
    """1, 10 and 1e6 nM -> median pKd 8.0. A mean in nM would give ~pKd 3.5."""
    df, _ = clean(raw)
    pair = df[(df.Drug == SMI_2) & (df.Target == SEQ_B)]
    assert len(pair) == 1
    assert pair["pKd"].iloc[0] == pytest.approx(8.0)
    assert pair["n_measurements"].iloc[0] == 3


def test_decision_5_disagreement_is_reported(raw):
    _, report = clean(raw)
    assert report.pairs_with_repeats == 1
    assert report.pairs_disagreeing_over_1_log == 1
    assert report.max_disagreement_log_units == pytest.approx(6.0)


def test_decision_6_missing_target_id_row_is_kept(raw):
    """The bug this catches: groupby on Target_ID silently drops NaN keys."""
    df, report = clean(raw)
    assert report.rows_missing_target_id == 1
    kept = df[(df.Drug == SMI_1) & (df.Target == SEQ_B)]
    assert len(kept) == 1, "the row with no Target_ID was dropped"
    assert kept["pKd"].iloc[0] == pytest.approx(7.0)


def test_decision_6_protein_key_follows_sequence_not_id(raw):
    df, _ = clean(raw)
    same_seq = df[df.Target == SEQ_B]
    # two different Target_ID values (P2 and missing), one protein
    assert same_seq["Protein_Key"].nunique() == 1
    assert same_seq["Target_ID"].nunique(dropna=False) == 2
    assert protein_key(SEQ_B) == protein_key(SEQ_B.lower())


def test_protein_key_separates_different_sequences():
    assert protein_key(SEQ_A) != protein_key(SEQ_B)
    assert protein_key(SEQ_A) != protein_key(SEQ_A + "W")


def test_no_column_named_Y(raw):
    """Raw Y is nanomolar, the label is a log scale. Reusing the name would let
    code read one as the other without failing."""
    df, _ = clean(raw)
    assert "Y" not in df.columns
    assert "pKd" in df.columns


def test_high_pkd_default_keeps_everything(raw):
    df, report = clean(raw)
    assert report.implausible_pkd_rows == 1
    assert (df["pKd"] > IMPLAUSIBLE_PKD).sum() == 1
    assert report.high_pkd_mode == "keep"


def test_high_pkd_drop_and_cap(raw):
    dropped, _ = clean(raw, high_pkd="drop")
    assert (dropped["pKd"] > IMPLAUSIBLE_PKD).sum() == 0

    capped, _ = clean(raw, high_pkd="cap")
    assert capped["pKd"].max() == pytest.approx(IMPLAUSIBLE_PKD)
    assert len(capped) == len(clean(raw)[0])


def test_decision_7_censored_rows_dropped_by_default(raw):
    df, report = clean(raw)
    assert report.censored_mode == "drop"
    assert report.censored_rows_found == 2
    step = next(s for s in report.steps if s.name == "drop_censored_10um")
    assert step.removed == 2
    # nothing is left sitting on the cut-off
    assert not np.isclose(df["pKd"], 5.0).any()


def test_decision_7_pair_with_only_a_censored_reading_vanishes(raw):
    df, _ = clean(raw)
    assert df[(df.Drug == SMI_1) & (df.Target == SEQ_C)].empty


def test_decision_7_genuine_reading_survives_a_censored_sibling(raw):
    """The reason decision 7 runs BEFORE pairs are collapsed.

    Collapsing first would give median(pKd 5.0, pKd 9.0) = 7.0 for this pair -
    a value nobody measured, pulled toward the screening cut-off.
    """
    df, _ = clean(raw)
    pair = df[(df.Drug == SMI_2) & (df.Target == SEQ_C)]
    assert len(pair) == 1
    assert pair["pKd"].iloc[0] == pytest.approx(9.0)
    assert pair["n_measurements"].iloc[0] == 1


def test_decision_7_keep_reproduces_the_undropped_dataset(raw):
    kept, report = clean(raw, censored="keep")
    dropped, _ = clean(raw, censored="drop")
    assert report.censored_mode == "keep"
    assert int(np.isclose(kept["pKd"], 5.0).sum()) == 1
    assert len(kept) == len(dropped) + 1
    # and the mixed pair's median is now dragged to the midpoint
    mixed = kept[(kept.Drug == SMI_2) & (kept.Target == SEQ_C)]
    assert mixed["pKd"].iloc[0] == pytest.approx(7.0)


def test_censored_mode_is_validated(raw):
    with pytest.raises(ValueError, match="censored must be"):
        clean(raw, censored="maybe")


def test_rejects_a_table_that_is_not_the_raw_format(raw):
    with pytest.raises(ValueError, match="missing columns"):
        clean(raw.rename(columns={"Y": "pKd"}))


def test_every_step_is_recorded(raw):
    _, report = clean(raw)
    names = [s.name for s in report.steps]
    assert names == [
        "raw",
        "drop_identical_rows",
        "drop_non_positive_kd",
        "drop_assay_ceiling",
        "drop_censored_10um",
        "collapse_duplicate_pairs",
        "high_pkd",
    ]
    # the audit trail must be arithmetically consistent
    for step in report.steps:
        assert step.rows_after == step.rows_before - step.removed
