"""Leakage proofs for the six split types.

Each strict split makes a promise. These tests try to catch it breaking that
promise. The random split is included as a POSITIVE CONTROL: it is supposed to
leak, and if these tests cannot detect leakage there, they cannot be trusted
when they report none for the strict splits.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dpb.splits import (
    DRUG_ID,
    SPLIT_KINDS,
    PROTEIN_KEY,
    Split,
    build_all_splits,
    build_split,
)

SEED = 20251222
# Pairs are identified by the protein KEY, not Target_ID: Target_ID is missing
# on some rows, so keys built from it collide into one.
PAIR_KEY = [DRUG_ID, PROTEIN_KEY]


def pair_keys(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return set(map(tuple, frame[PAIR_KEY].to_numpy()))


def entities(frame: pd.DataFrame, column: str) -> set[str]:
    return set(frame[column])


def groups(frame: pd.DataFrame, column: str, mapping) -> set:
    return {mapping[value] for value in frame[column]}


@pytest.fixture(scope="module")
def all_splits(pairs, scaffold_of, cluster_of) -> dict[str, Split]:
    return build_all_splits(pairs, SEED, scaffold_of, cluster_of)


# --------------------------------------------------------------------------
# Properties every split must satisfy, leakage aside
# --------------------------------------------------------------------------
class TestPartitionIntegrity:
    @pytest.mark.parametrize("kind", SPLIT_KINDS)
    def test_every_input_pair_appears_exactly_once(self, kind, all_splits, pairs):
        """No pair invented, none lost. Dropped pairs count as accounted for."""
        split = all_splits[kind]
        recovered = pd.concat([split.train, split.valid, split.test, split.dropped])
        assert len(recovered) == len(pairs), (
            f"{kind}: {len(pairs)} pairs in, {len(recovered)} out"
        )
        assert pair_keys(recovered) == pair_keys(pairs)

    @pytest.mark.parametrize("kind", SPLIT_KINDS)
    def test_train_valid_test_share_no_pair(self, kind, all_splits):
        split = all_splits[kind]
        train, valid, test = (
            pair_keys(split.train),
            pair_keys(split.valid),
            pair_keys(split.test),
        )
        assert not train & valid, f"{kind}: pair in both train and valid"
        assert not train & test, f"{kind}: pair in both train and test"
        assert not valid & test, f"{kind}: pair in both valid and test"

    @pytest.mark.parametrize("kind", SPLIT_KINDS)
    def test_no_split_is_empty(self, kind, all_splits):
        """An empty test set would make any metric meaningless."""
        for name, size in all_splits[kind].sizes.items():
            if name != "dropped":
                assert size > 0, f"{kind}: {name} is empty"

    @pytest.mark.parametrize("kind", SPLIT_KINDS)
    def test_same_seed_gives_identical_split(self, kind, pairs, scaffold_of, cluster_of):
        first = build_split(pairs, kind, SEED, scaffold_of, cluster_of)
        second = build_split(pairs, kind, SEED, scaffold_of, cluster_of)
        assert pair_keys(first.test) == pair_keys(second.test)
        assert pair_keys(first.train) == pair_keys(second.train)

    @pytest.mark.parametrize("kind", SPLIT_KINDS)
    def test_different_seed_changes_the_split(self, kind, pairs, scaffold_of, cluster_of):
        first = build_split(pairs, kind, SEED, scaffold_of, cluster_of)
        second = build_split(pairs, kind, SEED + 1, scaffold_of, cluster_of)
        assert pair_keys(first.test) != pair_keys(second.test), (
            f"{kind}: the seed had no effect, so seed-averaged results would be fake"
        )

    def test_only_both_new_discards_pairs(self, all_splits):
        for kind, split in all_splits.items():
            if kind == "both_new":
                assert len(split.dropped) > 0, "both_new must discard crossing pairs"
            else:
                assert len(split.dropped) == 0, f"{kind} should never discard pairs"


# --------------------------------------------------------------------------
# The leakage promises themselves
# --------------------------------------------------------------------------
class TestNoLeakage:
    def test_new_drug_holds_out_every_test_drug(self, all_splits):
        split = all_splits["new_drug"]
        assert not entities(split.test, DRUG_ID) & entities(split.train, DRUG_ID)
        assert not entities(split.test, DRUG_ID) & entities(split.valid, DRUG_ID)
        assert not entities(split.valid, DRUG_ID) & entities(split.train, DRUG_ID)

    def test_new_protein_holds_out_every_test_protein(self, all_splits):
        split = all_splits["new_protein"]
        assert not entities(split.test, PROTEIN_KEY) & entities(split.train, PROTEIN_KEY)
        assert not entities(split.test, PROTEIN_KEY) & entities(split.valid, PROTEIN_KEY)
        assert not entities(split.valid, PROTEIN_KEY) & entities(split.train, PROTEIN_KEY)

    def test_both_new_holds_out_drug_and_protein(self, all_splits):
        split = all_splits["both_new"]
        assert not entities(split.test, DRUG_ID) & entities(split.train, DRUG_ID)
        assert not entities(split.test, PROTEIN_KEY) & entities(split.train, PROTEIN_KEY)
        assert not entities(split.test, DRUG_ID) & entities(split.valid, DRUG_ID)
        assert not entities(split.test, PROTEIN_KEY) & entities(split.valid, PROTEIN_KEY)

    def test_scaffold_split_shares_no_scaffold(self, all_splits, scaffold_of):
        split = all_splits["scaffold"]
        train = groups(split.train, DRUG_ID, scaffold_of)
        valid = groups(split.valid, DRUG_ID, scaffold_of)
        test = groups(split.test, DRUG_ID, scaffold_of)
        assert not test & train, f"scaffold shared by train and test: {test & train}"
        assert not test & valid
        assert not valid & train

    def test_scaffold_split_also_holds_out_the_drugs(self, all_splits):
        """Holding out a scaffold must imply holding out its molecules."""
        split = all_splits["scaffold"]
        assert not entities(split.test, DRUG_ID) & entities(split.train, DRUG_ID)

    def test_protein_cluster_split_shares_no_cluster(self, all_splits, cluster_of):
        split = all_splits["protein_cluster"]
        train = groups(split.train, PROTEIN_KEY, cluster_of)
        valid = groups(split.valid, PROTEIN_KEY, cluster_of)
        test = groups(split.test, PROTEIN_KEY, cluster_of)
        assert not test & train, f"cluster shared by train and test: {test & train}"
        assert not test & valid
        assert not valid & train

    def test_protein_cluster_split_also_holds_out_the_proteins(self, all_splits):
        split = all_splits["protein_cluster"]
        assert not entities(split.test, PROTEIN_KEY) & entities(split.train, PROTEIN_KEY)


# --------------------------------------------------------------------------
# Positive control: the tests above must be capable of FAILING
# --------------------------------------------------------------------------
class TestRandomSplitLeaksOnPurpose:
    def test_random_split_shares_drugs_and_proteins(self, all_splits):
        """If this ever passes as 'clean', the leakage checks are broken."""
        split = all_splits["random"]
        shared_drugs = entities(split.test, DRUG_ID) & entities(split.train, DRUG_ID)
        shared_proteins = entities(split.test, PROTEIN_KEY) & entities(split.train, PROTEIN_KEY)
        assert shared_drugs, "random split should leak drugs; leakage check is suspect"
        assert shared_proteins, "random split should leak proteins; check is suspect"

    def test_random_split_leaks_scaffolds_too(self, all_splits, scaffold_of):
        split = all_splits["random"]
        assert groups(split.test, DRUG_ID, scaffold_of) & groups(
            split.train, DRUG_ID, scaffold_of
        )


# --------------------------------------------------------------------------
# How much data each setup costs us
# --------------------------------------------------------------------------
class TestPairRetention:
    def test_both_new_keeps_fewest_pairs(self, all_splits):
        both_new = all_splits["both_new"].kept_fraction
        for kind, split in all_splits.items():
            if kind != "both_new":
                assert split.kept_fraction == pytest.approx(1.0)
        assert both_new < 1.0

    def test_report_retention(self, all_splits, capsys):
        """Not an assertion - prints the counts M1 asks us to report."""
        with capsys.disabled():
            print(f"\n{'split':<18}{'train':>8}{'valid':>8}{'test':>8}{'dropped':>9}{'kept':>8}")
            for kind in SPLIT_KINDS:
                split = all_splits[kind]
                sizes = split.sizes
                print(
                    f"{kind:<18}{sizes['train']:>8}{sizes['valid']:>8}"
                    f"{sizes['test']:>8}{sizes['dropped']:>9}"
                    f"{split.kept_fraction:>7.0%}"
                )


class TestInputValidation:
    def test_unknown_kind_raises(self, pairs):
        with pytest.raises(ValueError, match="unknown split kind"):
            build_split(pairs, "nonsense", SEED)

    def test_scaffold_split_without_groups_raises(self, pairs):
        with pytest.raises(ValueError, match="scaffold_of"):
            build_split(pairs, "scaffold", SEED)

    def test_protein_cluster_split_without_groups_raises(self, pairs):
        with pytest.raises(ValueError, match="cluster_of"):
            build_split(pairs, "protein_cluster", SEED)

    def test_fractions_must_sum_to_one(self, pairs):
        with pytest.raises(ValueError, match="sum to 1.0"):
            build_split(pairs, "random", SEED, fractions=(0.5, 0.2, 0.2))

    def test_too_few_groups_raises_instead_of_empty_valid(self, pairs, cluster_of):
        """Three scaffolds cannot fill three buckets; that must be an error.

        Caught for real: with only 4 scaffolds the splitter quietly returned an
        empty validation set, which would have disabled tuning without warning.
        """
        one_scaffold_per_third = {
            did: f"scaf_{index % 3}"
            for index, did in enumerate(sorted(pairs[DRUG_ID].unique()))
        }
        with pytest.raises(ValueError, match="empty valid"):
            build_split(
                pairs, "scaffold", SEED, scaffold_of=one_scaffold_per_third,
                fractions=(0.9, 0.05, 0.05),
            )

    def test_missing_protein_key_raises_instead_of_dropping_rows(self, pairs):
        """Regression test for the bug that reached main.

        Proteins were keyed on Target_ID, which is absent on 7.4% of real rows.
        pandas groupby discards NaN keys silently, so those rows vanished from
        every bucket at once. Splitting must refuse the input instead.
        """
        broken = pairs.copy()
        broken.loc[broken.index[:5], PROTEIN_KEY] = None
        with pytest.raises(ValueError, match="no Protein_Key"):
            build_split(broken, "new_protein", SEED)

    def test_missing_drug_id_raises_too(self, pairs):
        broken = pairs.copy()
        broken.loc[broken.index[:5], DRUG_ID] = None
        with pytest.raises(ValueError, match="no Drug_ID"):
            build_split(broken, "both_new", SEED)

    def test_rows_without_target_id_are_still_split(self, pairs):
        """The fixture has proteins with no Target_ID; none may be lost."""
        assert pairs["Target_ID"].isna().any(), "fixture must cover the missing-ID case"
        split = build_split(pairs, "new_protein", SEED)
        total = sum(split.sizes.values())
        assert total == len(pairs), f"{len(pairs) - total} rows disappeared"

    def test_missing_group_for_a_drug_raises(self, pairs):
        partial = {did: "scaf" for did in list(pairs[DRUG_ID].unique())[:-1]}
        with pytest.raises(KeyError, match="no group assigned"):
            build_split(pairs, "scaffold", SEED, scaffold_of=partial)
