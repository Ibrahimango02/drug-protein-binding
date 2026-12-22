"""Prove the grouping machinery itself is right.

The split tests depend on these groups being correct. If scaffold assignment is
wrong, a scaffold split can be perfectly partitioned and still leak.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dpb.protein_clusters import (
    MMseqsUnavailableError,
    cluster_proteins,
    cluster_sequences,
    cluster_sequences_mmseqs,
    jaccard,
    kmer_set,
    mmseqs_available,
    mmseqs_description,
)
from dpb.scaffolds import ACYCLIC, InvalidSmilesError, murcko_scaffold, scaffold_groups


class TestScaffolds:
    def test_side_chains_are_stripped_within_a_family(self, drug_table: pd.DataFrame):
        """Every member of a built family must collapse to ONE scaffold."""
        for family, group in drug_table.groupby("true_family"):
            scaffolds = {murcko_scaffold(s) for s in group["Drug"]}
            assert len(scaffolds) == 1, (
                f"family {family!r} should share one scaffold, got {scaffolds}"
            )

    def test_different_families_have_different_scaffolds(self, drug_table: pd.DataFrame):
        by_family = {
            family: murcko_scaffold(group["Drug"].iloc[0])
            for family, group in drug_table.groupby("true_family")
        }
        assert len(set(by_family.values())) == len(by_family), (
            f"families collided onto one scaffold: {by_family}"
        )

    def test_benzene_family_scaffold_is_benzene(self):
        assert murcko_scaffold("CCCc1ccccc1") == "c1ccccc1"

    def test_acyclic_molecule_is_labelled_not_blank(self):
        assert murcko_scaffold("CCCCO") == ACYCLIC

    def test_unparseable_smiles_raises(self):
        with pytest.raises(InvalidSmilesError):
            murcko_scaffold("not_a_molecule(((")

    def test_scaffold_groups_names_the_offending_drug(self):
        with pytest.raises(InvalidSmilesError, match="DRUG_BAD"):
            scaffold_groups({"DRUG_OK": "c1ccccc1", "DRUG_BAD": "xyz((("})

    def test_scaffold_groups_covers_every_drug(self, drug_table, scaffold_of):
        assert set(scaffold_of) == set(drug_table["Drug_ID"])


class TestProteinClustering:
    def test_identical_sequences_score_one(self):
        seq = "ACDEFGHIKLMNPQRSTVWY"
        assert jaccard(kmer_set(seq), kmer_set(seq)) == 1.0

    def test_unrelated_sequences_score_low(self, protein_table: pd.DataFrame):
        founders = protein_table[protein_table["true_family"].notna() & protein_table["Protein_Key"].isin(
            protein_table.groupby("true_family")["Protein_Key"].first()
        )]
        sequences = list(founders["Target"])
        for i, a in enumerate(sequences):
            for b in sequences[i + 1 :]:
                assert jaccard(kmer_set(a), kmer_set(b)) < 0.1

    def test_family_members_cluster_together(self, protein_table, cluster_of):
        for family, group in protein_table.groupby("true_family"):
            clusters = {cluster_of[pid] for pid in group["Protein_Key"]}
            assert len(clusters) == 1, (
                f"family {family!r} split across clusters {clusters}"
            )

    def test_families_land_in_separate_clusters(self, protein_table, cluster_of):
        per_family = {
            family: cluster_of[group["Protein_Key"].iloc[0]]
            for family, group in protein_table.groupby("true_family")
        }
        assert len(set(per_family.values())) == len(per_family), (
            f"distinct families merged into one cluster: {per_family}"
        )

    def test_clustering_is_deterministic(self, protein_table: pd.DataFrame):
        mapping = dict(zip(protein_table["Protein_Key"], protein_table["Target"]))
        assert cluster_sequences(mapping) == cluster_sequences(mapping)

    def test_clustering_is_order_independent(self, protein_table: pd.DataFrame):
        """Sorted internal order means input dict order must not matter."""
        mapping = dict(zip(protein_table["Protein_Key"], protein_table["Target"]))
        reversed_mapping = dict(reversed(list(mapping.items())))
        assert cluster_sequences(mapping) == cluster_sequences(reversed_mapping)

    def test_threshold_one_isolates_distinct_sequences(self, protein_table: pd.DataFrame):
        mapping = dict(zip(protein_table["Protein_Key"], protein_table["Target"]))
        clusters = cluster_sequences(mapping, threshold=1.0)
        assert len(set(clusters.values())) == len(mapping)

    def test_invalid_threshold_raises(self, protein_table: pd.DataFrame):
        mapping = dict(zip(protein_table["Protein_Key"], protein_table["Target"]))
        with pytest.raises(ValueError):
            cluster_sequences(mapping, threshold=0.0)


needs_mmseqs = pytest.mark.skipif(
    not mmseqs_available(), reason=f"MMseqs2 unavailable ({mmseqs_description()})"
)


@pytest.mark.slow
class TestMMseqsClustering:
    """Real alignment-based clustering, skipped cleanly when MMseqs2 is absent."""

    @needs_mmseqs
    def test_recovers_the_built_families(self, protein_table, mmseqs_cluster_of):
        """The strongest check available: we know the true answer is 6 families."""
        for family, group in protein_table.groupby("true_family"):
            clusters = {mmseqs_cluster_of[pid] for pid in group["Protein_Key"]}
            assert len(clusters) == 1, f"MMseqs2 split family {family!r}: {clusters}"

        n_families = protein_table["true_family"].nunique()
        assert len(set(mmseqs_cluster_of.values())) == n_families

    @needs_mmseqs
    def test_every_protein_is_assigned(self, protein_sequences, mmseqs_cluster_of):
        assert set(mmseqs_cluster_of) == set(protein_sequences)

    @needs_mmseqs
    def test_labels_are_stable_across_runs(self, protein_sequences, mmseqs_cluster_of):
        """A second run must reproduce the first exactly."""
        assert cluster_sequences_mmseqs(protein_sequences) == mmseqs_cluster_of

    @needs_mmseqs
    def test_ids_with_awkward_characters_survive(self):
        """Surrogate FASTA names must protect IDs containing spaces or pipes."""
        mapping = {
            "sp|P001|WEIRD NAME": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY" * 2,
            "another id": "WYTVSRQPNMLKIHGFEDCAWYTVSRQPNMLKIHGFEDCA" * 2,
        }
        assignment = cluster_sequences_mmseqs(mapping)
        assert set(assignment) == set(mapping)

    @needs_mmseqs
    def test_approximation_and_mmseqs_agree_on_this_fixture(
        self, protein_sequences, mmseqs_cluster_of
    ):
        """Both must recover the same families here, by construction.

        Agreement on a fixture this clean says nothing about agreement on real
        BindingDB sequences, where indels and remote homologs are the hard part.
        """
        approximate = cluster_sequences(protein_sequences)
        exact = mmseqs_cluster_of

        def partition(assignment):
            groups: dict[int, frozenset[str]] = {}
            for pid, label in assignment.items():
                groups.setdefault(label, set()).add(pid)
            return {frozenset(members) for members in groups.values()}

        assert partition(approximate) == partition(exact)


@pytest.mark.slow
class TestClusterProteinsEntryPoint:
    def test_auto_picks_the_best_available_method(self, protein_sequences):
        """One MMseqs2 run covering both the method choice and the flag."""
        result = cluster_proteins(protein_sequences, method="auto")
        if mmseqs_available():
            assert result.method == "mmseqs"
            assert not result.is_approximation
            assert "APPROXIMATION" not in result.details
        else:
            assert result.method == "kmer"
            assert result.is_approximation

    def test_kmer_is_flagged_as_an_approximation(self, protein_sequences):
        result = cluster_proteins(protein_sequences, method="kmer")
        assert result.is_approximation
        assert "APPROXIMATION" in result.details

    def test_explicit_mmseqs_never_silently_downgrades(self, protein_sequences, monkeypatch):
        """method='mmseqs' must raise, not quietly fall back to the approximation."""
        monkeypatch.setattr("dpb.protein_clusters.mmseqs_available", lambda: False)
        with pytest.raises(MMseqsUnavailableError):
            cluster_proteins(protein_sequences, method="mmseqs")

    def test_unknown_method_raises(self, protein_sequences):
        with pytest.raises(ValueError, match="auto, mmseqs or kmer"):
            cluster_proteins(protein_sequences, method="blast")

    def test_records_cluster_count(self, protein_table, protein_sequences):
        result = cluster_proteins(protein_sequences, method="kmer")
        assert result.n_clusters == protein_table["true_family"].nunique()
