"""Prove the grouping machinery itself is right.

The split tests depend on these groups being correct. If scaffold assignment is
wrong, a scaffold split can be perfectly partitioned and still leak.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dpb.protein_clusters import cluster_sequences, jaccard, kmer_set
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
        founders = protein_table[protein_table["Target_ID"].str.endswith("_0")]
        sequences = list(founders["Target"])
        for i, a in enumerate(sequences):
            for b in sequences[i + 1 :]:
                assert jaccard(kmer_set(a), kmer_set(b)) < 0.1

    def test_family_members_cluster_together(self, protein_table, cluster_of):
        for family, group in protein_table.groupby("true_family"):
            clusters = {cluster_of[pid] for pid in group["Target_ID"]}
            assert len(clusters) == 1, (
                f"family {family!r} split across clusters {clusters}"
            )

    def test_families_land_in_separate_clusters(self, protein_table, cluster_of):
        per_family = {
            family: cluster_of[group["Target_ID"].iloc[0]]
            for family, group in protein_table.groupby("true_family")
        }
        assert len(set(per_family.values())) == len(per_family), (
            f"distinct families merged into one cluster: {per_family}"
        )

    def test_clustering_is_deterministic(self, protein_table: pd.DataFrame):
        mapping = dict(zip(protein_table["Target_ID"], protein_table["Target"]))
        assert cluster_sequences(mapping) == cluster_sequences(mapping)

    def test_clustering_is_order_independent(self, protein_table: pd.DataFrame):
        """Sorted internal order means input dict order must not matter."""
        mapping = dict(zip(protein_table["Target_ID"], protein_table["Target"]))
        reversed_mapping = dict(reversed(list(mapping.items())))
        assert cluster_sequences(mapping) == cluster_sequences(reversed_mapping)

    def test_threshold_one_isolates_distinct_sequences(self, protein_table: pd.DataFrame):
        mapping = dict(zip(protein_table["Target_ID"], protein_table["Target"]))
        clusters = cluster_sequences(mapping, threshold=1.0)
        assert len(set(clusters.values())) == len(mapping)

    def test_invalid_threshold_raises(self, protein_table: pd.DataFrame):
        mapping = dict(zip(protein_table["Target_ID"], protein_table["Target"]))
        with pytest.raises(ValueError):
            cluster_sequences(mapping, threshold=0.0)
