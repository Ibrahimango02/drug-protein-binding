"""A small synthetic dataset with structure we know in advance.

The leakage tests deliberately do NOT use BindingDB. A test that needs a 50,000
row download is a worse test: it is slow, it breaks when a server is down, and
when it fails you cannot tell whether the splitter is wrong or the data changed.

Here we hand-build 24 drugs in 8 known scaffold families and 18 proteins in 6
known sequence families. Because we know which drug belongs to which scaffold,
a passing test is real evidence that the splitter groups correctly - not just
evidence that it ran.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Four scaffold families. Within a family the molecules differ only by the
# length of an alkyl side chain, which Bemis-Murcko strips off, so all three
# members must collapse to one scaffold. Across families the ring cores differ.
DRUG_FAMILIES: dict[str, list[str]] = {
    "benzene": ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"],
    "naphthalene": ["Cc1ccc2ccccc2c1", "CCc1ccc2ccccc2c1", "CCCc1ccc2ccccc2c1"],
    "pyridine": ["Cc1ccncc1", "CCc1ccncc1", "CCCc1ccncc1"],
    "biphenyl": [
        "Cc1ccc(-c2ccccc2)cc1",
        "CCc1ccc(-c2ccccc2)cc1",
        "CCCc1ccc(-c2ccccc2)cc1",
    ],
    "indole": ["Cc1cc2ccccc2[nH]1", "CCc1cc2ccccc2[nH]1", "CCCc1cc2ccccc2[nH]1"],
    "quinoline": ["Cc1ccc2ccccc2n1", "CCc1ccc2ccccc2n1", "CCCc1ccc2ccccc2n1"],
    "furan": ["Cc1ccco1", "CCc1ccco1", "CCCc1ccco1"],
    "piperidine": ["CC1CCNCC1", "CCC1CCNCC1", "CCCC1CCNCC1"],
}

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PROTEIN_FAMILY_NAMES = (
    "kinaseish",
    "proteaseish",
    "receptorish",
    "channelish",
    "transferaseish",
    "reductaseish",
)
MEMBERS_PER_PROTEIN_FAMILY = 3
SEQUENCE_LENGTH = 120
POINT_MUTATIONS = 6

FIXTURE_SEED = 20251222


def _make_protein_families() -> dict[str, str]:
    """Three families of near-identical sequences, distant from each other.

    Each family starts from its own random founder sequence. Members are the
    founder with a handful of point mutations, so they share nearly all their
    3-mers. Different founders share almost none: with 20 letters there are
    8,000 possible 3-mers and only ~118 per sequence, so chance overlap is tiny.
    """
    rng = np.random.default_rng(FIXTURE_SEED)
    sequences: dict[str, str] = {}

    for family in PROTEIN_FAMILY_NAMES:
        founder = list(rng.choice(list(AMINO_ACIDS), size=SEQUENCE_LENGTH))
        for member in range(MEMBERS_PER_PROTEIN_FAMILY):
            variant = founder.copy()
            if member > 0:  # member 0 is the founder itself
                positions = rng.choice(SEQUENCE_LENGTH, size=POINT_MUTATIONS, replace=False)
                for position in positions:
                    variant[position] = rng.choice(list(AMINO_ACIDS))
            sequences[f"{family}_{member}"] = "".join(variant)

    return sequences


@pytest.fixture(scope="session")
def drug_table() -> pd.DataFrame:
    """One row per drug: Drug_ID, SMILES, and the family we built it from."""
    rows = [
        {"Drug_ID": f"{family}_{index}", "Drug": smiles, "true_family": family}
        for family, smiles_list in DRUG_FAMILIES.items()
        for index, smiles in enumerate(smiles_list)
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def protein_table() -> pd.DataFrame:
    """One row per protein: Target_ID, sequence, and its true family."""
    import hashlib

    rows = []
    for index, (pid, sequence) in enumerate(_make_protein_families().items()):
        rows.append(
            {
                # Every third protein deliberately has NO Target_ID, mirroring
                # the 7.4% of real BindingDB rows that carry a sequence but no
                # UniProt accession. The absence of this case in the original
                # fixture is what let the Target_ID keying bug reach main: the
                # partition tests would have caught it immediately.
                "Target_ID": None if index % 3 == 2 else pid,
                "Target": sequence,
                "Protein_Key": hashlib.sha1(sequence.upper().encode()).hexdigest()[:12],
                "true_family": pid.rsplit("_", 1)[0],
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def pairs(drug_table: pd.DataFrame, protein_table: pd.DataFrame) -> pd.DataFrame:
    """Every drug against every protein, with a reproducible dummy label.

    The label is arbitrary: these tests check partitioning, never accuracy.
    """
    rng = np.random.default_rng(FIXTURE_SEED + 1)
    rows = []
    for _, drug in drug_table.iterrows():
        for _, protein in protein_table.iterrows():
            rows.append(
                {
                    "Drug_ID": drug["Drug_ID"],
                    "Drug": drug["Drug"],
                    "Target_ID": protein["Target_ID"],
                    "Target": protein["Target"],
                    "Protein_Key": protein["Protein_Key"],
                    "Y": float(rng.uniform(4.0, 10.0)),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def scaffold_of(drug_table: pd.DataFrame) -> dict[str, str]:
    from dpb.scaffolds import scaffold_groups

    return scaffold_groups(dict(zip(drug_table["Drug_ID"], drug_table["Drug"])))


@pytest.fixture(scope="session")
def cluster_of(protein_table: pd.DataFrame) -> dict[str, int]:
    """Cluster labels for the split tests.

    Deliberately the fast in-process method, not MMseqs2: the split tests care
    only that they are handed *some* valid grouping, and keeping them free of an
    external process keeps the suite at a fraction of a second. MMseqs2 itself is
    tested directly in test_grouping.py.
    """
    from dpb.protein_clusters import cluster_sequences

    return cluster_sequences(dict(zip(protein_table["Protein_Key"], protein_table["Target"])))


@pytest.fixture(scope="session")
def protein_sequences(protein_table: pd.DataFrame) -> dict[str, str]:
    return dict(zip(protein_table["Protein_Key"], protein_table["Target"]))


@pytest.fixture(scope="session")
def mmseqs_cluster_of(protein_sequences: dict[str, str]) -> dict[str, int]:
    """One shared MMseqs2 run for the whole session.

    Each call shells out to WSL, which is slow to start, so tests that need the
    same clustering share this rather than invoking MMseqs2 repeatedly.
    """
    from dpb.protein_clusters import cluster_sequences_mmseqs, mmseqs_available

    if not mmseqs_available():
        pytest.skip("MMseqs2 unavailable")
    return cluster_sequences_mmseqs(protein_sequences)
