"""The six test setups, ordered from easiest to hardest.

Every split returns train / valid / test. Tuning happens on valid only; test is
touched once per model at the very end.

  (a) random      - random pairs. The same drug and the same protein appear on
                    both sides. This is the optimistic number, and the one most
                    papers quote.
  (b) new_drug    - no test drug appears in training. Answers: will this work on
                    a molecule we have never measured?
  (c) new_protein - no test protein appears in training. Answers: will this work
                    on a target we have never screened?
  (d) both_new    - neither the drug nor the protein was seen. The honest
                    worst case, and the one that keeps the fewest pairs,
                    because every pair mixing a train entity with a test entity
                    must be thrown away.
  (e) scaffold    - whole Bemis-Murcko scaffolds held out, so test drugs have no
                    close structural cousins in training.
  (f) protein_cluster - whole sequence-similarity clusters held out. NOTE: the
                    clustering is an approximation; see protein_clusters.py.

(b) and (c) are the special case of (e) and (f) where each entity is its own
group, so one grouped-splitting routine implements all four.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Mapping

import numpy as np
import pandas as pd

DRUG_ID = "Drug_ID"

# Proteins are grouped by SEQUENCE, never by Target_ID. 7.4% of raw BindingDB
# rows have no Target_ID while carrying a sequence, and two sequences arrive
# under two IDs each - so keying on the ID both discards rows silently
# (pandas groupby drops NaN keys) and splits one protein into two, which can
# place the same protein in train and test. That is leakage, in the code written
# to prevent it. Protein_Key is a hash of the uppercased sequence, added by
# scripts/prepare_data.py.
PROTEIN_KEY = "Protein_Key"

# Kept for reporting only. NEVER group on this.
TARGET_ID = "Target_ID"

# The cleaned table's label is pKd, a negative log. The raw TDC column is Y, in
# nanomolar. They are deliberately different names: reusing one name would let
# code read a nanomolar value as a log value and get a plausible wrong answer.
LABEL = "pKd"

DEFAULT_FRACTIONS = (0.7, 0.1, 0.2)

SPLIT_KINDS = (
    "random",
    "new_drug",
    "new_protein",
    "both_new",
    "scaffold",
    "protein_cluster",
)


@dataclass(frozen=True)
class Split:
    """One train/valid/test partition, plus whatever had to be discarded."""

    kind: str
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    dropped: pd.DataFrame

    @property
    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "valid": len(self.valid),
            "test": len(self.test),
            "dropped": len(self.dropped),
        }

    @property
    def kept_fraction(self) -> float:
        """Share of the input pairs that survived. Below 1.0 only for both_new."""
        total = sum(self.sizes.values())
        return 0.0 if total == 0 else (total - len(self.dropped)) / total


def _check_fractions(fractions: tuple[float, float, float]) -> None:
    if len(fractions) != 3:
        raise ValueError(f"need exactly 3 fractions, got {len(fractions)}")
    if any(f <= 0 for f in fractions):
        raise ValueError(f"all fractions must be positive, got {fractions}")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1.0, got {sum(fractions)}")


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"dataframe is missing required columns {missing}")


def _validate_non_empty(kind: str, buckets: dict[str, pd.DataFrame], n_groups: int) -> None:
    """Refuse to return a split with an empty train, valid or test set.

    This is not pedantry. An empty validation set would silently disable tuning,
    and an empty test set makes every metric meaningless - both failures would
    otherwise surface much later as a confusing result rather than an error.

    The usual cause is too few groups: you cannot fill three buckets from four
    scaffolds. Real BindingDB has thousands, but a filtered subset might not.
    """
    empty = [name for name, frame in buckets.items() if len(frame) == 0]
    if empty:
        raise ValueError(
            f"{kind} split produced an empty {', '.join(empty)} set. "
            f"Only {n_groups} groups were available to fill 3 buckets. "
            f"Use more groups, or different fractions."
        )


def _require_no_missing_keys(df: pd.DataFrame, column: str) -> None:
    """Refuse to split when the grouping column has missing values.

    pandas groupby discards NaN keys without a word, so a missing key used to
    mean rows vanished from every bucket at once - undetectable downstream.
    """
    missing = int(df[column].isna().sum())
    if missing:
        raise ValueError(
            f"{missing} rows have no {column}, and grouping would discard them "
            f"silently. Build the key for every row before splitting."
        )


def _bucket_groups(
    group_sizes: Mapping[Hashable, int],
    fractions: tuple[float, float, float],
    seed: int,
) -> dict[Hashable, str]:
    """Assign whole groups to train/valid/test, balancing by PAIR count.

    Groups vary wildly in size - one protein may carry thousands of
    measurements, another three - so splitting groups by count would give wildly
    unbalanced pair counts. Instead we shuffle groups with the seed, then hand
    each to whichever split is currently furthest below its target pair count.
    """
    groups = sorted(group_sizes, key=str)  # deterministic order before shuffling
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))

    total = sum(group_sizes.values())
    targets = dict(zip(("train", "valid", "test"), (f * total for f in fractions)))
    running = {"train": 0, "valid": 0, "test": 0}
    assignment: dict[Hashable, str] = {}

    for position in order:
        group = groups[position]
        # Largest remaining deficit wins; ties broken by fixed split order.
        destination = max(("train", "valid", "test"), key=lambda s: targets[s] - running[s])
        assignment[group] = destination
        running[destination] += group_sizes[group]

    return assignment


def random_split(
    df: pd.DataFrame,
    seed: int,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> Split:
    """(a) Split pairs at random. Drugs and proteins recur across all three sets."""
    _check_fractions(fractions)
    rng = np.random.default_rng(seed)
    shuffled = df.iloc[rng.permutation(len(df))]

    n_train = int(round(fractions[0] * len(df)))
    n_valid = int(round(fractions[1] * len(df)))

    return Split(
        kind="random",
        train=shuffled.iloc[:n_train],
        valid=shuffled.iloc[n_train : n_train + n_valid],
        test=shuffled.iloc[n_train + n_valid :],
        dropped=df.iloc[:0],
    )


def grouped_split(
    df: pd.DataFrame,
    entity_col: str,
    seed: int,
    kind: str,
    group_of: Mapping[str, Hashable] | None = None,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> Split:
    """(b, c, e, f) Hold out whole entities, or whole groups of entities.

    group_of=None means each entity is its own group, giving the plain
    cold-drug / cold-protein splits. Supplying a scaffold or cluster map gives
    the grouped variants.
    """
    _check_fractions(fractions)
    _require_columns(df, (entity_col,))
    _require_no_missing_keys(df, entity_col)

    if group_of is None:
        groups = df[entity_col]
    else:
        unknown = set(df[entity_col]) - set(group_of)
        if unknown:
            raise KeyError(
                f"{len(unknown)} {entity_col} values have no group assigned, "
                f"e.g. {sorted(map(str, unknown))[:3]}"
            )
        groups = df[entity_col].map(group_of)

    group_sizes = groups.value_counts().to_dict()
    assignment = _bucket_groups(group_sizes, fractions, seed)
    destination = groups.map(assignment)

    buckets = {
        "train": df[destination == "train"],
        "valid": df[destination == "valid"],
        "test": df[destination == "test"],
    }
    _validate_non_empty(kind, buckets, len(group_sizes))

    return Split(kind=kind, **buckets, dropped=df.iloc[:0])


def both_new_split(
    df: pd.DataFrame,
    seed: int,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> Split:
    """(d) Hold out drugs and proteins at once.

    Drugs and proteins are bucketed independently, then a pair survives only if
    its drug and its protein landed in the SAME bucket. A pair joining a
    training drug to a test protein belongs in neither set and is discarded -
    which is why this split keeps far fewer pairs than the others. The count is
    reported rather than hidden.
    """
    _check_fractions(fractions)
    _require_columns(df, (DRUG_ID, PROTEIN_KEY))
    _require_no_missing_keys(df, DRUG_ID)
    _require_no_missing_keys(df, PROTEIN_KEY)

    drug_assignment = _bucket_groups(df[DRUG_ID].value_counts().to_dict(), fractions, seed)
    # A different seed for proteins, so drug and protein bucketing are independent.
    protein_assignment = _bucket_groups(
        df[PROTEIN_KEY].value_counts().to_dict(), fractions, seed + 9973
    )

    drug_dest = df[DRUG_ID].map(drug_assignment)
    protein_dest = df[PROTEIN_KEY].map(protein_assignment)
    agree = drug_dest == protein_dest

    buckets = {
        name: df[agree & (drug_dest == name)] for name in ("train", "valid", "test")
    }
    _validate_non_empty(
        "both_new", buckets, min(len(drug_assignment), len(protein_assignment))
    )

    return Split(kind="both_new", **buckets, dropped=df[~agree])


def build_split(
    df: pd.DataFrame,
    kind: str,
    seed: int,
    scaffold_of: Mapping[str, str] | None = None,
    cluster_of: Mapping[str, int] | None = None,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> Split:
    """Build one split by name. Raises if a grouped kind lacks its group map."""
    if kind == "random":
        return random_split(df, seed, fractions)
    if kind == "new_drug":
        return grouped_split(df, DRUG_ID, seed, kind, None, fractions)
    if kind == "new_protein":
        return grouped_split(df, PROTEIN_KEY, seed, kind, None, fractions)
    if kind == "both_new":
        return both_new_split(df, seed, fractions)
    if kind == "scaffold":
        if scaffold_of is None:
            raise ValueError("the scaffold split needs scaffold_of")
        return grouped_split(df, DRUG_ID, seed, kind, scaffold_of, fractions)
    if kind == "protein_cluster":
        if cluster_of is None:
            raise ValueError("the protein_cluster split needs cluster_of")
        return grouped_split(df, PROTEIN_KEY, seed, kind, cluster_of, fractions)
    raise ValueError(f"unknown split kind {kind!r}; expected one of {SPLIT_KINDS}")


def build_all_splits(
    df: pd.DataFrame,
    seed: int,
    scaffold_of: Mapping[str, str],
    cluster_of: Mapping[str, int],
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> dict[str, Split]:
    """All six splits, keyed by kind, in easiest-to-hardest order."""
    return {
        kind: build_split(df, kind, seed, scaffold_of, cluster_of, fractions)
        for kind in SPLIT_KINDS
    }
