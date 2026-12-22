"""Turn the raw TDC BindingDB Kd table into the cleaned table everything else uses.

The raw file is `data/bindingdb_kd.tab` as TDC writes it: columns ID1, X1, ID2,
X2, Y, where Y is the dissociation constant Kd in **nanomolar**. The unit is not
an inference from the value range - it is what TDC's own converter asserts, in
`tdc/utils/label.py::convert_y_unit`, whose only supported source unit is 'nM'.

Six cleaning decisions are applied, in this order. The order matters: the zero
and ceiling rows are removed *before* the log conversion so that the conversion
needs no numerical guard, which is what lets us drop TDC's pseudocount.

  1. Drop byte-identical duplicate rows. Repeat records of the same measurement
     carry no information and would bias any per-pair average toward whichever
     measurement happens to be recorded most often.
  2. Drop rows with Kd <= 0. pKd is undefined there.
  3. Drop rows at the assay ceiling (Kd >= 1e7 nM = 10 mM). These are
     right-censored: the finding is "no binding detected, weaker than 10 mM",
     not "the Kd is exactly 10 mM". Training on the latter teaches a number
     nobody measured.
  4. Convert to pKd = -log10(Kd * 1e-9), computed directly.
     NOT via tdc.utils.label.convert_y_unit, which computes
         -log10(Kd * 1e-9 + 1e-10)
     The 1e-10 pseudocount exists only to stop Kd=0 producing an infinity. With
     steps 2 and 3 done there is nothing left to guard, and the pseudocount is
     not free: it shifts 4,680 rows of this file by more than 0.01 pKd and 783
     by more than 0.1, and it hard-caps pKd at exactly 10.0, compressing the
     entire high-affinity tail toward that ceiling. See the project log.
  5. Collapse remaining duplicate pairs by the MEDIAN of pKd. Median, not mean,
     because conflicting measurements of one pair span up to 5.5e6-fold in this
     file and a single outlier drags a mean anywhere. In pKd space, not raw nM,
     because affinity is log-distributed; the mean of 1 nM and 1000 nM is 500 nM
     in linear space, which is not a representative value of either.
  6. Identify a protein by its SEQUENCE, not by Target_ID. 4,938 rows of this
     file have no Target_ID at all while carrying a perfectly good sequence, and
     pandas' groupby silently discards rows with a missing key - so grouping on
     Target_ID loses 7% of the data without saying so, and the same protein can
     land in both train and test. Target_ID is kept alongside, for reporting.

A seventh question - what to do about 13 rows whose pKd exceeds 12, up to 15.0
(Kd = 1 femtomolar), which is tighter than affinities are generally measured -
is deliberately NOT decided here. `high_pkd` defaults to "keep" so that nothing
is removed on a hunch. See the project log; the owner has not ruled on it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

RAW_COLUMNS = ("ID1", "X1", "ID2", "X2", "Y")

#: Kd at or above this (nM) is the assay ceiling: "no binding detected".
CEILING_NM = 1e7

#: pKd above this is physically implausible; used only for *reporting*.
IMPLAUSIBLE_PKD = 12.0

HighPkd = Literal["keep", "drop", "cap"]


@dataclass
class Step:
    """One cleaning step and what it cost, so the pipeline is auditable."""

    name: str
    rows_before: int
    rows_after: int
    note: str = ""

    @property
    def removed(self) -> int:
        return self.rows_before - self.rows_after


@dataclass
class Report:
    """Everything the cleaning measured. Numbers for the log come from here."""

    steps: list[Step] = field(default_factory=list)
    pairs_total: int = 0
    pairs_with_repeats: int = 0
    pairs_disagreeing_over_1_log: int = 0
    max_disagreement_log_units: float = 0.0
    rows_missing_target_id: int = 0
    unique_sequences: int = 0
    unique_target_ids: int = 0
    implausible_pkd_rows: int = 0
    high_pkd_mode: str = "keep"

    def to_dict(self) -> dict:
        return {
            "steps": [
                {
                    "name": s.name,
                    "rows_before": s.rows_before,
                    "rows_after": s.rows_after,
                    "removed": s.removed,
                    "note": s.note,
                }
                for s in self.steps
            ],
            "pairs_total": self.pairs_total,
            "pairs_with_repeats": self.pairs_with_repeats,
            "pairs_disagreeing_over_1_log": self.pairs_disagreeing_over_1_log,
            "max_disagreement_log_units": self.max_disagreement_log_units,
            "rows_missing_target_id": self.rows_missing_target_id,
            "unique_sequences": self.unique_sequences,
            "unique_target_ids": self.unique_target_ids,
            "implausible_pkd_rows": self.implausible_pkd_rows,
            "high_pkd_mode": self.high_pkd_mode,
        }


def protein_key(sequence: str) -> str:
    """A stable identifier for a protein, derived from its sequence alone.

    Sequence, not Target_ID, is the identity used for grouping - see decision 6.
    A hash keeps the key short and makes it obvious it is not a UniProt ID.
    """
    return hashlib.sha1(sequence.strip().upper().encode("ascii")).hexdigest()[:12]


def kd_nm_to_pkd(kd_nm: "pd.Series | np.ndarray") -> np.ndarray:
    """pKd = -log10(Kd in molar). Requires Kd > 0; see decision 4."""
    kd = np.asarray(kd_nm, dtype=float)
    if np.any(kd <= 0):
        raise ValueError(
            "kd_nm_to_pkd received a non-positive Kd. Drop those rows first "
            "(decision 2) rather than adding a pseudocount."
        )
    return -np.log10(kd * 1e-9)


def clean(raw: pd.DataFrame, high_pkd: HighPkd = "keep") -> tuple[pd.DataFrame, Report]:
    """Apply the six cleaning decisions. Returns the cleaned table and a report.

    The returned table's label column is named ``pKd``, and there is deliberately
    no column called ``Y``: raw ``Y`` is nanomolar and the cleaned label is a log
    scale, so anything still expecting ``Y`` should fail loudly here rather than
    silently read pKd as a concentration.
    """
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"raw table is missing columns {sorted(missing)}")

    report = Report(high_pkd_mode=high_pkd)
    report.rows_missing_target_id = int(raw["ID2"].isna().sum())
    report.unique_sequences = int(raw["X2"].nunique())
    report.unique_target_ids = int(raw["ID2"].nunique())

    df = raw
    n = len(df)
    report.steps.append(Step("raw", n, n, "as TDC wrote it"))

    # 1. byte-identical repeat records
    df = df.drop_duplicates()
    report.steps.append(
        Step("drop_identical_rows", n, len(df), "all five columns equal")
    )
    n = len(df)

    # 2. Kd <= 0, where pKd does not exist
    df = df[df["Y"] > 0]
    report.steps.append(Step("drop_non_positive_kd", n, len(df), "pKd undefined"))
    n = len(df)

    # 3. assay ceiling, right-censored
    df = df[df["Y"] < CEILING_NM]
    report.steps.append(
        Step("drop_assay_ceiling", n, len(df), f"Kd >= {CEILING_NM:.0e} nM")
    )
    n = len(df)

    # 4. convert, directly
    df = df.assign(pKd=kd_nm_to_pkd(df["Y"]), Protein_Key=df["X2"].map(protein_key))

    # 5. collapse duplicate pairs by median pKd, keyed by sequence (decision 6)
    grouped = df.groupby(["Protein_Key", "X1"], sort=False)
    spread = grouped["pKd"].agg(["size", "min", "max"])
    repeats = spread[spread["size"] > 1]
    report.pairs_with_repeats = int(len(repeats))
    report.pairs_disagreeing_over_1_log = int(
        ((repeats["max"] - repeats["min"]) > 1.0).sum()
    )
    report.max_disagreement_log_units = (
        float((repeats["max"] - repeats["min"]).max()) if len(repeats) else 0.0
    )

    clean_df = (
        grouped.agg(
            Drug_ID=("ID1", "first"),
            Drug=("X1", "first"),
            Target_ID=("ID2", "first"),
            Target=("X2", "first"),
            pKd=("pKd", "median"),
            n_measurements=("pKd", "size"),
        )
        .reset_index(drop=True)
        .loc[
            :,
            [
                "Drug_ID",
                "Drug",
                "Target_ID",
                "Target",
                "pKd",
                "n_measurements",
            ],
        ]
    )
    clean_df.insert(4, "Protein_Key", clean_df["Target"].map(protein_key))
    report.steps.append(
        Step("collapse_duplicate_pairs", n, len(clean_df), "median pKd per pair")
    )
    report.pairs_total = len(clean_df)

    # The open seventh decision. Default keeps every row.
    report.implausible_pkd_rows = int((clean_df["pKd"] > IMPLAUSIBLE_PKD).sum())
    n = len(clean_df)
    if high_pkd == "drop":
        clean_df = clean_df[clean_df["pKd"] <= IMPLAUSIBLE_PKD]
        report.steps.append(
            Step("high_pkd", n, len(clean_df), f"dropped pKd > {IMPLAUSIBLE_PKD}")
        )
    elif high_pkd == "cap":
        clean_df = clean_df.assign(pKd=clean_df["pKd"].clip(upper=IMPLAUSIBLE_PKD))
        report.steps.append(
            Step("high_pkd", n, len(clean_df), f"capped at pKd {IMPLAUSIBLE_PKD}")
        )
    elif high_pkd == "keep":
        report.steps.append(Step("high_pkd", n, len(clean_df), "kept, undecided"))
    else:
        raise ValueError(f"high_pkd must be keep/drop/cap, got {high_pkd!r}")

    return clean_df.reset_index(drop=True), report
