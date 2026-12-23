"""Measure the cleaned dataset and plot the label distribution (M0 deliverable).

Run:  python scripts/prepare_data.py && python scripts/compute_stats.py

Writes (both gitignored):
  results/dataset_stats.json      every statistic, for the README to read
  figures/label_distribution.png  the first look at the labels

No number this produces is ever typed into the README by hand - the README
reads this JSON. See CLAUDE.md.
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CLEAN_PATH = REPO_ROOT / "data" / "bindingdb_kd_clean.tsv"
RAW_PATH = REPO_ROOT / "data" / "bindingdb_kd.tab"
STATS_PATH = REPO_ROOT / "results" / "dataset_stats.json"
FIGURE_PATH = REPO_ROOT / "figures" / "label_distribution.png"
#: Report-facing copies. results/ and figures/ are gitignored working output;
#: docs/assets/ is committed, because the README has to be able to read these.
ASSET_FIGURE = REPO_ROOT / "docs" / "assets" / "label_distribution.png"
ASSET_STATS = REPO_ROOT / "docs" / "assets" / "dataset_stats.json"

QUANTILES = (0.01, 0.25, 0.5, 0.75, 0.99)


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    if not CLEAN_PATH.exists():
        print(
            f"{CLEAN_PATH} not found. Run scripts/prepare_data.py first.",
            file=sys.stderr,
        )
        return 1

    df = pd.read_csv(CLEAN_PATH, sep="\t", encoding="utf-8")
    raw_rows = sum(1 for _ in RAW_PATH.open(encoding="utf-8")) - 1

    # "How many drugs?" has two correct answers and they differ by 25 here.
    # Distinct structures is what a fingerprint model sees; distinct Drug_IDs is
    # what the cold-drug splits group on. Both are reported, named, so the M4
    # table cannot quietly pick one and call it "drugs".
    n_drug_smiles = int(df["Drug"].nunique())
    n_drug_ids = int(df["Drug_ID"].nunique())
    n_drugs = n_drug_smiles
    n_proteins = int(df["Protein_Key"].nunique())
    pkd = df["pKd"]

    stats = {
        "tdc_version": version("PyTDC"),
        "dataset": "BindingDB_Kd (TDC, DTI task)",
        "label": "pKd = -log10(Kd in molar), converted from TDC's nM Kd",
        "raw_rows": raw_rows,
        "pairs": int(len(df)),
        "unique_drug_structures": n_drug_smiles,
        "unique_drug_ids": n_drug_ids,
        "unique_proteins_by_sequence": n_proteins,
        "unique_target_ids": int(df["Target_ID"].nunique()),
        "pairs_missing_target_id": int(df["Target_ID"].isna().sum()),
        "identity_audit": {
            "note": (
                "Splits group drugs on Drug_ID and proteins on Protein_Key "
                "(the sequence). These counts say whether either key can put "
                "one entity on both sides of a split."
            ),
            "structures_with_multiple_drug_ids": int(
                (df.groupby("Drug")["Drug_ID"].nunique() > 1).sum()
            ),
            "drug_ids_with_multiple_structures": int(
                (df.groupby("Drug_ID")["Drug"].nunique() > 1).sum()
            ),
            "sequences_with_multiple_target_ids": int(
                (df.groupby("Target")["Target_ID"].nunique() > 1).sum()
            ),
        },
        "possible_pairs": n_drugs * n_proteins,
        "matrix_density": len(df) / (n_drugs * n_proteins),
        "pairs_with_repeat_measurements": int((df["n_measurements"] > 1).sum()),
        "max_measurements_for_one_pair": int(df["n_measurements"].max()),
        "missing_labels": int(pkd.isna().sum()),
        "pkd": {
            "min": float(pkd.min()),
            "max": float(pkd.max()),
            "mean": float(pkd.mean()),
            "std": float(pkd.std()),
            **{f"q{int(q * 100):02d}": float(pkd.quantile(q)) for q in QUANTILES},
        },
        "pairs_above_pkd_12": int((pkd > 12).sum()),
        # Decision 9 kept these: the 100 uM round-decade pile-up. Recorded so
        # the README reads the count instead of quoting it.
        "pairs_at_pkd_4": int((pkd.round(6) == 4.0).sum()),
        "measurements_per_drug": {
            "median": float(df.groupby("Drug").size().median()),
            "max": int(df.groupby("Drug").size().max()),
        },
        "measurements_per_protein": {
            "median": float(df.groupby("Protein_Key").size().median()),
            "max": int(df.groupby("Protein_Key").size().max()),
        },
        "protein_sequence_length": {
            "min": int(df["Target"].str.len().min()),
            "median": float(df["Target"].str.len().median()),
            "max": int(df["Target"].str.len().max()),
        },
    }

    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.hist(pkd, bins=60, color="#3b6ea5", edgecolor="white", linewidth=0.4)
    ax.axvline(
        pkd.median(),
        color="#c2492f",
        linestyle="--",
        linewidth=1.2,
        label=f"median {pkd.median():.2f}",
    )
    ax.set_xlabel("pKd  (higher = binds more tightly)")
    ax.set_ylabel("drug-protein pairs")
    ax.set_title(
        f"BindingDB Kd label distribution - {len(df):,} pairs, "
        f"{n_drugs:,} drugs, {n_proteins:,} proteins"
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ASSET_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH)
    fig.savefig(ASSET_FIGURE)
    ASSET_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    for key in (
        "raw_rows",
        "pairs",
        "unique_drug_structures",
        "unique_drug_ids",
        "unique_proteins_by_sequence",
    ):
        print(f"{key:<30} {stats[key]:,}")
    print(f"{'matrix_density':<30} {stats['matrix_density']:.4%}")
    print(
        f"{'pKd mean/std':<30} {stats['pkd']['mean']:.3f} / {stats['pkd']['std']:.3f}"
    )
    print(f"\nwrote {STATS_PATH}")
    print(f"wrote {FIGURE_PATH}")
    print(f"wrote {ASSET_STATS}")
    print(f"wrote {ASSET_FIGURE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
