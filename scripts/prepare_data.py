"""Clean the raw TDC BindingDB Kd table and write data/bindingdb_kd_clean.tsv.

Run:  python scripts/prepare_data.py              (the decided pipeline)
      python scripts/prepare_data.py --censored keep   (the undropped dataset)
      python scripts/prepare_data.py --high-pkd drop

By default this DROPS rows at exactly Kd = 10,000 nM, the 10 uM screening
cut-off, per the owner's decision of 2026-12-22, and KEEPS the handful of pairs
above pKd 12, which is still undecided.

Prints the row count before and after every cleaning step, so the whole
pipeline is auditable from the terminal. The decisions themselves, and the
reasoning behind each, are documented in dpb/prepare.py and docs/PROJECT_LOG.md.

Outputs (both gitignored - datasets are never committed):
  data/bindingdb_kd_clean.tsv   the cleaned table
  results/cleaning_report.json  every number this script measured
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RAW_PATH = REPO_ROOT / "data" / "bindingdb_kd.tab"
CLEAN_PATH = REPO_ROOT / "data" / "bindingdb_kd_clean.tsv"
REPORT_PATH = REPO_ROOT / "results" / "cleaning_report.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--censored",
        choices=("drop", "keep"),
        default="drop",
        help=(
            "rows at exactly Kd = 10,000 nM (the 10 uM screening cut-off); "
            "default drop, per the owner's decision. 'keep' reproduces the "
            "undropped dataset."
        ),
    )
    parser.add_argument(
        "--high-pkd",
        choices=("keep", "drop", "cap"),
        default="keep",
        help="what to do with pKd > 12 rows; default keep (decision still open)",
    )
    args = parser.parse_args()

    import pandas as pd

    from dpb.prepare import clean

    if not RAW_PATH.exists():
        print(
            f"{RAW_PATH} not found. Run scripts/download_data.py first.",
            file=sys.stderr,
        )
        return 1

    raw = pd.read_csv(RAW_PATH, sep="\t", encoding="utf-8")
    df, report = clean(raw, high_pkd=args.high_pkd, censored=args.censored)

    print(f"{'step':<26} {'before':>9} {'after':>9} {'removed':>9}  note")
    for step in report.steps:
        print(
            f"{step.name:<26} {step.rows_before:>9,} {step.rows_after:>9,} "
            f"{step.removed:>9,}  {step.note}"
        )

    print()
    print(f"pairs kept .................. {report.pairs_total:,}")
    print(f"unique drug structures ...... {df['Drug'].nunique():,}")
    print(f"unique Drug_IDs ............. {df['Drug_ID'].nunique():,}  (splits group on this)")
    print(f"unique proteins (sequence) .. {df['Protein_Key'].nunique():,}")
    print(f"unique Target_IDs ........... {report.unique_target_ids:,}")
    print(f"rows with no Target_ID (raw)  {report.rows_missing_target_id:,}")
    print(f"pairs with repeat measurements {report.pairs_with_repeats:,}")
    print(
        f"  of those, disagreeing >1 log  {report.pairs_disagreeing_over_1_log:,} "
        f"(worst {report.max_disagreement_log_units:.2f} log units)"
    )
    print(
        f"rows at the 10 uM cut-off ... {report.censored_rows_found:,} "
        f"(mode: {report.censored_mode})"
    )
    print(
        f"pairs with pKd > 12 ......... {report.implausible_pkd_rows:,} "
        f"(mode: {report.high_pkd_mode})"
    )
    print(f"pKd range ................... {df['pKd'].min():.3f} to {df['pKd'].max():.3f}")

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, sep="\t", index=False, encoding="utf-8")
    payload = report.to_dict() | {
        "unique_drug_structures": int(df["Drug"].nunique()),
        "unique_drug_ids": int(df["Drug_ID"].nunique()),
        "unique_proteins_by_sequence": int(df["Protein_Key"].nunique()),
        "pkd_min": float(df["pKd"].min()),
        "pkd_max": float(df["pKd"].max()),
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nwrote {CLEAN_PATH}")
    print(f"wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
