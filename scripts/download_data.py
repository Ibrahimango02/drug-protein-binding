"""Download the BindingDB Kd dataset from Therapeutics Data Commons (TDC).

Run:  python scripts/download_data.py

Why this script exists instead of a one-line `DTI(name='BindingDB_Kd')` call:

1. `tdc.multi_pred` cannot be imported on Python 3.12. Its __init__ eagerly
   imports single-cell code that needs `tiledbsoma` (a C++ package with no
   Windows/py3.12 wheel). We therefore call TDC's own downloader directly,
   which is the exact same code path and the exact same source file.

2. TDC does NOT validate what it downloads. When Harvard Dataverse returns an
   HTTP error, TDC happily writes the error page to disk as the "dataset" and
   reports success. We hit a real 504 page saved as a 132-byte .tab file. This
   script checks the payload and fails loudly instead.

The data is written to data/ which is gitignored - datasets are never committed.
"""

from __future__ import annotations

import sys
from importlib.metadata import version
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATASET = "bindingdb_kd"

# A real BindingDB Kd table is tens of MB. Anything tiny is an error page.
MIN_PLAUSIBLE_BYTES = 1_000_000
# The raw TDC .tab uses its generic multi-prediction header. The friendly names
# (Drug_ID, Drug, Target_ID, Target, Y) are applied later by tdc's DTI class,
# which we deliberately do not import - see the module docstring.
#   ID1 = Drug_ID, X1 = Drug (SMILES), ID2 = Target_ID, X2 = Target (sequence)
EXPECTED_COLUMNS = {"ID1", "X1", "ID2", "X2", "Y"}


class DownloadError(RuntimeError):
    """Raised when the downloaded file is not the dataset we asked for."""


def _fail(msg: str) -> None:
    raise DownloadError(msg)


def download() -> Path:
    from tdc.utils.load import download_wrapper

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"TDC version : {version('PyTDC')}")
    print(f"Dataset     : {DATASET}")
    print(f"Destination : {DATA_DIR}")

    download_wrapper(DATASET, str(DATA_DIR), [DATASET])

    path = DATA_DIR / f"{DATASET}.tab"
    if not path.exists():
        _fail(f"TDC reported success but {path} does not exist.")
    return path


def validate(path: Path) -> None:
    """Prove the file is the dataset, not an HTML error page or a truncated read."""
    size = path.stat().st_size
    head = path.read_bytes()[:400].lstrip().lower()

    if head.startswith(b"<"):
        snippet = head[:200].decode("utf-8", "replace")
        _fail(
            f"{path.name} contains HTML, not data ({size} bytes). Harvard "
            f"Dataverse returned an error page and TDC saved it.\n"
            f"  First bytes: {snippet}\n"
            f"  Delete the file and retry when Dataverse is healthy. Check with:\n"
            f"  curl -o /dev/null -w '%{{http_code}}' https://dataverse.harvard.edu/api/info/version"
        )

    if size < MIN_PLAUSIBLE_BYTES:
        _fail(
            f"{path.name} is only {size} bytes, far below the {MIN_PLAUSIBLE_BYTES} "
            f"byte floor for this dataset. Treating as a failed/truncated download."
        )

    import pandas as pd

    df = pd.read_csv(path, sep="\t")
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        _fail(
            f"{path.name} parsed but is missing expected columns {sorted(missing)}.\n"
            f"  Found: {list(df.columns)}"
        )
    if df.empty:
        _fail(f"{path.name} parsed but contains zero rows.")

    print(f"\nOK  {path.name}")
    print(f"    {size:,} bytes")
    print(f"    {len(df):,} rows x {len(df.columns)} columns")
    print(f"    columns: {list(df.columns)}")


def main() -> int:
    try:
        validate(download())
    except DownloadError as exc:
        print(f"\nDOWNLOAD FAILED\n{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
