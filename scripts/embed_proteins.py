"""Compute one ESM-2 embedding per unique protein, once, and cache it.

Run:  python scripts/embed_proteins.py

This is the expensive step in M3 and it does not depend on the split, the seed
or the model, so it runs once and everything else reads the cache. Roughly six
minutes on this machine for 1,409 sequences.

Writes data/protein_embeddings.npz (gitignored - it is derived data) and
results/embedding_report.json (how many were truncated, and by how much).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CLEAN_PATH = REPO_ROOT / "data" / "bindingdb_kd_clean.tsv"
CACHE_PATH = REPO_ROOT / "data" / "protein_embeddings.npz"
REPORT_PATH = REPO_ROOT / "results" / "embedding_report.json"

TORCH_THREADS = 10


def main() -> int:
    import numpy as np
    import pandas as pd

    from dpb.features import (
        ESM_DIM,
        ESM_MODEL,
        MAX_RESIDUES,
        embed_proteins,
        save_embeddings,
    )

    if not CLEAN_PATH.exists():
        print(f"{CLEAN_PATH} not found. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    df = pd.read_csv(CLEAN_PATH, sep="\t", encoding="utf-8")
    pairs = df.drop_duplicates("Protein_Key")[["Protein_Key", "Target"]]
    keys = pairs["Protein_Key"].tolist()
    sequences = pairs["Target"].tolist()
    lengths = np.array([len(s) for s in sequences])
    too_long = lengths > MAX_RESIDUES

    print(f"model      : {ESM_MODEL} ({ESM_DIM}-dim)")
    print(f"proteins   : {len(sequences):,}")
    print(f"length     : min {lengths.min()}, median {int(np.median(lengths))}, "
          f"max {lengths.max()}")
    print(f"truncated  : {int(too_long.sum()):,} sequences over {MAX_RESIDUES} "
          f"residues ({100 * too_long.mean():.1f}%)")
    if too_long.any():
        lost = lengths[too_long] - MAX_RESIDUES
        print(f"             residues discarded: median {int(np.median(lost)):,}, "
              f"max {int(lost.max()):,}")

    started = time.perf_counter()
    vectors = embed_proteins(sequences, torch_threads=TORCH_THREADS)
    elapsed = time.perf_counter() - started

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_embeddings(CACHE_PATH, keys, vectors)

    report = {
        "model": ESM_MODEL,
        "layer_pooled": "final, mean over residues",
        "dimensions": ESM_DIM,
        "proteins": len(sequences),
        "max_residues": MAX_RESIDUES,
        "truncated_sequences": int(too_long.sum()),
        "truncated_fraction": float(too_long.mean()),
        "residues_discarded_median": (
            float(np.median(lengths[too_long] - MAX_RESIDUES)) if too_long.any() else 0.0
        ),
        "residues_discarded_max": (
            int((lengths[too_long] - MAX_RESIDUES).max()) if too_long.any() else 0
        ),
        "seconds": elapsed,
        "embedding_norm_mean": float(np.linalg.norm(vectors, axis=1).mean()),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\ndone in {elapsed / 60:.1f} min")
    print(f"wrote {CACHE_PATH}")
    print(f"wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
