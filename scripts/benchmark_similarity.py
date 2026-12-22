"""Measure alignment against 3-mer similarity, so the choice is evidence-based.

Run:  python scripts/benchmark_similarity.py

The brief requires the protein-similarity measure for the nearest-neighbour
baseline to be benchmarked and the choice documented, rather than assumed. Two
questions decide it:

  1. SPEED. How long does each measure take per protein pair, and how many pairs
     does the baseline actually need?
  2. AGREEMENT. Does the cheap measure rank protein pairs the way the expensive
     one does? If it does, little is lost by taking it.

Alignment here is a pure-Python/numpy Needleman-Wunsch, because no alignment
library is installed (Biopython is absent from the pinned requirements). That
makes the timing a fair measure of THIS environment, and the script says so
rather than pretending it is the best achievable - a C implementation such as
parasail is roughly two orders of magnitude faster, and the extrapolation below
reports both.

Writes results/similarity_benchmark.json.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CLEAN_PATH = REPO_ROOT / "data" / "bindingdb_kd_clean.tsv"
OUT_PATH = REPO_ROOT / "results" / "similarity_benchmark.json"

SAMPLE_PAIRS = 40
SEED = 20251222

#: A fast C alignment library (parasail, SSW) is typically ~100x a pure-Python
#: dynamic program. Used only to report an optimistic extrapolation alongside
#: the measured one, and labelled as an assumption wherever it is printed.
C_LIBRARY_SPEEDUP = 100.0


def main() -> int:
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    from dpb.similarity import (
        MATCH,
        cosine_matrix,
        kmer_matrix,
        needleman_wunsch_score,
    )

    if not CLEAN_PATH.exists():
        print(f"{CLEAN_PATH} not found. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    df = pd.read_csv(CLEAN_PATH, sep="\t", encoding="utf-8")
    sequences = sorted(df["Target"].unique())
    n = len(sequences)
    print(f"unique protein sequences: {n:,}")

    # --- 3-mer: time the whole matrix, because that is how it is used --------
    t0 = time.perf_counter()
    rows = kmer_matrix(sequences)
    kmer_sims = cosine_matrix(rows, rows)
    kmer_seconds = time.perf_counter() - t0
    print(f"3-mer, full {n}x{n} matrix: {kmer_seconds:.2f} s")

    # --- alignment: time a sample, then extrapolate --------------------------
    rng = random.Random(SEED)
    pairs = [
        (rng.randrange(n), rng.randrange(n))
        for _ in range(SAMPLE_PAIRS)
    ]
    align_scores, kmer_scores, lengths = [], [], []
    t0 = time.perf_counter()
    for i, j in pairs:
        a, b = sequences[i], sequences[j]
        score = needleman_wunsch_score(a, b)
        # normalise to roughly [0, 1] so it is comparable with a cosine
        align_scores.append(score / (MATCH * min(len(a), len(b))))
        kmer_scores.append(float(kmer_sims[i, j]))
        lengths.append(min(len(a), len(b)))
    align_seconds = time.perf_counter() - t0
    per_pair = align_seconds / SAMPLE_PAIRS

    full_matrix_pairs = n * (n - 1) / 2
    measured_hours = per_pair * full_matrix_pairs / 3600
    optimistic_hours = measured_hours / C_LIBRARY_SPEEDUP

    agreement = spearmanr(align_scores, kmer_scores)

    # Random pairs are almost all unrelated proteins, so a correlation over them
    # is mostly noise-floor against noise-floor. The baseline never uses those -
    # it only ever ranks a test protein's CLOSEST training proteins. So measure
    # agreement again on pairs the 3-mer measure calls similar, which is the
    # regime that actually decides predictions.
    triu = np.triu_indices(n, k=1)
    flat = kmer_sims[triu]
    cutoff = float(np.quantile(flat, 0.999))
    near = np.flatnonzero(flat >= cutoff)
    rng_np = np.random.default_rng(SEED)
    chosen = rng_np.choice(near, size=min(SAMPLE_PAIRS, near.size), replace=False)
    near_align, near_kmer = [], []
    t0 = time.perf_counter()
    for idx in chosen:
        i, j = int(triu[0][idx]), int(triu[1][idx])
        a, b = sequences[i], sequences[j]
        near_align.append(
            needleman_wunsch_score(a, b) / (MATCH * min(len(a), len(b)))
        )
        near_kmer.append(float(kmer_sims[i, j]))
    near_seconds = time.perf_counter() - t0
    near_agreement = spearmanr(near_align, near_kmer)

    print(f"alignment, {SAMPLE_PAIRS} sampled pairs: {align_seconds:.2f} s "
          f"({per_pair * 1000:.1f} ms/pair, median shorter length {int(np.median(lengths))})")
    print(f"full {int(full_matrix_pairs):,}-pair matrix would take "
          f"{measured_hours:.1f} h here, ~{optimistic_hours:.2f} h with a C library")
    print(f"Spearman(alignment, 3-mer), random pairs: {agreement.statistic:.3f} "
          f"(p={agreement.pvalue:.2g})")
    print(f"Spearman(alignment, 3-mer), top-0.1% similar pairs: "
          f"{near_agreement.statistic:.3f} (p={near_agreement.pvalue:.2g}, "
          f"n={len(near_align)}, {near_seconds:.1f} s)")
    print(f"mean normalised alignment score: random {np.mean(align_scores):.3f} "
          f"vs near {np.mean(near_align):.3f}")

    speed_ratio = (per_pair * full_matrix_pairs) / kmer_seconds
    payload = {
        "unique_sequences": n,
        "sample_pairs": SAMPLE_PAIRS,
        "seed": SEED,
        "kmer_full_matrix_seconds": kmer_seconds,
        "alignment_seconds_per_pair": per_pair,
        "alignment_full_matrix_hours_measured": measured_hours,
        "alignment_full_matrix_hours_with_c_library": optimistic_hours,
        "assumed_c_library_speedup": C_LIBRARY_SPEEDUP,
        "speed_ratio_alignment_over_kmer": speed_ratio,
        "spearman_alignment_vs_kmer_random_pairs": float(agreement.statistic),
        "spearman_pvalue_random_pairs": float(agreement.pvalue),
        "spearman_alignment_vs_kmer_near_pairs": float(near_agreement.statistic),
        "spearman_pvalue_near_pairs": float(near_agreement.pvalue),
        "near_pairs_sampled": len(near_align),
        "near_pair_kmer_cutoff": cutoff,
        "mean_normalised_alignment_random": float(np.mean(align_scores)),
        "mean_normalised_alignment_near": float(np.mean(near_align)),
        "alignment_implementation": (
            "pure Python/numpy Needleman-Wunsch in dpb.similarity; no alignment "
            "library is installed in the pinned environment"
        ),
        "note": (
            "The C-library figure is an assumption (100x), not a measurement. "
            "Even at that speed the full matrix costs orders of magnitude more "
            "than the 3-mer alternative, which the 30-minute-per-step budget in "
            "the brief does not allow."
        ),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
