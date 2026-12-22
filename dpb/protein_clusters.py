"""Grouping proteins by sequence similarity.

Holding out individual proteins is not strict enough. Many proteins in BindingDB
are close relatives - different kinases, or the same target from another species
- so a model can see a protein's near-twin in training and look better than it
is. Grouping proteins into similarity clusters and holding out whole clusters
closes that gap.

                        *** THIS IS AN APPROXIMATION ***

The intended tool is MMseqs2, which clusters by true sequence alignment. MMseqs2
does not install easily on this machine: it is absent from PATH, there is no
conda/mamba, and it has no PyPI package (upstream ships Linux/macOS binaries).

What we do instead: greedy incremental clustering on 3-mer Jaccard similarity.
Each sequence is reduced to its set of length-3 subsequences, and similarity is
the ratio of shared to total 3-mers.

How this differs from real alignment, and why it matters:

  - No gaps. An insertion or deletion shifts every downstream 3-mer, so this
    measure understates the similarity of sequences that are genuinely related
    but differ by an indel.
  - No substitution matrix. Alignment knows that leucine substituting for
    isoleucine is conservative; 3-mer matching treats every mismatch alike.
  - Order-blind. Two sequences with the same 3-mers in a scrambled order score
    as identical. Biologically that is wrong; in practice it is rare.
  - The threshold is NOT calibrated to percent sequence identity. A 0.3 Jaccard
    score does not mean 30% identity, and the two should never be compared.

Net effect: this clusters conservatively, finding fewer and looser groups than
MMseqs2 would. Any leakage it fails to remove would make our "new protein"
results look BETTER than the truth, never worse. That direction is worth stating
plainly whenever these numbers are reported.
"""

from __future__ import annotations

from typing import Mapping

DEFAULT_K = 3
DEFAULT_THRESHOLD = 0.5

# Recorded so the write-up never has to guess which method produced a number.
METHOD = "3-mer Jaccard greedy clustering (approximation; MMseqs2 unavailable)"


def kmer_set(sequence: str, k: int = DEFAULT_K) -> frozenset[str]:
    """All length-k subsequences of a protein sequence."""
    seq = sequence.strip().upper()
    if len(seq) < k:
        return frozenset([seq]) if seq else frozenset()
    return frozenset(seq[i : i + k] for i in range(len(seq) - k + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Shared k-mers over total k-mers. 1.0 identical, 0.0 nothing in common."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cluster_sequences(
    id_to_sequence: Mapping[str, str],
    threshold: float = DEFAULT_THRESHOLD,
    k: int = DEFAULT_K,
) -> dict[str, int]:
    """Group protein IDs into similarity clusters.

    Greedy single-representative clustering: proteins are visited in sorted ID
    order, and each joins the first existing cluster whose representative it
    resembles at or above `threshold`, or founds a new cluster. Sorted order
    makes the result fully deterministic - no seed needed.

    Returns {protein_id: cluster_index}.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")

    kmers = {pid: kmer_set(seq, k) for pid, seq in id_to_sequence.items()}

    representatives: list[tuple[str, frozenset[str]]] = []
    assignment: dict[str, int] = {}

    for pid in sorted(id_to_sequence):
        km = kmers[pid]
        for index, (_, rep_kmers) in enumerate(representatives):
            if jaccard(km, rep_kmers) >= threshold:
                assignment[pid] = index
                break
        else:
            assignment[pid] = len(representatives)
            representatives.append((pid, km))

    return assignment
