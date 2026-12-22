"""Similarity between drugs and between proteins, for the nearest-neighbour baseline.

Drugs: Tanimoto similarity on Morgan fingerprints. Tanimoto is the standard
measure for binary chemical fingerprints - the size of the intersection over the
size of the union of the "on" bits, so 1.0 means identical bit patterns.

Proteins: 3-mer cosine similarity, chosen over pairwise sequence alignment after
measuring both. See `scripts/benchmark_similarity.py` and the M2 log entry; the
short version is that alignment is ~3 orders of magnitude too slow for the number
of pairs this baseline needs, and on a sample the two measures rank protein pairs
almost identically, so the cheap one loses little.

A 3-mer is a window of three consecutive amino acids. Counting them turns a
sequence into a vector, and the cosine of the angle between two such vectors is a
similarity in [0, 1] that ignores length. It is a bag-of-words measure: it sees
shared local composition, not shared order or alignable structure.
"""

from __future__ import annotations

import numpy as np

#: Morgan fingerprint settings. Radius 2 is the usual ECFP4 equivalent.
MORGAN_RADIUS = 2
MORGAN_BITS = 2048

DEFAULT_KMER = 3


def morgan_fingerprints(smiles: list[str]) -> list:
    """One Morgan fingerprint per SMILES, in the order given.

    Raises ValueError naming the offending SMILES if any fails to parse, rather
    than silently returning a fingerprint of an empty molecule.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
    )
    fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES: {smi!r}")
        fps.append(gen.GetFingerprint(mol))
    return fps


def tanimoto_matrix(query_fps: list, reference_fps: list) -> np.ndarray:
    """Dense |query| x |reference| Tanimoto matrix, via RDKit's bulk routine."""
    from rdkit import DataStructs

    out = np.empty((len(query_fps), len(reference_fps)), dtype=np.float32)
    for i, fp in enumerate(query_fps):
        out[i] = DataStructs.BulkTanimotoSimilarity(fp, reference_fps)
    return out


def kmer_matrix(sequences: list[str], k: int = DEFAULT_KMER) -> np.ndarray:
    """L2-normalised k-mer count vectors, one row per sequence.

    Rows are unit length, so a dot product between two rows is their cosine
    similarity. Uses a hashing trick rather than a 20^k dense vocabulary.
    """
    from sklearn.feature_extraction.text import HashingVectorizer

    vec = HashingVectorizer(
        analyzer="char",
        ngram_range=(k, k),
        n_features=2**15,
        alternate_sign=False,
        norm="l2",
    )
    return vec.transform(sequences).astype(np.float32).toarray()


def cosine_matrix(query_rows: np.ndarray, reference_rows: np.ndarray) -> np.ndarray:
    """Cosine similarity between two sets of already-normalised rows."""
    return np.clip(query_rows @ reference_rows.T, 0.0, 1.0)


# --- reference implementation, used only to justify not using alignment -----

#: BLOSUM62-like simplification: match/mismatch/gap. A full substitution matrix
#: would be slower still, so this is a *lower* bound on alignment's real cost.
MATCH, MISMATCH, GAP = 2, -1, -2


def needleman_wunsch_score(a: str, b: str) -> int:
    """Global alignment score, O(len(a) * len(b)), vectorised one row at a time.

    Present to measure what alignment costs in this environment, not to be used
    in the baseline. No alignment library is installed (Biopython is absent from
    the pinned requirements), and installing one would not change the conclusion:
    the cost is in the dynamic programming, which is quadratic in sequence length
    however it is implemented.
    """
    n, m = len(a), len(b)
    b_arr = np.frombuffer(b.encode("ascii"), dtype=np.uint8)
    previous = np.arange(0, -(m + 1) * -GAP or 1, 1, dtype=np.int32) * 0
    previous = np.arange(m + 1, dtype=np.int32) * GAP
    for i in range(1, n + 1):
        current = np.empty(m + 1, dtype=np.int32)
        current[0] = i * GAP
        scores = np.where(b_arr == ord(a[i - 1]), MATCH, MISMATCH).astype(np.int32)
        for j in range(1, m + 1):
            current[j] = max(
                previous[j - 1] + scores[j - 1],
                previous[j] + GAP,
                current[j - 1] + GAP,
            )
        previous = current
    return int(previous[m])
