"""Numeric features for the M3 model: ESM-2 for proteins, Morgan bits for drugs.

A protein is a string of amino acids and a drug is a SMILES string. Neither is
something an MLP can consume, so each is turned into a fixed-length vector.

PROTEINS: ESM-2, a protein language model. It was trained to fill in masked
amino acids across millions of sequences, and in doing so learned
representations that carry structural and functional signal. We take the
per-residue outputs of the final layer and average them into one vector per
protein - a "mean-pooled embedding". Averaging throws away where in the
sequence anything happened, which matters for binding sites; it is the standard
cheap choice and the limitation is recorded in the log.

Which ESM-2: `esm2_t6_8M_UR50D`, the smallest, 8M parameters, 320 dimensions.
Measured on this machine, embedding all 1,409 sequences takes ~6 minutes against
~14 for the 35M model, against a 30-minute-per-step budget. The brief asks for a
small ESM-2 model; this is the smallest.

TRUNCATION: ESM-2 has 1,024 positional embeddings, two of which are the start
and end tokens, so at most 1,022 residues. 171 of our 1,409 sequences (12.1%)
are longer and are cut to their first 1,022 residues. This discards the
C-terminal end of those proteins, and nothing guarantees the binding site is in
the part we keep.

DRUGS: Morgan fingerprints, the same ones the nearest-neighbour baseline uses,
as a 2,048-bit vector. Each bit records the presence of one circular
substructure around some atom.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: The smallest ESM-2. 320-dimensional embeddings, final layer is layer 6.
ESM_MODEL = "esm2_t6_8M_UR50D"
ESM_LAYER = 6
ESM_DIM = 320

#: 1,024 positional embeddings minus the start and end tokens.
MAX_RESIDUES = 1022

#: Sequences are batched by similar length so padding is not wasted compute.
BATCH_TOKENS = 8192


def truncate(sequence: str, limit: int = MAX_RESIDUES) -> str:
    return sequence[:limit]


def embed_proteins(
    sequences: list[str],
    progress_every: int = 200,
    torch_threads: int | None = None,
) -> np.ndarray:
    """Mean-pooled ESM-2 embeddings, one row per sequence, in the order given.

    Padding is masked out of the mean: a short sequence in a batch with a long
    one must not have pad positions averaged into its vector.
    """
    import esm
    import torch

    if torch_threads:
        torch.set_num_threads(torch_threads)

    model, alphabet = getattr(esm.pretrained, ESM_MODEL)()
    model.eval()
    batch_converter = alphabet.get_batch_converter()

    truncated = [truncate(s) for s in sequences]
    # Longest first, so a batch's padding is bounded by sequences of like size.
    order = sorted(range(len(truncated)), key=lambda i: -len(truncated[i]))
    out = np.zeros((len(sequences), ESM_DIM), dtype=np.float32)

    batch: list[int] = []
    done = 0
    for idx in order:
        batch.append(idx)
        longest = len(truncated[batch[0]]) + 2
        if longest * len(batch) >= BATCH_TOKENS:
            done += _embed_batch(
                batch, truncated, out, model, batch_converter, alphabet, torch
            )
            batch = []
            if progress_every and done % progress_every < len(batch) + 1:
                print(f"  embedded {done:,}/{len(sequences):,}")
    if batch:
        done += _embed_batch(
            batch, truncated, out, model, batch_converter, alphabet, torch
        )
    return out


def _embed_batch(batch, truncated, out, model, batch_converter, alphabet, torch) -> int:
    data = [(f"p{i}", truncated[i]) for i in batch]
    _, _, tokens = batch_converter(data)
    with torch.no_grad():
        result = model(tokens, repr_layers=[ESM_LAYER])
    reps = result["representations"][ESM_LAYER]
    mask = (tokens != alphabet.padding_idx) & (tokens != alphabet.cls_idx) & (
        tokens != alphabet.eos_idx
    )
    for row, idx in enumerate(batch):
        keep = mask[row]
        out[idx] = reps[row][keep].mean(0).numpy()
    return len(batch)


def fingerprint_matrix(smiles: list[str]) -> np.ndarray:
    """Morgan fingerprints as a dense 0/1 float matrix, one row per SMILES."""
    from rdkit import DataStructs

    from dpb.similarity import MORGAN_BITS, morgan_fingerprints

    fps = morgan_fingerprints(smiles)
    out = np.zeros((len(fps), MORGAN_BITS), dtype=np.float32)
    for i, fp in enumerate(fps):
        DataStructs.ConvertToNumpyArray(fp, out[i])
    return out


def save_embeddings(path: Path, keys: list[str], vectors: np.ndarray) -> None:
    np.savez_compressed(path, keys=np.array(keys, dtype=object), vectors=vectors)


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {str(k): v for k, v in zip(data["keys"], data["vectors"])}
