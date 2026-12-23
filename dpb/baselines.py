"""The three M2 baselines. No machine learning, no deep learning.

These exist to set the bar. A model that cannot beat a per-protein average has
learned nothing useful, and knowing where that bar sits on each split is the
point of the whole benchmark.

  1. GlobalMean      - predict the training mean for everything. The floor.
                       Its RMSE is the standard deviation of the test labels,
                       and no constant predictor can beat it.
  2. EntityMean      - predict from the drug's average and the protein's
                       average in training, falling back to the global mean
                       when neither has been seen. Exploits the fact that some
                       proteins are simply easier to bind than others.
  3. NearestNeighbour - for a test pair, find training pairs whose drug is
                       chemically similar AND whose protein is sequence
                       similar, then average their affinities weighted by how
                       similar they are. The only one that uses the structures.

All three share one interface: fit(train_df) then predict(df) -> np.ndarray.
Every prediction is finite; where a model knows nothing it falls back to the
training mean rather than returning NaN, and reports how often that happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DRUG = "Drug"
DRUG_ID = "Drug_ID"
PROTEIN = "Protein_Key"
#: The amino-acid sequence. Protein_Key is a HASH of it and carries no
#: similarity information - hashing destroys exactly what we need to compare -
#: so sequence similarity must be computed from this column and only grouped by
#: the key. Getting this backwards silently returns the fallback for every pair.
SEQUENCE = "Target"
LABEL = "pKd"


class Baseline:
    """Common interface. Subclasses set self.fallback_ during fit()."""

    name = "baseline"

    def fit(self, train: pd.DataFrame) -> "Baseline":  # pragma: no cover
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def fit_predict(self, train: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
        return self.fit(train).predict(df)


@dataclass
class GlobalMean(Baseline):
    """Predict the training mean. The floor every other model must clear."""

    name: str = "global_mean"
    mean_: float = float("nan")

    def fit(self, train: pd.DataFrame) -> "GlobalMean":
        _require(train, (LABEL,))
        if train.empty:
            raise ValueError("cannot fit on an empty training set")
        self.mean_ = float(train[LABEL].mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if np.isnan(self.mean_):
            raise RuntimeError("fit() must be called before predict()")
        return np.full(len(df), self.mean_, dtype=float)


@dataclass
class EntityMean(Baseline):
    """Average of the drug's mean and the protein's mean, where known.

    Where only one of the two is known, that one is used alone; where neither
    is, the global mean. Weighting the two halves equally is a choice, not a
    result - `drug_weight` exists so it can be tuned on validation.
    """

    drug_weight: float = 0.5
    name: str = "entity_mean"
    mean_: float = float("nan")
    drug_means_: dict = field(default_factory=dict)
    protein_means_: dict = field(default_factory=dict)
    coverage_: dict = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> "EntityMean":
        _require(train, (DRUG_ID, PROTEIN, LABEL))
        if train.empty:
            raise ValueError("cannot fit on an empty training set")
        if not 0.0 <= self.drug_weight <= 1.0:
            raise ValueError(f"drug_weight must be in [0, 1], got {self.drug_weight}")
        self.mean_ = float(train[LABEL].mean())
        self.drug_means_ = train.groupby(DRUG_ID)[LABEL].mean().to_dict()
        self.protein_means_ = train.groupby(PROTEIN)[LABEL].mean().to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if np.isnan(self.mean_):
            raise RuntimeError("fit() must be called before predict()")
        _require(df, (DRUG_ID, PROTEIN))
        w = self.drug_weight
        out = np.empty(len(df), dtype=float)
        counts = {"both": 0, "drug_only": 0, "protein_only": 0, "neither": 0}
        drug_ids = df[DRUG_ID].to_numpy()
        proteins = df[PROTEIN].to_numpy()
        for i, (d, p) in enumerate(zip(drug_ids, proteins)):
            dm = self.drug_means_.get(d)
            pm = self.protein_means_.get(p)
            if dm is not None and pm is not None:
                out[i] = w * dm + (1.0 - w) * pm
                counts["both"] += 1
            elif dm is not None:
                out[i] = dm
                counts["drug_only"] += 1
            elif pm is not None:
                out[i] = pm
                counts["protein_only"] += 1
            else:
                out[i] = self.mean_
                counts["neither"] += 1
        self.coverage_ = counts
        return out


@dataclass
class NearestNeighbour(Baseline):
    """Similarity-weighted average over the most similar training pairs.

    For a test pair (drug d, protein p), every training pair (d', p') gets a
    weight

        (Tanimoto(d, d') * cosine3mer(p, p')) ** power

    and the prediction is the weighted mean of the labels of the `top_k`
    highest-weighted pairs, provided the best weight clears `min_weight`.
    Multiplying the two similarities means a pair must be close on BOTH sides
    to count - a familiar drug against an unrelated protein says little.

    The protein measure is 3-mer cosine rather than alignment. That choice is
    benchmarked in scripts/benchmark_similarity.py: among the near pairs this
    model actually uses, the two agree at Spearman 0.97, while a full alignment
    matrix costs hours against under a second.

    Candidate generation only looks at the `candidate_drugs` most chemically
    similar training drugs, which is what keeps this tractable; raising it
    costs time and changes nothing once it exceeds the number of training pairs
    any single drug appears in.
    """

    top_k: int = 15
    power: float = 3.0
    min_weight: float = 0.1
    candidate_drugs: int = 40
    name: str = "nearest_neighbour"
    mean_: float = float("nan")
    fallbacks_: int = 0
    #: Per-row similarity to the single most similar training pair, filled by
    #: predict(). This is the gating variable M5 needs: it says how much the
    #: nearest-neighbour prediction should be trusted for each query pair.
    #: 0.0 for a row that fell back to the mean, which is the honest value -
    #: there was no usable neighbour.
    best_similarity_: np.ndarray | None = None

    def fit(self, train: pd.DataFrame) -> "NearestNeighbour":
        from dpb.similarity import kmer_matrix, morgan_fingerprints

        _require(train, (DRUG, PROTEIN, SEQUENCE, LABEL))
        if train.empty:
            raise ValueError("cannot fit on an empty training set")
        self.mean_ = float(train[LABEL].mean())

        self._train_smiles = sorted(train[DRUG].unique())
        self._train_keys = sorted(train[PROTEIN].unique())
        self._smiles_index = {s: i for i, s in enumerate(self._train_smiles)}
        self._seq_index = {k: i for i, k in enumerate(self._train_keys)}
        key_to_seq = train.drop_duplicates(PROTEIN).set_index(PROTEIN)[SEQUENCE]
        self._train_fps = morgan_fingerprints(self._train_smiles)
        self._train_kmers = kmer_matrix([key_to_seq[k] for k in self._train_keys])

        # For each training drug: the protein rows and labels it appears with.
        self._pairs_by_drug: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        d_idx = train[DRUG].map(self._smiles_index).to_numpy()
        p_idx = train[PROTEIN].map(self._seq_index).to_numpy()
        labels = train[LABEL].to_numpy(dtype=float)
        order = np.argsort(d_idx, kind="stable")
        d_sorted, p_sorted, y_sorted = d_idx[order], p_idx[order], labels[order]
        bounds = np.searchsorted(d_sorted, np.arange(len(self._train_smiles) + 1))
        for i in range(len(self._train_smiles)):
            lo, hi = bounds[i], bounds[i + 1]
            self._pairs_by_drug[i] = (p_sorted[lo:hi], y_sorted[lo:hi])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        from dpb.similarity import (
            cosine_matrix,
            kmer_matrix,
            morgan_fingerprints,
            tanimoto_matrix,
        )

        if np.isnan(self.mean_):
            raise RuntimeError("fit() must be called before predict()")
        _require(df, (DRUG, PROTEIN, SEQUENCE))

        query_smiles = sorted(df[DRUG].unique())
        query_keys = sorted(df[PROTEIN].unique())
        q_key_to_seq = df.drop_duplicates(PROTEIN).set_index(PROTEIN)[SEQUENCE]
        drug_sims = tanimoto_matrix(
            morgan_fingerprints(query_smiles), self._train_fps
        )
        protein_sims = cosine_matrix(
            kmer_matrix([q_key_to_seq[k] for k in query_keys]), self._train_kmers
        )
        q_drug = {s: i for i, s in enumerate(query_smiles)}
        q_seq = {k: i for i, k in enumerate(query_keys)}

        # Precompute each query drug's most similar training drugs once.
        k = min(self.candidate_drugs, drug_sims.shape[1])
        top_drugs = np.argpartition(-drug_sims, k - 1, axis=1)[:, :k]

        out = np.empty(len(df), dtype=float)
        best = np.zeros(len(df), dtype=float)
        self.fallbacks_ = 0
        for i, (smi, seq) in enumerate(zip(df[DRUG], df[PROTEIN])):
            qd, qp = q_drug[smi], q_seq[seq]
            cand_drugs = top_drugs[qd]
            weights_all, labels_all = [], []
            for td in cand_drugs:
                ds = drug_sims[qd, td]
                if ds <= 0.0:
                    continue
                prot_rows, ys = self._pairs_by_drug[td]
                if prot_rows.size == 0:
                    continue
                w = (ds * protein_sims[qp, prot_rows]) ** self.power
                weights_all.append(w)
                labels_all.append(ys)
            if not weights_all:
                out[i] = self.mean_
                self.fallbacks_ += 1
                continue
            w = np.concatenate(weights_all)
            y = np.concatenate(labels_all)
            # Undo the power so this is a similarity in [0, 1], comparable
            # across settings of `power`, rather than a raw weight.
            best[i] = float(w.max()) ** (1.0 / self.power)
            if w.max() < self.min_weight**self.power:
                out[i] = self.mean_
                self.fallbacks_ += 1
                continue
            keep = np.argsort(-w)[: self.top_k]
            w_keep, y_keep = w[keep], y[keep]
            total = w_keep.sum()
            out[i] = self.mean_ if total <= 0 else float((w_keep * y_keep).sum() / total)
        self.best_similarity_ = best
        return out


#: The three baselines in the order the brief lists them, easiest first.
BASELINES = (GlobalMean, EntityMean, NearestNeighbour)


def _require(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns {missing}; found {list(df.columns)}")
