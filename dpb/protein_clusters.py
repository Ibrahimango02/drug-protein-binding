"""Grouping proteins by sequence similarity.

Holding out individual proteins is not strict enough. Many proteins in BindingDB
are close relatives - different kinases, or the same target from another species
- so a model can see a protein's near-twin in training and look better than it
is. Grouping proteins into similarity clusters and holding out whole clusters
closes that gap.

Two methods live here, and every result records WHICH ONE produced it:

  mmseqs  - MMseqs2 `easy-cluster`, true alignment-based clustering with a
            real percent-identity threshold. Preferred.
  kmer    - 3-mer Jaccard greedy clustering. An approximation, used only when
            MMseqs2 is unavailable. Its limitations are listed below.

MMseqs2 ships Linux/macOS binaries only, so on Windows it is reached through
WSL. `mmseqs_available()` finds it either natively on PATH or inside any WSL
distribution, and `cluster_proteins(method="auto")` prefers it when present.

Limitations of the `kmer` fallback, which matter whenever it is used:

  - No gaps. An insertion or deletion shifts every downstream 3-mer, so it
    understates the similarity of sequences related by an indel.
  - No substitution matrix. Alignment knows leucine for isoleucine is a
    conservative swap; 3-mer matching treats every mismatch alike.
  - Order-blind. Two sequences with the same 3-mers in scrambled order score as
    identical. Biologically wrong, though rare in practice.
  - The threshold is NOT calibrated to percent sequence identity. A 0.5 Jaccard
    score does not mean 50% identity, and the two must never be compared.

Direction of the error matters more than its size: the fallback clusters more
loosely, so some related proteins stay in separate clusters and some leakage
survives. Leakage it fails to remove makes "new protein" results look BETTER
than the truth, never worse. Say so plainly wherever those numbers appear.

Reference: Steinegger, M. and Soeding, J. (2017). MMseqs2 enables sensitive
protein sequence searching for the analysis of massive data sets.
Nature Biotechnology 35, 1026-1028.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

DEFAULT_K = 3
DEFAULT_THRESHOLD = 0.5

# MMseqs2 defaults. 30% identity is the conventional "remote homology" line used
# in drug-target benchmarks; 80% coverage stops a short fragment from being
# called similar to a long protein just because it matches one domain.
MMSEQS_MIN_SEQ_ID = 0.3
MMSEQS_COVERAGE = 0.8

_SUBPROCESS_TIMEOUT = 900


class MMseqsUnavailableError(RuntimeError):
    """Raised when MMseqs2 clustering is requested but MMseqs2 is not installed."""


@dataclass(frozen=True)
class ClusteringResult:
    """Cluster assignments plus a record of how they were produced."""

    assignment: dict[str, int]
    method: str
    details: str

    @property
    def n_clusters(self) -> int:
        return len(set(self.assignment.values()))

    @property
    def is_approximation(self) -> bool:
        return self.method == "kmer"


# ---------------------------------------------------------------------------
# The approximation
# ---------------------------------------------------------------------------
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
    """Approximate clustering by 3-mer Jaccard similarity.

    Greedy single-representative clustering: proteins are visited in sorted ID
    order, and each joins the first existing cluster whose representative it
    resembles at or above `threshold`, or founds a new cluster. Sorted order
    makes the result fully deterministic - no seed needed.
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


# ---------------------------------------------------------------------------
# Finding MMseqs2, natively or through WSL
# ---------------------------------------------------------------------------
def _list_wsl_distros() -> list[str]:
    """Distribution names from `wsl -l -q`, which prints UTF-16 with NULs."""
    try:
        proc = subprocess.run(
            ["wsl.exe", "-l", "-q"], capture_output=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return []
    text = proc.stdout.replace(b"\x00", b"").decode("utf-8", "ignore")
    return [line.strip() for line in text.splitlines() if line.strip()]


def _distro_has_mmseqs(distro: str) -> bool:
    """True if this distribution has both a shell and mmseqs on PATH.

    Distributions like docker-desktop have no bash at all, so the probe fails
    and they are skipped.
    """
    try:
        proc = subprocess.run(
            ["wsl.exe", "-d", distro, "-e", "bash", "-lc", "command -v mmseqs"],
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


@lru_cache(maxsize=1)
def _mmseqs_runner() -> tuple[str, str] | None:
    """How to reach MMseqs2: ("native", "") or ("wsl", distro). None if absent.

    Cached: probing WSL costs a second or two and the answer cannot change
    within a run.
    """
    if shutil.which("mmseqs"):
        return ("native", "")
    if platform.system() == "Windows":
        for distro in _list_wsl_distros():
            if _distro_has_mmseqs(distro):
                return ("wsl", distro)
    return None


def mmseqs_available() -> bool:
    """True when real alignment-based clustering can be used."""
    return _mmseqs_runner() is not None


def mmseqs_description() -> str:
    """Human-readable note on which MMseqs2 was found, for the write-up."""
    runner = _mmseqs_runner()
    if runner is None:
        return "MMseqs2 not found"
    kind, distro = runner
    return "MMseqs2 on PATH" if kind == "native" else f"MMseqs2 via WSL ({distro})"


# ---------------------------------------------------------------------------
# MMseqs2 clustering
# ---------------------------------------------------------------------------
def _run_easy_cluster(workdir: Path, min_seq_id: float, coverage: float) -> None:
    runner = _mmseqs_runner()
    if runner is None:
        raise MMseqsUnavailableError("MMseqs2 is not installed")

    arguments = [
        "easy-cluster",
        "input.fasta",
        "clu",
        "mmtmp",
        "--min-seq-id",
        str(min_seq_id),
        "-c",
        str(coverage),
    ]
    kind, distro = runner

    if kind == "native":
        command = ["mmseqs", *arguments]
        completed = subprocess.run(
            command, cwd=workdir, capture_output=True, timeout=_SUBPROCESS_TIMEOUT
        )
    else:
        # wslpath converts the Windows temp directory to its /mnt/c form.
        script = (
            f"set -e; cd \"$(wslpath -a '{workdir}')\"; mmseqs {' '.join(arguments)}"
        )
        command = ["wsl.exe", "-d", distro, "-e", "bash", "-lc", script]
        completed = subprocess.run(
            command, capture_output=True, timeout=_SUBPROCESS_TIMEOUT
        )

    if completed.returncode != 0:
        stderr = completed.stderr.replace(b"\x00", b"").decode("utf-8", "replace")
        raise RuntimeError(
            f"MMseqs2 failed (exit {completed.returncode}).\n"
            f"  command: {' '.join(command)}\n"
            f"  stderr tail: {stderr.strip()[-800:]}"
        )


def cluster_sequences_mmseqs(
    id_to_sequence: Mapping[str, str],
    min_seq_id: float = MMSEQS_MIN_SEQ_ID,
    coverage: float = MMSEQS_COVERAGE,
) -> dict[str, int]:
    """Cluster proteins with MMseqs2 easy-cluster.

    Protein IDs are replaced by surrogate names (s0, s1, ...) in the FASTA and
    mapped back afterwards, so no real ID can break MMseqs2's parsing by
    containing whitespace or an unusual character.
    """
    if not mmseqs_available():
        raise MMseqsUnavailableError(
            "MMseqs2 was not found on PATH or in any WSL distribution. "
            "Use method='kmer' for the documented approximation."
        )
    if not id_to_sequence:
        return {}

    ids = sorted(id_to_sequence)
    surrogates = {f"s{index}": pid for index, pid in enumerate(ids)}

    with tempfile.TemporaryDirectory(prefix="dpb_mmseqs_") as temporary:
        workdir = Path(temporary)
        fasta = "".join(
            f">{surrogate}\n{id_to_sequence[pid]}\n"
            for surrogate, pid in surrogates.items()
        )
        # newline="" prevents Windows translating \n to \r\n. MMseqs2 would
        # otherwise read every header as "s0\r" and emit the carriage return in
        # its output table, which then breaks parsing in a confusing way.
        with open(workdir / "input.fasta", "w", encoding="utf-8", newline="") as handle:
            handle.write(fasta)

        _run_easy_cluster(workdir, min_seq_id, coverage)

        tsv = workdir / "clu_cluster.tsv"
        if not tsv.exists():
            raise RuntimeError(f"MMseqs2 produced no cluster table at {tsv}")
        rows = []
        for line in tsv.read_text(encoding="utf-8").splitlines():
            fields = [field.strip() for field in line.strip().split("\t")]
            if len(fields) != 2 or not all(fields):
                if line.strip():
                    raise RuntimeError(
                        f"unexpected line in MMseqs2 cluster table: {line!r}"
                    )
                continue
            rows.append(fields)

    unknown = {name for row in rows for name in row} - set(surrogates)
    if unknown:
        raise RuntimeError(f"MMseqs2 returned unknown sequence names: {sorted(unknown)}")

    representative_of = {surrogates[member]: surrogates[rep] for rep, member in rows}

    unassigned = set(ids) - set(representative_of)
    if unassigned:
        raise RuntimeError(
            f"MMseqs2 left {len(unassigned)} proteins unclustered, "
            f"e.g. {sorted(unassigned)[:3]}"
        )

    # Sorted representatives give stable integer labels across runs.
    label_of = {
        rep: index
        for index, rep in enumerate(sorted(set(representative_of.values())))
    }
    return {pid: label_of[representative_of[pid]] for pid in ids}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def cluster_proteins(
    id_to_sequence: Mapping[str, str],
    method: str = "auto",
    threshold: float = DEFAULT_THRESHOLD,
    min_seq_id: float = MMSEQS_MIN_SEQ_ID,
    coverage: float = MMSEQS_COVERAGE,
) -> ClusteringResult:
    """Cluster proteins, recording which method was actually used.

    method="auto" prefers MMseqs2 and falls back to the approximation.
    method="mmseqs" raises if MMseqs2 is missing, rather than silently
    downgrading - use it when a result must not be an approximation.
    """
    if method not in ("auto", "mmseqs", "kmer"):
        raise ValueError(f"method must be auto, mmseqs or kmer; got {method!r}")

    use_mmseqs = method == "mmseqs" or (method == "auto" and mmseqs_available())

    if use_mmseqs:
        return ClusteringResult(
            assignment=cluster_sequences_mmseqs(id_to_sequence, min_seq_id, coverage),
            method="mmseqs",
            details=(
                f"{mmseqs_description()}, easy-cluster "
                f"--min-seq-id {min_seq_id} -c {coverage}"
            ),
        )

    return ClusteringResult(
        assignment=cluster_sequences(id_to_sequence, threshold),
        method="kmer",
        details=(
            f"APPROXIMATION: {DEFAULT_K}-mer Jaccard greedy clustering, "
            f"threshold {threshold} (not calibrated to percent identity)"
        ),
    )
