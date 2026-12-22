"""Bemis-Murcko scaffold grouping for drugs.

A Bemis-Murcko scaffold is what remains of a molecule after every side chain is
stripped away, leaving the core ring systems and the linkers joining them. Two
molecules sharing a scaffold are structural cousins: an affinity model that has
seen one has a large head start on the other.

Holding out whole scaffolds is therefore stricter than holding out individual
drugs, and closer to the real question "will this work on a new chemical
series?"

Reference: Bemis, G.W. and Murcko, M.A. (1996). The Properties of Known Drugs.
1. Molecular Frameworks. J. Med. Chem. 39(15), 2887-2893.
"""

from __future__ import annotations

from typing import Mapping

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

# RDKit prints parse failures straight to stderr. We raise instead, so silence it.
RDLogger.DisableLog("rdApp.*")

# Molecules with no ring at all have an empty Murcko scaffold. Rather than let
# every acyclic drug collapse into a nameless group by accident, we label them
# explicitly. They all land in ONE group, which is the conservative choice: it
# forces every acyclic drug into the same split rather than risking two
# chemically similar acyclic drugs straddling train and test.
ACYCLIC = "ACYCLIC"


class InvalidSmilesError(ValueError):
    """Raised when RDKit cannot parse a SMILES string."""


def murcko_scaffold(smiles: str) -> str:
    """Return the canonical Bemis-Murcko scaffold SMILES for one molecule.

    Raises InvalidSmilesError if RDKit cannot parse the input, rather than
    silently returning a sentinel that would quietly corrupt a split.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InvalidSmilesError(f"RDKit could not parse SMILES: {smiles!r}")

    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold_smiles = Chem.MolToSmiles(scaffold)
    return scaffold_smiles if scaffold_smiles else ACYCLIC


def scaffold_groups(id_to_smiles: Mapping[str, str]) -> dict[str, str]:
    """Map each drug ID to its scaffold, for use as split groups.

    Returns {drug_id: scaffold_smiles}. Raises InvalidSmilesError naming the
    offending drug if any SMILES fails to parse.
    """
    groups: dict[str, str] = {}
    for drug_id, smiles in id_to_smiles.items():
        try:
            groups[drug_id] = murcko_scaffold(smiles)
        except InvalidSmilesError as exc:
            raise InvalidSmilesError(f"drug {drug_id!r}: {exc}") from exc
    return groups
