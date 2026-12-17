"""The one place RDKit is called.

Both the ``compute_properties`` tool and the reference solutions go through
``molecule_properties`` here, so an agent and the ground truth cannot disagree
about what "logP" or "a Lipinski violation" means. RDKit's descriptor modules are
C extensions with no type information, so the imports are kept local and typed
as ``Any`` rather than scattered behind ignores across the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Final

#: The four Lipinski rule-of-five conditions, in the order they are reported.
LIPINSKI_RULES: Final[tuple[str, ...]] = ("MW>500", "logP>5", "HBD>5", "HBA>10")


@dataclass(frozen=True)
class MoleculeProperties:
    """RDKit properties for one molecule."""

    smiles: str
    mw: float
    logp: float
    hbd: int
    hba: int
    rotatable_bonds: int

    @property
    def violated_rules(self) -> tuple[str, ...]:
        """Which Lipinski rules this molecule breaks."""
        broken: list[str] = []
        if self.mw > 500:
            broken.append("MW>500")
        if self.logp > 5:
            broken.append("logP>5")
        if self.hbd > 5:
            broken.append("HBD>5")
        if self.hba > 10:
            broken.append("HBA>10")
        return tuple(broken)

    @property
    def lipinski_violations(self) -> int:
        """How many Lipinski rules this molecule breaks."""
        return len(self.violated_rules)

    def as_dict(self) -> dict[str, Any]:
        """A flat record, for rendering in tool output."""
        return {
            "smiles": self.smiles,
            "mw": round(self.mw, 2),
            "logp": round(self.logp, 3),
            "hbd": self.hbd,
            "hba": self.hba,
            "rotatable_bonds": self.rotatable_bonds,
            "lipinski_violations": self.lipinski_violations,
            "violated": ",".join(self.violated_rules),
        }


def _rdkit() -> tuple[Any, Any, Any, Any]:
    """Import RDKit lazily and silence its parser warnings.

    Typed as ``Any``: RDKit's descriptor modules are C extensions that ship no
    type information, so every attribute here is opaque to the type checker.
    """
    import rdkit
    from rdkit import Chem as chem
    from rdkit.Chem import Crippen as crippen
    from rdkit.Chem import Descriptors as descriptors
    from rdkit.Chem import Lipinski as lipinski

    log_control: Any = rdkit.RDLogger
    log_control.DisableLog("rdApp.*")
    return chem, descriptors, crippen, lipinski


@lru_cache(maxsize=4096)
def molecule_properties(smiles: str) -> MoleculeProperties | None:
    """Compute properties for one SMILES, or ``None`` when RDKit cannot parse it.

    Cached, because the same compound appears in many activity rows.
    """
    chem, descriptors, crippen, lipinski = _rdkit()
    molecule = chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return MoleculeProperties(
        smiles=smiles,
        mw=float(descriptors.MolWt(molecule)),
        logp=float(crippen.MolLogP(molecule)),
        hbd=int(lipinski.NumHDonors(molecule)),
        hba=int(lipinski.NumHAcceptors(molecule)),
        rotatable_bonds=int(lipinski.NumRotatableBonds(molecule)),
    )


__all__ = ["LIPINSKI_RULES", "MoleculeProperties", "molecule_properties"]
