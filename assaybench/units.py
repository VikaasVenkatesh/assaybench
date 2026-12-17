"""Unit normalisation and censoring for ChEMBL activity values.

This module is the single place where AssayBench decides what a raw
``(relation, value, units)`` triple means. The reference solutions in
``tasks/solutions.py`` use it; the environment's tools expose only the raw
columns, so an agent has to reach the same conclusions itself.

Conventions
-----------
* Concentration-like measurements are normalised to nanomolar (nM).
* ``M``, ``mM``, ``uM``, ``nM`` and ``pM`` are convertible. Mass-per-volume
  units (``ug.mL-1``) are not, because converting them needs a molecular
  weight per record and ChEMBL does not supply one on the activity row.
* A row whose relation is ``>``, ``>=``, ``<`` or ``<=`` is *censored*: the
  true value lies on one side of the reported number. Censored rows are never
  treated as equalities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

#: Multipliers that convert a concentration unit into nanomolar.
NM_PER_UNIT: Final[dict[str, float]] = {
    "M": 1e9,
    "mM": 1e6,
    "uM": 1e3,
    "nM": 1.0,
    "pM": 1e-3,
}

#: Unit strings seen in the snapshot that are not convertible to nM.
NON_CONCENTRATION_UNITS: Final[frozenset[str]] = frozenset(
    {"", "%", "ug.mL-1", "ug ml-1", "mg.kg-1", "mg kg-1", "min-1", "Ke nM-1", "uM l-1"}
)

CENSORED_RELATIONS: Final[frozenset[str]] = frozenset({">", ">=", "<", "<=", ">>", "<<"})

#: Relations treated as "the measurement equals this value". A blank relation is
#: *not* in this set: in the snapshot a blank relation almost always accompanies a
#: missing value, so treating it as an equality would invent data.
EQUALITY_RELATIONS: Final[frozenset[str]] = frozenset({"=", "~"})

#: Measurement types that are concentrations on a linear scale. Everything else
#: in the ``type`` column (``pIC50``, ``Log IC50``, ``Inhibition``, ``pA2``, ...)
#: is either log-transformed or not a concentration at all.
CONCENTRATION_TYPES: Final[frozenset[str]] = frozenset({"IC50", "Ki", "Kd", "EC50"})


@dataclass(frozen=True)
class Measurement:
    """One activity measurement after unit normalisation."""

    value_nm: float | None
    """Value in nM, or ``None`` when the row is not a usable concentration."""

    censored: bool
    """True when the relation is an inequality rather than an equality."""

    relation: str
    """The relation as reported."""

    reason: str
    """Empty when usable, otherwise why the row could not be normalised."""

    @property
    def usable_as_equality(self) -> bool:
        """True when the row is a concentration reported as an equality."""
        return self.value_nm is not None and not self.censored


def normalise(relation: str, value: object, units: str) -> Measurement:
    """Normalise one raw ``(relation, value, units)`` triple to nM."""
    relation = (relation or "").strip()
    units_clean = (units or "").strip()
    censored = relation in CENSORED_RELATIONS

    if (
        value is None
        or (isinstance(value, float) and math.isnan(value))
        or str(value).strip() == ""
    ):
        return Measurement(None, censored, relation, "missing value")

    if not relation:
        return Measurement(None, censored, relation, "missing relation")

    try:
        numeric = float(str(value).strip())
    except ValueError:
        return Measurement(None, censored, relation, f"non-numeric value {value!r}")

    if units_clean not in NM_PER_UNIT:
        if units_clean in NON_CONCENTRATION_UNITS:
            return Measurement(None, censored, relation, f"non-concentration units {units_clean!r}")
        return Measurement(None, censored, relation, f"unrecognised units {units_clean!r}")

    if relation not in CENSORED_RELATIONS and relation not in EQUALITY_RELATIONS:
        return Measurement(None, censored, relation, f"unrecognised relation {relation!r}")

    return Measurement(numeric * NM_PER_UNIT[units_clean], censored, relation, "")


def pchembl_from_nm(value_nm: float) -> float:
    """Convert a nanomolar potency to its negative log10 molar value."""
    if value_nm <= 0:
        raise ValueError("value_nm must be positive")
    return -math.log10(value_nm * 1e-9)


__all__ = [
    "CENSORED_RELATIONS",
    "CONCENTRATION_TYPES",
    "EQUALITY_RELATIONS",
    "NM_PER_UNIT",
    "NON_CONCENTRATION_UNITS",
    "Measurement",
    "normalise",
    "pchembl_from_nm",
]
