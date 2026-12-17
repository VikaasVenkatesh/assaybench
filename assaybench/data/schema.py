"""Snapshot schema and the set of targets the snapshot covers.

The snapshot deliberately keeps ChEMBL's *raw* activity fields (``type``,
``relation``, ``value``, ``units``) rather than the pre-standardised
``standard_*`` fields. Those raw fields really do mix nM with uM and really do
carry censored values such as ``>`` and ``<``, so unit handling and censoring
are properties of the data rather than something synthesised on top of it.
"""

from __future__ import annotations

from typing import Final

#: Targets included in the snapshot. Chosen to span kinases, a protease, a
#: hydrolase, an ion channel and a GPCR, so that cross-target comparisons are
#: not all within one protein family.
SNAPSHOT_TARGETS: Final[tuple[str, ...]] = (
    "CHEMBL203",  # Epidermal growth factor receptor (EGFR)
    "CHEMBL1824",  # Receptor protein-tyrosine kinase erbB-2 (HER2)
    "CHEMBL279",  # Vascular endothelial growth factor receptor 2 (KDR)
    "CHEMBL267",  # Tyrosine-protein kinase SRC
    "CHEMBL204",  # Thrombin
    "CHEMBL220",  # Acetylcholinesterase
    "CHEMBL240",  # hERG (potassium channel)
    "CHEMBL233",  # Mu opioid receptor
)

#: Maximum activity rows fetched per target. Rows are taken in ascending
#: ``activity_id`` order so the snapshot is reproducible.
ROWS_PER_TARGET: Final[int] = 1200

#: Activity measurement types kept in the snapshot.
KEPT_TYPES: Final[tuple[str, ...]] = ("IC50", "Ki", "Kd", "EC50", "Inhibition")

#: Columns of ``activities.csv``, in order.
ACTIVITY_COLUMNS: Final[tuple[str, ...]] = (
    "activity_id",
    "target_chembl_id",
    "assay_chembl_id",
    "assay_type",
    "assay_description",
    "molecule_chembl_id",
    "canonical_smiles",
    "type",
    "relation",
    "value",
    "units",
    "document_year",
    "data_validity_comment",
)

#: Columns of ``targets.csv``, in order.
TARGET_COLUMNS: Final[tuple[str, ...]] = (
    "target_chembl_id",
    "pref_name",
    "organism",
    "target_type",
    "n_activities",
    "n_assays",
)

__all__ = [
    "ACTIVITY_COLUMNS",
    "KEPT_TYPES",
    "ROWS_PER_TARGET",
    "SNAPSHOT_TARGETS",
    "TARGET_COLUMNS",
]
