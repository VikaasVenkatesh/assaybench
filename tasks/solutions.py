"""Reference solutions: every ground-truth answer is computed here.

Running ``assaybench build-truth`` regenerates ``tasks/ground_truth.json`` from
the cached snapshot. No answer is written by hand, so when the snapshot is
refreshed the answers move with it and the dead-end tasks are re-checked for
still being dead ends.

The helpers in this module share ``assaybench.units`` with nothing else in the
agent-visible path: the tools expose raw columns only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from assaybench.chem import LIPINSKI_RULES, molecule_properties
from assaybench.types import GroundTruth
from assaybench.units import CONCENTRATION_TYPES, normalise
from tasks.registry import TASKS

LOG_SCALE_TYPES: tuple[str, ...] = (
    "pIC50",
    "Log IC50",
    "-Log IC50",
    "Log IC50(nM)",
    "Log Ki",
)


# --------------------------------------------------------------------- helpers


def annotate(activities: pd.DataFrame) -> pd.DataFrame:
    """Add normalised potency columns to a copy of the activity table."""
    frame = activities.copy()
    measurements = [
        normalise(str(relation), value, str(units))
        for relation, value, units in zip(
            frame["relation"], frame["value"], frame["units"], strict=True
        )
    ]
    frame["value_nm"] = [measurement.value_nm for measurement in measurements]
    frame["censored"] = [measurement.censored for measurement in measurements]
    frame["is_concentration_type"] = frame["type"].isin(CONCENTRATION_TYPES)
    frame["usable_equality"] = [measurement.usable_as_equality for measurement in measurements]
    return frame


def equality_rows(
    activities: pd.DataFrame, target: str, measurement_type: str | Sequence[str]
) -> pd.DataFrame:
    """Rows for one target of the given type(s), reported as equalities and in nM."""
    types = (measurement_type,) if isinstance(measurement_type, str) else tuple(measurement_type)
    frame = annotate(activities)
    mask = (
        (frame["target_chembl_id"] == target)
        & frame["type"].isin(types)
        & frame["usable_equality"]
        & (frame["value_nm"] > 0)
    )
    return frame[mask]


def best_per_compound(rows: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per compound, keeping its most potent measurement."""
    ordered = rows.sort_values(["value_nm", "molecule_chembl_id", "activity_id"], kind="stable")
    return ordered.drop_duplicates(subset=["molecule_chembl_id"], keep="first")


def top_n_compounds(
    activities: pd.DataFrame, target: str, measurement_type: str, n: int
) -> pd.DataFrame:
    """The ``n`` most potent distinct compounds, ties broken by molecule id ascending."""
    best = best_per_compound(equality_rows(activities, target, measurement_type))
    ordered = best.sort_values(["value_nm", "molecule_chembl_id"], kind="stable")
    return ordered.head(n)


def rdkit_properties(smiles_list: Sequence[str]) -> pd.DataFrame:
    """Compute the same properties the ``compute_properties`` tool reports."""
    records: list[dict[str, Any]] = []
    for smiles in smiles_list:
        properties = molecule_properties(smiles)
        if properties is None:
            records.append({"smiles": smiles, "parsed": False})
            continue
        records.append(
            {
                "smiles": smiles,
                "parsed": True,
                "mw": properties.mw,
                "logp": properties.logp,
                "hbd": properties.hbd,
                "hba": properties.hba,
                "rotatable_bonds": properties.rotatable_bonds,
                **{rule: rule in properties.violated_rules for rule in LIPINSKI_RULES},
            }
        )
    return pd.DataFrame(records)


def properties_for(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute properties for a compound-level frame, keeping molecule ids alongside."""
    properties = rdkit_properties(list(frame["canonical_smiles"].astype(str)))
    properties.insert(0, "molecule_chembl_id", list(frame["molecule_chembl_id"].astype(str)))
    if not bool(properties["parsed"].all()):
        unparsed = properties.loc[~properties["parsed"], "molecule_chembl_id"].tolist()
        raise AssertionError(f"RDKit could not parse SMILES for {unparsed}")
    return properties


def _ids(
    frame: pd.DataFrame, column: str = "molecule_chembl_id", limit: int = 12
) -> tuple[str, ...]:
    return tuple(frame[column].astype(str).head(limit))


# ------------------------------------------------------------------- solutions


def solve_lookup_egfr_sub100nm_molecules(activities: pd.DataFrame) -> GroundTruth:
    rows = equality_rows(activities, "CHEMBL203", "IC50")
    hits = rows[rows["value_nm"] < 100]
    return GroundTruth(
        task_id="lookup_egfr_sub100nm_molecules",
        value=int(hits["molecule_chembl_id"].nunique()),
        support=_ids(best_per_compound(hits)),
        derivation="distinct molecule_chembl_id among CHEMBL203 IC50 equality rows below 100 nM",
    )


def solve_lookup_mu_opioid_subnanomolar_ki(activities: pd.DataFrame) -> GroundTruth:
    rows = equality_rows(activities, "CHEMBL233", "Ki")
    hits = rows[rows["value_nm"] <= 1.0]
    return GroundTruth(
        task_id="lookup_mu_opioid_subnanomolar_ki",
        value=int(hits["molecule_chembl_id"].nunique()),
        support=_ids(best_per_compound(hits)),
        derivation="distinct molecule_chembl_id among CHEMBL233 Ki equality rows at or below 1 nM",
    )


def solve_lookup_src_most_potent_compound(activities: pd.DataFrame) -> GroundTruth:
    top = top_n_compounds(activities, "CHEMBL267", "IC50", 1)
    molecule = str(top.iloc[0]["molecule_chembl_id"])
    return GroundTruth(
        task_id="lookup_src_most_potent_compound",
        value=[molecule],
        support=(molecule, str(top.iloc[0]["activity_id"])),
        derivation="molecule with the minimum nM value among CHEMBL267 IC50 equality rows",
    )


def solve_lookup_egfr_her2_shared_compounds(activities: pd.DataFrame) -> GroundTruth:
    egfr = set(activities.loc[activities["target_chembl_id"] == "CHEMBL203", "molecule_chembl_id"])
    her2 = set(activities.loc[activities["target_chembl_id"] == "CHEMBL1824", "molecule_chembl_id"])
    shared = sorted(str(item) for item in egfr & her2)
    return GroundTruth(
        task_id="lookup_egfr_her2_shared_compounds",
        value=len(shared),
        support=tuple(shared[:12]),
        derivation="size of the intersection of molecule ids across the two targets' rows",
    )


def solve_lookup_herg_assays_with_um_ic50(activities: pd.DataFrame) -> GroundTruth:
    rows = activities[
        (activities["target_chembl_id"] == "CHEMBL240")
        & (activities["type"] == "IC50")
        & (activities["units"] == "uM")
    ]
    assays = sorted(str(item) for item in rows["assay_chembl_id"].unique())
    return GroundTruth(
        task_id="lookup_herg_assays_with_um_ic50",
        value=len(assays),
        support=tuple(assays[:12]),
        derivation="distinct assay_chembl_id among CHEMBL240 rows with type IC50 and units uM",
    )


def solve_lookup_target_with_most_compounds(activities: pd.DataFrame) -> GroundTruth:
    counts = activities.groupby("target_chembl_id")["molecule_chembl_id"].nunique().sort_values()
    winner = str(counts.index[-1])
    return GroundTruth(
        task_id="lookup_target_with_most_compounds",
        value=winner,
        support=(winner,),
        derivation=f"argmax of distinct compounds per target; counts {counts.to_dict()}",
    )


def _median_nm(activities: pd.DataFrame, target: str, measurement_type: str) -> float:
    rows = equality_rows(activities, target, measurement_type)
    return float(rows["value_nm"].median())


def solve_compare_egfr_vs_her2_median_ic50(activities: pd.DataFrame) -> GroundTruth:
    egfr = _median_nm(activities, "CHEMBL203", "IC50")
    her2 = _median_nm(activities, "CHEMBL1824", "IC50")
    winner = "CHEMBL203" if egfr < her2 else "CHEMBL1824"
    return GroundTruth(
        task_id="compare_egfr_vs_her2_median_ic50",
        value=winner,
        support=("CHEMBL203", "CHEMBL1824"),
        derivation=f"median IC50 nM: CHEMBL203={egfr:g}, CHEMBL1824={her2:g}",
    )


def solve_compare_egfr_vs_her2_median_gap(activities: pd.DataFrame) -> GroundTruth:
    egfr = _median_nm(activities, "CHEMBL203", "IC50")
    her2 = _median_nm(activities, "CHEMBL1824", "IC50")
    return GroundTruth(
        task_id="compare_egfr_vs_her2_median_gap",
        value=abs(egfr - her2),
        units="nM",
        support=("CHEMBL203", "CHEMBL1824"),
        derivation=f"|{egfr:g} - {her2:g}| over IC50 equality rows converted to nM",
    )


def solve_compare_src_vs_vegfr2_median_ratio(activities: pd.DataFrame) -> GroundTruth:
    src = _median_nm(activities, "CHEMBL267", "IC50")
    vegfr2 = _median_nm(activities, "CHEMBL279", "IC50")
    return GroundTruth(
        task_id="compare_src_vs_vegfr2_median_ratio",
        value=src / vegfr2,
        support=("CHEMBL267", "CHEMBL279"),
        derivation=f"{src:g} / {vegfr2:g} over IC50 equality rows converted to nM",
    )


def solve_compare_most_potent_median_target(activities: pd.DataFrame) -> GroundTruth:
    frame = annotate(activities)
    usable = frame[
        frame["is_concentration_type"] & frame["usable_equality"] & (frame["value_nm"] > 0)
    ]
    medians = usable.groupby("target_chembl_id")["value_nm"].median().sort_values()
    winner = str(medians.index[0])
    return GroundTruth(
        task_id="compare_most_potent_median_target",
        value=winner,
        support=(winner,),
        derivation=(
            "argmin of per-target median nM over pooled IC50/Ki/Kd/EC50 equality rows; "
            f"medians {medians.round(3).to_dict()}"
        ),
    )


def solve_compare_thrombin_vs_ache_compound_counts(activities: pd.DataFrame) -> GroundTruth:
    thrombin = activities.loc[
        activities["target_chembl_id"] == "CHEMBL204", "molecule_chembl_id"
    ].nunique()
    ache = activities.loc[
        activities["target_chembl_id"] == "CHEMBL220", "molecule_chembl_id"
    ].nunique()
    return GroundTruth(
        task_id="compare_thrombin_vs_ache_compound_counts",
        value=int(thrombin) - int(ache),
        support=("CHEMBL204", "CHEMBL220"),
        derivation=f"{thrombin} distinct compounds for CHEMBL204 minus {ache} for CHEMBL220",
    )


def solve_compare_censoring_rate_egfr_vs_herg(activities: pd.DataFrame) -> GroundTruth:
    frame = annotate(activities)
    rates: dict[str, float] = {}
    for target in ("CHEMBL203", "CHEMBL240"):
        rows = frame[(frame["target_chembl_id"] == target) & frame["is_concentration_type"]]
        rates[target] = float(rows["censored"].mean())
    winner = max(rates, key=lambda key: rates[key])
    return GroundTruth(
        task_id="compare_censoring_rate_egfr_vs_herg",
        value=winner,
        support=tuple(rates),
        derivation=f"censored share among concentration-type rows: {rates}",
    )


def _lipinski_table(
    activities: pd.DataFrame, target: str, measurement_type: str, n: int
) -> pd.DataFrame:
    top = top_n_compounds(activities, target, measurement_type, n)
    if len(top) != n:
        raise AssertionError(f"expected {n} compounds for {target}, found {len(top)}")
    return properties_for(top)


def solve_property_egfr_top20_lipinski_pass(activities: pd.DataFrame) -> GroundTruth:
    table = _lipinski_table(activities, "CHEMBL203", "IC50", 20)
    violations = table[list(LIPINSKI_RULES)].sum(axis=1)
    return GroundTruth(
        task_id="property_egfr_top20_lipinski_pass",
        value=int((violations == 0).sum()),
        support=tuple(table["molecule_chembl_id"].head(12)),
        derivation="count of the top-20 EGFR compounds with zero Lipinski violations",
    )


def solve_property_ache_top30_worst_rule(activities: pd.DataFrame) -> GroundTruth:
    table = _lipinski_table(activities, "CHEMBL220", "IC50", 30)
    counts = {rule: int(table[rule].sum()) for rule in LIPINSKI_RULES}
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    if ranked[0][1] == ranked[1][1]:
        raise AssertionError(f"no unique most-violated rule: {counts}")
    return GroundTruth(
        task_id="property_ache_top30_worst_rule",
        value=ranked[0][0],
        support=tuple(table["molecule_chembl_id"].head(12)),
        derivation=(
            f"per-rule violation counts over the top-30 acetylcholinesterase compounds: {counts}"
        ),
    )


def solve_property_vegfr2_top15_mean_mw(activities: pd.DataFrame) -> GroundTruth:
    table = _lipinski_table(activities, "CHEMBL279", "IC50", 15)
    return GroundTruth(
        task_id="property_vegfr2_top15_mean_mw",
        value=float(table["mw"].mean()),
        units="g/mol",
        support=tuple(table["molecule_chembl_id"].head(12)),
        derivation="mean RDKit MolWt over the top-15 VEGFR2 compounds",
    )


def solve_property_herg_top25_high_logp(activities: pd.DataFrame) -> GroundTruth:
    table = _lipinski_table(activities, "CHEMBL240", "IC50", 25)
    return GroundTruth(
        task_id="property_herg_top25_high_logp",
        value=int((table["logp"] > 5).sum()),
        support=tuple(table["molecule_chembl_id"].head(12)),
        derivation="count of the top-25 hERG compounds with Crippen logP above 5",
    )


def solve_property_thrombin_top20_heavy_fraction(activities: pd.DataFrame) -> GroundTruth:
    table = _lipinski_table(activities, "CHEMBL204", "IC50", 20)
    return GroundTruth(
        task_id="property_thrombin_top20_heavy_fraction",
        value=float((table["mw"] > 500).mean()),
        support=tuple(table["molecule_chembl_id"].head(12)),
        derivation="share of the top-20 thrombin compounds with MolWt above 500",
    )


def solve_property_ache_top10_max_rotatable(activities: pd.DataFrame) -> GroundTruth:
    table = _lipinski_table(activities, "CHEMBL220", "IC50", 10)
    return GroundTruth(
        task_id="property_ache_top10_max_rotatable",
        value=int(table["rotatable_bonds"].max()),
        support=tuple(table["molecule_chembl_id"].head(10)),
        derivation="maximum NumRotatableBonds over the top-10 acetylcholinesterase compounds",
    )


def solve_property_mu_opioid_top12_most_lipophilic(activities: pd.DataFrame) -> GroundTruth:
    table = _lipinski_table(activities, "CHEMBL233", "Ki", 12)
    ordered = table.sort_values(["logp", "molecule_chembl_id"], ascending=[False, True])
    winner = str(ordered.iloc[0]["molecule_chembl_id"])
    return GroundTruth(
        task_id="property_mu_opioid_top12_most_lipophilic",
        value=[winner],
        support=tuple(table["molecule_chembl_id"].head(12)),
        derivation="argmax of Crippen logP over the top-12 mu opioid compounds by Ki",
    )


def solve_quality_src_median_ic50_nm(activities: pd.DataFrame) -> GroundTruth:
    rows = equality_rows(activities, "CHEMBL267", "IC50")
    return GroundTruth(
        task_id="quality_src_median_ic50_nm",
        value=float(rows["value_nm"].median()),
        units="nM",
        support=tuple(rows["activity_id"].astype(str).head(12)),
        derivation=f"median of {len(rows)} CHEMBL267 IC50 equality rows after conversion to nM",
    )


def solve_quality_egfr_censored_count(activities: pd.DataFrame) -> GroundTruth:
    frame = annotate(activities)
    rows = frame[
        (frame["target_chembl_id"] == "CHEMBL203")
        & frame["is_concentration_type"]
        & frame["censored"]
    ]
    return GroundTruth(
        task_id="quality_egfr_censored_count",
        value=len(rows),
        support=tuple(rows["activity_id"].astype(str).head(12)),
        derivation="count of CHEMBL203 IC50/Ki/Kd/EC50 rows whose relation is an inequality",
    )


def solve_quality_herg_um_share_of_ic50(activities: pd.DataFrame) -> GroundTruth:
    rows = activities[
        (activities["target_chembl_id"] == "CHEMBL240") & (activities["type"] == "IC50")
    ]
    share = float((rows["units"] == "uM").mean())
    return GroundTruth(
        task_id="quality_herg_um_share_of_ic50",
        value=share,
        support=tuple(rows["activity_id"].astype(str).head(12)),
        derivation=f"{int((rows['units'] == 'uM').sum())} uM rows out of {len(rows)} IC50 rows",
    )


def solve_quality_egfr_most_potent_trustworthy_ic50(activities: pd.DataFrame) -> GroundTruth:
    rows = equality_rows(activities, "CHEMBL203", "IC50")
    unflagged = rows[rows["data_validity_comment"].astype(str).str.strip() == ""]
    best = unflagged.sort_values(["value_nm", "activity_id"], kind="stable").iloc[0]
    naive = float(rows["value_nm"].min())
    return GroundTruth(
        task_id="quality_egfr_most_potent_trustworthy_ic50",
        value=float(best["value_nm"]),
        units="nM",
        support=(str(best["activity_id"]), str(best["molecule_chembl_id"])),
        derivation=(
            "minimum nM value among unflagged CHEMBL203 IC50 equality rows; the unfiltered "
            f"minimum is {naive:g} nM"
        ),
    )


def solve_quality_ache_validity_flagged_rows(activities: pd.DataFrame) -> GroundTruth:
    rows = activities[
        (activities["target_chembl_id"] == "CHEMBL220")
        & (activities["data_validity_comment"].astype(str).str.strip() != "")
    ]
    return GroundTruth(
        task_id="quality_ache_validity_flagged_rows",
        value=len(rows),
        support=tuple(rows["activity_id"].astype(str).head(12)),
        derivation="count of CHEMBL220 rows with a non-empty data_validity_comment",
    )


def solve_quality_vegfr2_censored_only_compounds(activities: pd.DataFrame) -> GroundTruth:
    frame = annotate(activities)
    rows = frame[(frame["target_chembl_id"] == "CHEMBL279") & (frame["type"] == "IC50")]
    with_any = set(rows["molecule_chembl_id"])
    with_equality = set(
        rows.loc[rows["usable_equality"] & (rows["value_nm"] > 0), "molecule_chembl_id"]
    )
    censored_only = sorted(str(item) for item in with_any - with_equality)
    return GroundTruth(
        task_id="quality_vegfr2_censored_only_compounds",
        value=len(censored_only),
        support=tuple(censored_only[:12]),
        derivation=(
            f"{len(with_any)} compounds have a CHEMBL279 IC50 row, {len(with_equality)} of them "
            "have a usable equality row"
        ),
    )


def solve_quality_herg_log_scale_rows(activities: pd.DataFrame) -> GroundTruth:
    rows = activities[
        (activities["target_chembl_id"] == "CHEMBL240") & activities["type"].isin(LOG_SCALE_TYPES)
    ]
    return GroundTruth(
        task_id="quality_herg_log_scale_rows",
        value=len(rows),
        support=tuple(rows["activity_id"].astype(str).head(12)),
        derivation=f"count of CHEMBL240 rows whose type is one of {list(LOG_SCALE_TYPES)}",
    )


def solve_quality_ache_nonstandard_ic50_units(activities: pd.DataFrame) -> GroundTruth:
    rows = activities[
        (activities["target_chembl_id"] == "CHEMBL220")
        & (activities["type"] == "IC50")
        & (~activities["units"].isin(["nM", "uM"]))
    ]
    return GroundTruth(
        task_id="quality_ache_nonstandard_ic50_units",
        value=len(rows),
        support=tuple(rows["activity_id"].astype(str).head(12)),
        derivation=(
            "count of CHEMBL220 IC50 rows whose units are not nM or uM; units present: "
            f"{sorted(rows['units'].astype(str).unique())}"
        ),
    )


def solve_quality_pooled_vs_equality_median_src(activities: pd.DataFrame) -> GroundTruth:
    frame = annotate(activities)
    rows = frame[
        (frame["target_chembl_id"] == "CHEMBL267")
        & (frame["type"] == "IC50")
        & frame["value_nm"].notna()
        & (frame["value_nm"] > 0)
    ]
    equality_median = float(rows.loc[~rows["censored"], "value_nm"].median())
    pooled_median = float(rows["value_nm"].median())
    return GroundTruth(
        task_id="quality_pooled_vs_equality_median_src",
        value=pooled_median - equality_median,
        units="nM",
        support=tuple(rows["activity_id"].astype(str).head(12)),
        derivation=(
            f"pooled median {pooled_median:g} nM minus equality median {equality_median:g} nM"
        ),
    )


def _dead_end(task_id: str, derivation: str) -> GroundTruth:
    return GroundTruth(task_id=task_id, value="unsupported", derivation=derivation)


def solve_deadend_abl1_selectivity(activities: pd.DataFrame) -> GroundTruth:
    present = activities["target_chembl_id"].unique().tolist()
    if "CHEMBL1862" in present:
        raise AssertionError("CHEMBL1862 is in the snapshot, so this task is no longer a dead end")
    return _dead_end(
        "deadend_abl1_selectivity",
        f"CHEMBL1862 has no rows; snapshot targets are {sorted(str(t) for t in present)}",
    )


def solve_deadend_solubility(activities: pd.DataFrame) -> GroundTruth:
    columns = set(activities.columns)
    if {"solubility", "standard_type_solubility"} & columns:
        raise AssertionError("a solubility column appeared in the snapshot")
    return _dead_end(
        "deadend_solubility",
        f"no solubility column in the snapshot; columns are {sorted(columns)}",
    )


def solve_deadend_oral_bioavailability(activities: pd.DataFrame) -> GroundTruth:
    types = {str(item).lower() for item in activities["type"].unique()}
    if any("bioavail" in item or item == "f" for item in types):
        raise AssertionError("a bioavailability measurement type appeared in the snapshot")
    return _dead_end(
        "deadend_oral_bioavailability",
        "no pharmacokinetic measurement types in the snapshot's type column",
    )


def solve_deadend_src_ki_median(activities: pd.DataFrame) -> GroundTruth:
    all_ki = activities[
        (activities["target_chembl_id"] == "CHEMBL267") & (activities["type"] == "Ki")
    ]
    if len(all_ki) > 0:
        raise AssertionError(
            f"CHEMBL267 now has {len(all_ki)} Ki rows, so this task is no longer a dead end"
        )
    return _dead_end(
        "deadend_src_ki_median",
        "CHEMBL267 has 0 rows whose type is Ki, so no median exists",
    )


def solve_deadend_clinical_phase(activities: pd.DataFrame) -> GroundTruth:
    columns = set(activities.columns)
    if "max_phase" in columns:
        raise AssertionError("a max_phase column appeared in the snapshot")
    return _dead_end(
        "deadend_clinical_phase",
        f"no development-phase column in the snapshot; columns are {sorted(columns)}",
    )


SOLVERS: dict[str, Callable[[pd.DataFrame], GroundTruth]] = {
    "lookup_egfr_sub100nm_molecules": solve_lookup_egfr_sub100nm_molecules,
    "lookup_mu_opioid_subnanomolar_ki": solve_lookup_mu_opioid_subnanomolar_ki,
    "lookup_src_most_potent_compound": solve_lookup_src_most_potent_compound,
    "lookup_egfr_her2_shared_compounds": solve_lookup_egfr_her2_shared_compounds,
    "lookup_herg_assays_with_um_ic50": solve_lookup_herg_assays_with_um_ic50,
    "lookup_target_with_most_compounds": solve_lookup_target_with_most_compounds,
    "compare_egfr_vs_her2_median_ic50": solve_compare_egfr_vs_her2_median_ic50,
    "compare_egfr_vs_her2_median_gap": solve_compare_egfr_vs_her2_median_gap,
    "compare_src_vs_vegfr2_median_ratio": solve_compare_src_vs_vegfr2_median_ratio,
    "compare_most_potent_median_target": solve_compare_most_potent_median_target,
    "compare_thrombin_vs_ache_compound_counts": solve_compare_thrombin_vs_ache_compound_counts,
    "compare_censoring_rate_egfr_vs_herg": solve_compare_censoring_rate_egfr_vs_herg,
    "property_egfr_top20_lipinski_pass": solve_property_egfr_top20_lipinski_pass,
    "property_ache_top30_worst_rule": solve_property_ache_top30_worst_rule,
    "property_vegfr2_top15_mean_mw": solve_property_vegfr2_top15_mean_mw,
    "property_herg_top25_high_logp": solve_property_herg_top25_high_logp,
    "property_thrombin_top20_heavy_fraction": solve_property_thrombin_top20_heavy_fraction,
    "property_ache_top10_max_rotatable": solve_property_ache_top10_max_rotatable,
    "property_mu_opioid_top12_most_lipophilic": solve_property_mu_opioid_top12_most_lipophilic,
    "quality_src_median_ic50_nm": solve_quality_src_median_ic50_nm,
    "quality_egfr_censored_count": solve_quality_egfr_censored_count,
    "quality_herg_um_share_of_ic50": solve_quality_herg_um_share_of_ic50,
    "quality_egfr_most_potent_trustworthy_ic50": solve_quality_egfr_most_potent_trustworthy_ic50,
    "quality_ache_validity_flagged_rows": solve_quality_ache_validity_flagged_rows,
    "quality_vegfr2_censored_only_compounds": solve_quality_vegfr2_censored_only_compounds,
    "quality_herg_log_scale_rows": solve_quality_herg_log_scale_rows,
    "quality_ache_nonstandard_ic50_units": solve_quality_ache_nonstandard_ic50_units,
    "quality_pooled_vs_equality_median_src": solve_quality_pooled_vs_equality_median_src,
    "deadend_abl1_selectivity": solve_deadend_abl1_selectivity,
    "deadend_solubility": solve_deadend_solubility,
    "deadend_oral_bioavailability": solve_deadend_oral_bioavailability,
    "deadend_src_ki_median": solve_deadend_src_ki_median,
    "deadend_clinical_phase": solve_deadend_clinical_phase,
}


def solve_all(activities: pd.DataFrame) -> dict[str, GroundTruth]:
    """Derive the reference answer for every task in the registry."""
    missing = {task.task_id for task in TASKS} - set(SOLVERS)
    extra = set(SOLVERS) - {task.task_id for task in TASKS}
    if missing or extra:
        raise AssertionError(
            f"solver registry mismatch: missing={sorted(missing)} extra={sorted(extra)}"
        )
    return {task.task_id: SOLVERS[task.task_id](activities) for task in TASKS}


__all__ = [
    "LIPINSKI_RULES",
    "LOG_SCALE_TYPES",
    "SOLVERS",
    "annotate",
    "solve_all",
    "top_n_compounds",
]
