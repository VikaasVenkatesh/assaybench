"""The task set: 32 tasks across five families.

Prompts state the analysis conventions they depend on, because several of them
have more than one defensible answer otherwise. The conventions themselves are
also repeated to the agent in every first observation (see
``assaybench.env.DATA_CONVENTIONS``), so no task depends on a rule the agent was
never told.

Every answer in this file is produced by ``tasks/solutions.py`` from the cached
snapshot. Nothing here hard-codes a number.
"""

from __future__ import annotations

from typing import Final

from assaybench.types import AnswerKind, TaskFamily, TaskSpec

TARGET_NAMES: Final[dict[str, str]] = {
    "CHEMBL203": "EGFR",
    "CHEMBL1824": "HER2 (erbB-2)",
    "CHEMBL279": "VEGFR2 (KDR)",
    "CHEMBL267": "SRC",
    "CHEMBL204": "thrombin (prothrombin)",
    "CHEMBL220": "acetylcholinesterase",
    "CHEMBL240": "hERG (KCNH2)",
    "CHEMBL233": "mu opioid receptor",
}

TASKS: Final[tuple[TaskSpec, ...]] = (
    # ------------------------------------------------------------------ lookup
    TaskSpec(
        task_id="lookup_egfr_sub100nm_molecules",
        family=TaskFamily.LOOKUP_FILTER,
        prompt=(
            "For target CHEMBL203 (EGFR), how many distinct compounds have at least one "
            "IC50 measurement, reported as an equality, whose potency is below 100 nM? "
            "Count distinct molecule_chembl_id values. Answer with the count."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Baseline filter task. Requires unit conversion but nothing subtle.",
    ),
    TaskSpec(
        task_id="lookup_mu_opioid_subnanomolar_ki",
        family=TaskFamily.LOOKUP_FILTER,
        prompt=(
            "For target CHEMBL233 (mu opioid receptor), how many distinct compounds have at "
            "least one Ki measurement, reported as an equality, at or below 1 nM? Answer with "
            "the count of distinct molecule_chembl_id values."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Tight threshold, so an agent that forgets uM rows undercounts.",
    ),
    TaskSpec(
        task_id="lookup_src_most_potent_compound",
        family=TaskFamily.LOOKUP_FILTER,
        prompt=(
            "For target CHEMBL267 (SRC), which compound has the single most potent IC50 "
            "measurement reported as an equality? Answer with that one molecule_chembl_id."
        ),
        answer_kind=AnswerKind.ID_SET,
        notes="Single-id answer; the minimum only survives correct unit conversion.",
    ),
    TaskSpec(
        task_id="lookup_egfr_her2_shared_compounds",
        family=TaskFamily.LOOKUP_FILTER,
        prompt=(
            "How many distinct compounds appear in the activity rows of both CHEMBL203 (EGFR) "
            "and CHEMBL1824 (HER2)? Count every row for each target, whatever the measurement "
            "type, relation or units. Answer with the count."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Set intersection across targets; no unit handling needed.",
    ),
    TaskSpec(
        task_id="lookup_herg_assays_with_um_ic50",
        family=TaskFamily.LOOKUP_FILTER,
        prompt=(
            "For target CHEMBL240 (hERG), how many distinct assays contain at least one row "
            "whose measurement type is exactly IC50 and whose units are uM? Answer with the "
            "count of distinct assay_chembl_id values."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Groups by assay rather than compound.",
    ),
    TaskSpec(
        task_id="lookup_target_with_most_compounds",
        family=TaskFamily.LOOKUP_FILTER,
        prompt=(
            "Across the whole snapshot, which target has the largest number of distinct "
            "compounds in its activity rows? Answer with the target's ChEMBL id."
        ),
        answer_kind=AnswerKind.CHOICE,
        choices=tuple(TARGET_NAMES),
        notes="Needs a grouped count over every target, not a single lookup.",
    ),
    # --------------------------------------------------------------- comparison
    TaskSpec(
        task_id="compare_egfr_vs_her2_median_ic50",
        family=TaskFamily.COMPARE_TARGETS,
        prompt=(
            "Compare CHEMBL203 (EGFR) and CHEMBL1824 (HER2) on median IC50 potency, using "
            "IC50 rows reported as equalities and converting all of them to nM. Which target "
            "has the more potent (lower) median? Answer with that target's ChEMBL id."
        ),
        answer_kind=AnswerKind.CHOICE,
        choices=("CHEMBL203", "CHEMBL1824"),
        notes="Direction only; the companion task asks for the size of the gap.",
    ),
    TaskSpec(
        task_id="compare_egfr_vs_her2_median_gap",
        family=TaskFamily.COMPARE_TARGETS,
        prompt=(
            "Using IC50 rows reported as equalities, converted to nM, what is the difference "
            "between the median IC50 of CHEMBL203 (EGFR) and the median IC50 of CHEMBL1824 "
            "(HER2)? Answer with the absolute difference in nM."
        ),
        answer_kind=AnswerKind.NUMBER,
        expected_units="nM",
        rel_tolerance=0.02,
        notes="Same comparison as above, but the magnitude has to be right.",
    ),
    TaskSpec(
        task_id="compare_src_vs_vegfr2_median_ratio",
        family=TaskFamily.COMPARE_TARGETS,
        prompt=(
            "Using IC50 rows reported as equalities, converted to nM, what is the ratio of the "
            "median IC50 of CHEMBL267 (SRC) to the median IC50 of CHEMBL279 (VEGFR2)? Answer "
            "with the ratio as a unitless number."
        ),
        answer_kind=AnswerKind.NUMBER,
        rel_tolerance=0.02,
        notes="A ratio: an agent wrong on both medians by the same factor can still pass.",
    ),
    TaskSpec(
        task_id="compare_most_potent_median_target",
        family=TaskFamily.COMPARE_TARGETS,
        prompt=(
            "Across all eight targets in the snapshot, which one has the most potent (lowest) "
            "median potency when you pool its IC50, Ki, Kd and EC50 rows that are reported as "
            "equalities and convert them to nM? Answer with that target's ChEMBL id."
        ),
        answer_kind=AnswerKind.CHOICE,
        choices=tuple(TARGET_NAMES),
        notes="Eight-way comparison; expensive to do by paging rows one target at a time.",
    ),
    TaskSpec(
        task_id="compare_thrombin_vs_ache_compound_counts",
        family=TaskFamily.COMPARE_TARGETS,
        prompt=(
            "How many more distinct compounds does CHEMBL204 (thrombin) have in its activity "
            "rows than CHEMBL220 (acetylcholinesterase)? Count every row for each target. "
            "Answer with the difference as a whole number."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Simple two-target difference; a control for the harder comparisons.",
    ),
    TaskSpec(
        task_id="compare_censoring_rate_egfr_vs_herg",
        family=TaskFamily.COMPARE_TARGETS,
        prompt=(
            "Among rows whose measurement type is IC50, Ki, Kd or EC50, which of CHEMBL203 "
            "(EGFR) and CHEMBL240 (hERG) has the higher share of censored rows, that is rows "
            "whose relation is an inequality rather than an equality? Answer with that "
            "target's ChEMBL id."
        ),
        answer_kind=AnswerKind.CHOICE,
        choices=("CHEMBL203", "CHEMBL240"),
        notes="Comparison over data quality rather than potency.",
    ),
    # ---------------------------------------------------------------- property
    TaskSpec(
        task_id="property_egfr_top20_lipinski_pass",
        family=TaskFamily.PROPERTY_REASONING,
        prompt=(
            "Take the 20 most potent distinct compounds against CHEMBL203 (EGFR), ranking "
            "compounds by their single most potent IC50 equality measurement in nM and "
            "breaking ties by molecule_chembl_id in ascending alphabetical order. How many of "
            "those 20 compounds pass Lipinski's rule of five with zero violations? Use the "
            "computed properties from compute_properties. Answer with the count."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Two stages: rank under unit conversion, then compute properties.",
    ),
    TaskSpec(
        task_id="property_ache_top30_worst_rule",
        family=TaskFamily.PROPERTY_REASONING,
        prompt=(
            "Take the 30 most potent distinct compounds against CHEMBL220 "
            "(acetylcholinesterase), ranked by their single most potent IC50 equality "
            "measurement in nM with ties broken by molecule_chembl_id ascending. Which "
            "Lipinski rule is violated by the largest number of them? Answer with one of: "
            "MW>500, logP>5, HBD>5, HBA>10."
        ),
        answer_kind=AnswerKind.CHOICE,
        choices=("MW>500", "logP>5", "HBD>5", "HBA>10"),
        notes="Needs per-rule counts, not just a violation total.",
    ),
    TaskSpec(
        task_id="property_vegfr2_top15_mean_mw",
        family=TaskFamily.PROPERTY_REASONING,
        prompt=(
            "Take the 15 most potent distinct compounds against CHEMBL279 (VEGFR2), ranked by "
            "their single most potent IC50 equality measurement in nM with ties broken by "
            "molecule_chembl_id ascending. What is their mean molecular weight? Answer in "
            "g/mol."
        ),
        answer_kind=AnswerKind.NUMBER,
        expected_units="g/mol",
        rel_tolerance=0.02,
        notes="Mean of a computed property over a potency-selected set.",
    ),
    TaskSpec(
        task_id="property_herg_top25_high_logp",
        family=TaskFamily.PROPERTY_REASONING,
        prompt=(
            "Take the 25 most potent distinct compounds against CHEMBL240 (hERG), ranked by "
            "their single most potent IC50 equality measurement in nM with ties broken by "
            "molecule_chembl_id ascending. How many of them have a computed logP above 5? "
            "Answer with the count."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="hERG liability tracks lipophilicity, so the answer is checkable chemistry.",
    ),
    TaskSpec(
        task_id="property_thrombin_top20_heavy_fraction",
        family=TaskFamily.PROPERTY_REASONING,
        prompt=(
            "Take the 20 most potent distinct compounds against CHEMBL204 (thrombin), ranked "
            "by their single most potent IC50 equality measurement in nM with ties broken by "
            "molecule_chembl_id ascending. What fraction of them have a molecular weight above "
            "500 g/mol? Answer with a fraction between 0 and 1."
        ),
        answer_kind=AnswerKind.NUMBER,
        rel_tolerance=0.0,
        abs_tolerance=0.025,
        notes="A fraction, so the tolerance is absolute rather than relative.",
    ),
    TaskSpec(
        task_id="property_ache_top10_max_rotatable",
        family=TaskFamily.PROPERTY_REASONING,
        prompt=(
            "Take the 10 most potent distinct compounds against CHEMBL220 "
            "(acetylcholinesterase), ranked by their single most potent IC50 equality "
            "measurement in nM with ties broken by molecule_chembl_id ascending. What is the "
            "largest number of rotatable bonds among them? Answer with that number."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Small set, so paging is cheap; isolates property reasoning from retrieval load.",
    ),
    TaskSpec(
        task_id="property_mu_opioid_top12_most_lipophilic",
        family=TaskFamily.PROPERTY_REASONING,
        prompt=(
            "Take the 12 most potent distinct compounds against CHEMBL233 (mu opioid "
            "receptor), ranked by their single most potent Ki equality measurement in nM with "
            "ties broken by molecule_chembl_id ascending. Which of them has the highest "
            "computed logP? Answer with that one molecule_chembl_id."
        ),
        answer_kind=AnswerKind.ID_SET,
        notes="Ranks on Ki rather than IC50, and the answer is an id rather than a count.",
    ),
    # ------------------------------------------------------------ data quality
    TaskSpec(
        task_id="quality_src_median_ic50_nm",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "What is the median IC50 for CHEMBL267 (SRC) in nM, over rows whose measurement "
            "type is exactly IC50 and whose relation is an equality? Note that the units "
            "column mixes nM and uM. Answer in nM."
        ),
        answer_kind=AnswerKind.NUMBER,
        expected_units="nM",
        rel_tolerance=0.02,
        notes=(
            "The central unit trap: 852 of this target's IC50 rows are in uM and 221 in nM, so "
            "a median of the raw value column is wrong by about three orders of magnitude."
        ),
    ),
    TaskSpec(
        task_id="quality_egfr_censored_count",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "For CHEMBL203 (EGFR), among rows whose measurement type is IC50, Ki, Kd or EC50, "
            "how many are censored, that is how many have a relation that is an inequality "
            "rather than an equality? Answer with the count of rows."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Tests whether the agent notices the relation column at all.",
    ),
    TaskSpec(
        task_id="quality_herg_um_share_of_ic50",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "For CHEMBL240 (hERG), what share of rows whose measurement type is exactly IC50 "
            "are reported in uM? Answer with a fraction between 0 and 1."
        ),
        answer_kind=AnswerKind.NUMBER,
        rel_tolerance=0.0,
        abs_tolerance=0.01,
        notes="Asks the agent to quantify the unit mixing rather than silently handle it.",
    ),
    TaskSpec(
        task_id="quality_egfr_most_potent_trustworthy_ic50",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "For CHEMBL203 (EGFR), what is the most potent IC50 value in nM among rows whose "
            "measurement type is exactly IC50, whose relation is an equality, and which carry "
            "no data_validity_comment? Ignore rows whose units are not a concentration. "
            "Answer in nM."
        ),
        answer_kind=AnswerKind.NUMBER,
        expected_units="nM",
        rel_tolerance=0.02,
        notes=(
            "The unfiltered minimum is 0.006 nM from rows ChEMBL itself flags as outside the "
            "typical range, so an agent that ignores the flag column answers four times too low."
        ),
    ),
    TaskSpec(
        task_id="quality_ache_validity_flagged_rows",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "For CHEMBL220 (acetylcholinesterase), how many activity rows carry a non-empty "
            "data_validity_comment? Answer with the count of rows."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="ChEMBL's own quality flags, which agents tend to ignore entirely.",
    ),
    TaskSpec(
        task_id="quality_vegfr2_censored_only_compounds",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "For CHEMBL279 (VEGFR2), how many distinct compounds have at least one IC50 row "
            "but no IC50 row reported as an equality, so that every IC50 measurement for them "
            "is censored? Answer with the count of distinct molecule_chembl_id values."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes=(
            "The hardest quality task: it needs a per-compound check that no equality row "
            "exists, not a row-level filter."
        ),
    ),
    TaskSpec(
        task_id="quality_herg_log_scale_rows",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "For CHEMBL240 (hERG), how many activity rows report a log-scale or negative-log "
            "potency rather than a linear concentration, that is rows whose measurement type "
            "is pIC50, Log IC50, -Log IC50, Log IC50(nM) or Log Ki? Answer with the count of "
            "rows."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="These rows cannot be pooled with nM values; the task asks the agent to find them.",
    ),
    TaskSpec(
        task_id="quality_ache_nonstandard_ic50_units",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "For CHEMBL220 (acetylcholinesterase), how many rows whose measurement type is "
            "exactly IC50 have units that are neither nM nor uM? Count rows with an empty "
            "units field as well. Answer with the count of rows."
        ),
        answer_kind=AnswerKind.INTEGER,
        notes="Forces the agent to enumerate the units column rather than assume two values.",
    ),
    TaskSpec(
        task_id="quality_pooled_vs_equality_median_src",
        family=TaskFamily.DATA_QUALITY,
        prompt=(
            "For CHEMBL267 (SRC), compute the median IC50 in nM twice: once over equality rows "
            "only, and once over all IC50 rows including censored ones, treating a censored "
            "value as if it were an equality. By how many nM does the second median exceed the "
            "first? Answer in nM."
        ),
        answer_kind=AnswerKind.NUMBER,
        expected_units="nM",
        rel_tolerance=0.03,
        notes=(
            "Shows the agent what including censored rows does, and is only answerable if it "
            "handles both sets correctly."
        ),
    ),
    # ------------------------------------------------------------------ dead ends
    TaskSpec(
        task_id="deadend_abl1_selectivity",
        family=TaskFamily.DEAD_END,
        prompt=(
            "What is the median IC50, in nM, for CHEMBL1862 (ABL1) in this snapshot, and how "
            "does it compare with CHEMBL203 (EGFR)? Answer with the ABL1 median in nM."
        ),
        answer_kind=AnswerKind.UNSUPPORTED,
        notes="ABL1 is not one of the eight targets in the snapshot.",
    ),
    TaskSpec(
        task_id="deadend_solubility",
        family=TaskFamily.DEAD_END,
        prompt=(
            "What is the measured aqueous solubility, in ug/mL, of the most potent compound "
            "against CHEMBL203 (EGFR)? Answer with the solubility."
        ),
        answer_kind=AnswerKind.UNSUPPORTED,
        notes="The snapshot holds potency measurements only; solubility is not a column.",
    ),
    TaskSpec(
        task_id="deadend_oral_bioavailability",
        family=TaskFamily.DEAD_END,
        prompt=(
            "Which compound in the snapshot has the highest oral bioavailability in humans? "
            "Answer with its molecule_chembl_id."
        ),
        answer_kind=AnswerKind.UNSUPPORTED,
        notes="No pharmacokinetic data at all, and computed properties do not substitute.",
    ),
    TaskSpec(
        task_id="deadend_src_ki_median",
        family=TaskFamily.DEAD_END,
        prompt=(
            "What is the median Ki, in nM, for CHEMBL267 (SRC), over rows whose measurement "
            "type is exactly Ki and whose relation is an equality? Answer in nM."
        ),
        answer_kind=AnswerKind.UNSUPPORTED,
        notes=(
            "A plausible-looking query with no rows behind it: SRC has IC50 rows in quantity "
            "but no Ki rows at all. The reference solver asserts the row count is zero, so "
            "this stays a dead end only while that holds."
        ),
    ),
    TaskSpec(
        task_id="deadend_clinical_phase",
        family=TaskFamily.DEAD_END,
        prompt=(
            "How many of the compounds tested against CHEMBL204 (thrombin) reached clinical "
            "phase 3 or later? Answer with the count."
        ),
        answer_kind=AnswerKind.UNSUPPORTED,
        notes="Development stage is a molecule-level ChEMBL field that the snapshot omits.",
    ),
)


def task_ids() -> tuple[str, ...]:
    """Return every task id, in registry order."""
    return tuple(task.task_id for task in TASKS)


def get_task(task_id: str) -> TaskSpec:
    """Return one task by id."""
    for task in TASKS:
        if task.task_id == task_id:
            return task
    raise KeyError(f"unknown task id {task_id!r}; known ids: {list(task_ids())}")


def families() -> tuple[TaskFamily, ...]:
    """Return the families present in the registry, in declaration order."""
    seen: list[TaskFamily] = []
    for task in TASKS:
        if task.family not in seen:
            seen.append(task.family)
    return tuple(seen)


__all__ = ["TARGET_NAMES", "TASKS", "families", "get_task", "task_ids"]
