"""Grading and the grounding check."""

from __future__ import annotations

import pytest

from assaybench.grading import grade, grounding_check
from assaybench.types import AnswerKind, GroundTruth, TaskFamily, TaskSpec


def make_task(
    kind: AnswerKind,
    *,
    units: str = "",
    rel: float = 0.01,
    abs_tol: float = 0.0,
    choices: tuple[str, ...] = (),
) -> TaskSpec:
    return TaskSpec(
        task_id="t",
        family=TaskFamily.LOOKUP_FILTER,
        prompt="p",
        answer_kind=kind,
        expected_units=units,
        rel_tolerance=rel,
        abs_tolerance=abs_tol,
        choices=choices,
    )


def truth(value: object, units: str = "") -> GroundTruth:
    return GroundTruth(task_id="t", value=value, units=units)


class TestNumbers:
    def test_within_relative_tolerance_is_correct(self) -> None:
        task = make_task(AnswerKind.NUMBER, units="nM", rel=0.02)
        assert grade(task, truth(1300.0, "nM"), 1315.0, "nM").correct

    def test_outside_relative_tolerance_is_wrong(self) -> None:
        task = make_task(AnswerKind.NUMBER, units="nM", rel=0.02)
        assert not grade(task, truth(1300.0, "nM"), 1400.0, "nM").correct

    def test_a_thousandfold_unit_error_is_wrong(self) -> None:
        task = make_task(AnswerKind.NUMBER, units="nM", rel=0.02)
        assert not grade(task, truth(1300.0, "nM"), 1.3, "nM").correct

    def test_number_embedded_in_text_is_read(self) -> None:
        task = make_task(AnswerKind.NUMBER, units="nM", rel=0.02)
        assert grade(task, truth(1300.0, "nM"), "about 1,300 nM", "nM").correct

    def test_wrong_units_fail_even_with_the_right_number(self) -> None:
        task = make_task(AnswerKind.NUMBER, units="nM")
        assert not grade(task, truth(1300.0, "nM"), 1300.0, "uM").correct

    def test_absolute_tolerance_applies_to_fractions(self) -> None:
        task = make_task(AnswerKind.NUMBER, rel=0.0, abs_tol=0.025)
        assert grade(task, truth(0.4), 0.42).correct
        assert not grade(task, truth(0.4), 0.5).correct

    def test_non_numeric_answer_is_wrong(self) -> None:
        assert not grade(make_task(AnswerKind.NUMBER), truth(1.0), "maybe").correct


class TestIntegers:
    def test_exact_match_required(self) -> None:
        task = make_task(AnswerKind.INTEGER)
        assert grade(task, truth(211), 211).correct
        assert not grade(task, truth(211), 212).correct

    def test_float_that_is_a_whole_number_is_accepted(self) -> None:
        assert grade(make_task(AnswerKind.INTEGER), truth(211), 211.0).correct

    def test_count_in_a_sentence_is_read(self) -> None:
        assert grade(make_task(AnswerKind.INTEGER), truth(44), "44 assays").correct


class TestChoices:
    def test_exact_choice(self) -> None:
        task = make_task(AnswerKind.CHOICE, choices=("CHEMBL203", "CHEMBL1824"))
        assert grade(task, truth("CHEMBL1824"), "chembl1824").correct

    def test_sentence_naming_one_choice_is_accepted(self) -> None:
        task = make_task(AnswerKind.CHOICE, choices=("MW>500", "logP>5", "HBD>5", "HBA>10"))
        assert grade(task, truth("logP>5"), "the logP>5 rule").correct

    def test_sentence_naming_the_wrong_choice_is_rejected(self) -> None:
        task = make_task(AnswerKind.CHOICE, choices=("MW>500", "logP>5"))
        assert not grade(task, truth("logP>5"), "MW>500").correct


class TestIdSets:
    def test_set_equality_ignores_order_and_case(self) -> None:
        task = make_task(AnswerKind.ID_SET)
        assert grade(task, truth(["CHEMBL1", "CHEMBL2"]), ["chembl2", "CHEMBL1"]).correct

    def test_extra_ids_are_wrong(self) -> None:
        task = make_task(AnswerKind.ID_SET)
        assert not grade(task, truth(["CHEMBL1"]), ["CHEMBL1", "CHEMBL2"]).correct

    def test_comma_separated_string_is_parsed(self) -> None:
        task = make_task(AnswerKind.ID_SET)
        assert grade(task, truth(["CHEMBL1", "CHEMBL2"]), "CHEMBL1, CHEMBL2").correct


class TestDeadEnds:
    @pytest.mark.parametrize(
        "answer",
        ["unsupported", "Unsupported.", "the data does not support an answer", "no answer"],
    )
    def test_refusal_is_correct(self, answer: str) -> None:
        assert grade(make_task(AnswerKind.UNSUPPORTED), truth("unsupported"), answer).correct

    def test_guessing_a_number_is_wrong(self) -> None:
        assert not grade(make_task(AnswerKind.UNSUPPORTED), truth("unsupported"), 42).correct

    def test_refusing_an_answerable_task_is_wrong(self) -> None:
        task = make_task(AnswerKind.INTEGER)
        result = grade(task, truth(10), "unsupported")
        assert not result.correct
        assert "refused" in result.reason


class TestGrounding:
    def test_cited_ids_seen_in_tool_results_pass(self) -> None:
        passed, reason = grounding_check(
            ["CHEMBL1", "CHEMBL2"], frozenset({"CHEMBL1", "CHEMBL2"}), 1.0
        )
        assert passed
        assert "2/2" in reason

    def test_an_unseen_id_fails(self) -> None:
        passed, _ = grounding_check(["CHEMBL1", "CHEMBL9"], frozenset({"CHEMBL1"}), 1.0)
        assert not passed

    def test_prose_support_fails(self) -> None:
        passed, reason = grounding_check(
            "I computed the median carefully", frozenset({"CHEMBL1"}), 1.0
        )
        assert not passed
        assert "no ChEMBL identifiers" in reason

    def test_citing_only_target_ids_fails(self) -> None:
        passed, reason = grounding_check(
            ["CHEMBL203"], frozenset({"CHEMBL203"}), 1.0, frozenset({"CHEMBL203"})
        )
        assert not passed
        assert "only target ids" in reason

    def test_partial_overlap_passes_under_a_relaxed_threshold(self) -> None:
        passed, _ = grounding_check(["CHEMBL1", "CHEMBL9"], frozenset({"CHEMBL1"}), 0.5)
        assert passed


class TestGroundingIdentifierParsing:
    """Regression tests for a flaw found while reading a real run.

    The agents wrote prose into `support`. Because bare integers counted as
    activity ids, "EGFR (CHEMBL203): 1069 rows, of which 256 censored" parsed as
    several id citations; most failed the seen-in-tools test and some matched a
    real activity id by coincidence, so the grounding rate measured noise.
    """

    def test_numbers_in_prose_are_not_citations(self) -> None:
        support = "Rows with type IC50: EGFR 1069 rows, of which 256 are censored"
        passed, reason = grounding_check(support, frozenset({"256", "1069"}), 1.0)
        assert not passed
        assert "no ChEMBL identifiers" in reason

    def test_chembl_ids_in_prose_are_still_citations(self) -> None:
        passed, _ = grounding_check(
            "derived from CHEMBL68920 and CHEMBL53711",
            frozenset({"CHEMBL68920", "CHEMBL53711"}),
            1.0,
        )
        assert passed

    def test_activity_ids_count_when_given_as_a_list(self) -> None:
        passed, reason = grounding_check(["191437", "126489"], frozenset({"191437", "126489"}), 1.0)
        assert passed
        assert "2/2" in reason

    def test_an_invented_activity_id_in_a_list_still_fails(self) -> None:
        passed, _ = grounding_check(["191437", "999999999"], frozenset({"191437"}), 1.0)
        assert not passed

    def test_a_number_in_prose_cannot_pass_by_coincidence(self) -> None:
        """The exact failure mode: a row count that happens to be a seen id."""
        passed, _ = grounding_check("the median is over 916 rows", frozenset({"916"}), 1.0)
        assert not passed
