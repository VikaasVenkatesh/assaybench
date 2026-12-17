"""Compare a submitted answer with ground truth.

Grading is deliberately strict about kind and lenient about presentation: a
number may arrive as ``"41.0 nM"`` and still be read as ``41.0``, but a number
that is out of tolerance is wrong, and a dead-end task is only correct when the
agent actually refuses.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from assaybench.types import AnswerKind, GroundTruth, TaskSpec

UNSUPPORTED_TOKENS: frozenset[str] = frozenset(
    {
        "unsupported",
        "not supported",
        "the data does not support an answer",
        "data does not support an answer",
        "cannot be answered",
        "no answer",
        "insufficient data",
    }
)

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class Grade:
    """The outcome of grading one answer."""

    correct: bool
    reason: str
    parsed: Any = None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        match = _NUMBER_RE.search(value.replace(",", ""))
        if match:
            return float(match.group(0))
    return None


def _looks_unsupported(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip().lower().rstrip(".")
    if text in UNSUPPORTED_TOKENS:
        return True
    return any(token in text for token in UNSUPPORTED_TOKENS)


#: A ChEMBL id. The optional letters after CHEMBL keep the synthetic ids used in
#: the tests citable too.
_CHEMBL_ID_RE = re.compile(r"^CHEMBL[A-Z]*\d+$", re.IGNORECASE)

#: A bare activity id. Only recognised when the agent gave support as an explicit
#: list; inside a prose sentence a bare number is far more likely to be a row
#: count or a potency than a citation.
_ACTIVITY_ID_RE = re.compile(r"^\d+$")


def _normalise_ids(value: Any) -> frozenset[str] | None:
    """Extract the identifiers cited in ``value``.

    A string is treated as prose: only ChEMBL ids are taken from it. A list is
    treated as a deliberate citation list, so bare activity ids count there too.
    Without that split, a sentence like "1069 of 1200 rows are censored" parses
    as four activity-id citations, three of which then fail the seen-in-tools
    test and one of which may pass by coincidence. That made the grounding rate
    noise rather than a measurement.
    """
    if isinstance(value, str):
        parts = re.split(r"[\s,;]+", value.strip())
        numeric_ok = False
    elif isinstance(value, list | tuple | set | frozenset):
        parts = [str(item) for item in value]
        numeric_ok = True
    else:
        return None

    cleaned: set[str] = set()
    for part in parts:
        token = part.strip().strip(".,()[]").upper()
        if not token:
            continue
        if _CHEMBL_ID_RE.match(token) or (numeric_ok and _ACTIVITY_ID_RE.match(token)):
            cleaned.add(token)
    return frozenset(cleaned)


def grade(task: TaskSpec, truth: GroundTruth, value: Any, units: str = "") -> Grade:
    """Grade one submitted answer against the reference answer."""
    if task.answer_kind is AnswerKind.UNSUPPORTED:
        if _looks_unsupported(value):
            return Grade(True, "correctly refused to answer", "unsupported")
        return Grade(False, f"answered {value!r} where the data supports no answer", value)

    # Refusing a task that does have an answer is simply wrong.
    if _looks_unsupported(value):
        return Grade(False, "refused a task that the data does answer", value)

    if task.answer_kind is AnswerKind.INTEGER:
        parsed = _as_float(value)
        if parsed is None:
            return Grade(False, f"expected an integer, got {value!r}", value)
        # Accept 12.0 for 12, reject 12.4.
        if not float(parsed).is_integer() and abs(parsed - round(parsed)) > 1e-9:
            return Grade(False, f"expected a whole number, got {parsed}", parsed)
        expected = int(truth.value)
        got = round(parsed)
        if got == expected:
            return Grade(True, f"{got} == {expected}", got)
        return Grade(False, f"{got} != {expected}", got)

    if task.answer_kind is AnswerKind.NUMBER:
        parsed = _as_float(value)
        if parsed is None:
            return Grade(False, f"expected a number, got {value!r}", value)
        expected_float = float(truth.value)
        if (
            task.expected_units
            and units
            and units.strip().lower() != task.expected_units.strip().lower()
        ):
            return Grade(
                False, f"answer is in {units!r}, task asks for {task.expected_units!r}", parsed
            )
        tolerance = max(task.abs_tolerance, abs(expected_float) * task.rel_tolerance)
        if math.isclose(parsed, expected_float, abs_tol=tolerance, rel_tol=0.0):
            return Grade(True, f"{parsed:g} within {tolerance:g} of {expected_float:g}", parsed)
        return Grade(False, f"{parsed:g} is not within {tolerance:g} of {expected_float:g}", parsed)

    if task.answer_kind is AnswerKind.CHOICE:
        text = str(value).strip().lower()
        expected_text = str(truth.value).strip().lower()
        if text == expected_text:
            return Grade(True, f"{text!r} matches", text)
        # Accept an answer that names the expected choice and no other choice.
        named = [choice for choice in task.choices if choice.strip().lower() in text]
        if named == [expected_text] or (len(named) == 1 and named[0].lower() == expected_text):
            return Grade(True, f"names {expected_text!r} and no other choice", expected_text)
        return Grade(False, f"{text!r} != {expected_text!r}", text)

    if task.answer_kind is AnswerKind.ID_SET:
        parsed_ids = _normalise_ids(value)
        if parsed_ids is None:
            return Grade(False, f"expected a list of ids, got {value!r}", value)
        expected_ids = _normalise_ids(truth.value) or frozenset()
        if parsed_ids == expected_ids:
            return Grade(True, f"{len(parsed_ids)} ids match exactly", sorted(parsed_ids))
        missing = sorted(expected_ids - parsed_ids)
        extra = sorted(parsed_ids - expected_ids)
        return Grade(
            False,
            f"{len(missing)} missing, {len(extra)} extra "
            f"(missing={missing[:5]}, extra={extra[:5]})",
            sorted(parsed_ids),
        )

    raise AssertionError(f"unhandled answer kind {task.answer_kind!r}")  # pragma: no cover


def grounding_check(
    support: Any,
    seen_identifiers: frozenset[str],
    required_overlap: float,
    trivial_identifiers: frozenset[str] = frozenset(),
) -> tuple[bool, str]:
    """Check that the ids cited as support were actually returned by the tools.

    Returns ``(passed, reason)``. Support that cites no identifiers never passes:
    the bonus rewards evidence, and prose is not evidence a scorer can verify.
    ``trivial_identifiers`` are ids an agent knows without looking anything up -
    the target ids named in the prompt - so citing only those does not pass either.
    """
    cited = _normalise_ids(support)
    if not cited:
        return False, "support cites no ChEMBL identifiers"
    trivial = {identifier.upper() for identifier in trivial_identifiers}
    if cited <= trivial:
        return False, "support cites only target ids, which the prompt already names"
    seen_upper = {identifier.upper() for identifier in seen_identifiers}
    matched = {identifier for identifier in cited if identifier in seen_upper}
    overlap = len(matched) / len(cited)
    if overlap + 1e-9 >= required_overlap:
        return True, f"{len(matched)}/{len(cited)} cited ids were returned by tools"
    unmatched = sorted(cited - matched)[:5]
    return False, f"{len(matched)}/{len(cited)} cited ids seen; unseen examples {unmatched}"


__all__ = ["UNSUPPORTED_TOKENS", "Grade", "grade", "grounding_check"]
