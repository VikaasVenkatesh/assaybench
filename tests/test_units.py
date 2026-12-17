"""Unit normalisation: conversion, censoring and the rows that must be rejected."""

from __future__ import annotations

import math

import pytest

from assaybench.units import Measurement, normalise, pchembl_from_nm


@pytest.mark.parametrize(
    ("value", "units", "expected_nm"),
    [
        (41.0, "nM", 41.0),
        (0.041, "uM", 41.0),
        (0.000041, "mM", 41.0),
        (4.1e-8, "M", 41.0),
        (41000.0, "pM", 41.0),
    ],
)
def test_equivalent_concentrations_convert_to_the_same_nm(
    value: float, units: str, expected_nm: float
) -> None:
    measurement = normalise("=", value, units)
    assert measurement.value_nm is not None
    assert math.isclose(measurement.value_nm, expected_nm, rel_tol=1e-9)
    assert measurement.usable_as_equality


@pytest.mark.parametrize("relation", [">", ">=", "<", "<=", ">>"])
def test_inequalities_are_censored_and_never_equalities(relation: str) -> None:
    measurement = normalise(relation, 10000.0, "nM")
    assert measurement.censored
    assert not measurement.usable_as_equality
    assert measurement.value_nm == 10000.0


@pytest.mark.parametrize("relation", ["=", "~"])
def test_equality_relations_are_usable(relation: str) -> None:
    assert normalise(relation, 5.0, "nM").usable_as_equality


def test_blank_relation_is_not_an_equality() -> None:
    measurement = normalise("", 5.0, "nM")
    assert not measurement.usable_as_equality
    assert measurement.reason == "missing relation"


@pytest.mark.parametrize("units", ["%", "ug ml-1", "min-1", "Ke nM-1", "uM l-1", ""])
def test_non_concentration_units_are_rejected(units: str) -> None:
    measurement = normalise("=", 50.0, units)
    assert measurement.value_nm is None
    assert "non-concentration" in measurement.reason


def test_unrecognised_units_are_reported_as_such() -> None:
    measurement = normalise("=", 50.0, "furlongs")
    assert measurement.value_nm is None
    assert "unrecognised units" in measurement.reason


@pytest.mark.parametrize("value", [None, float("nan"), "", "  "])
def test_missing_values_are_rejected(value: object) -> None:
    assert normalise("=", value, "nM").reason == "missing value"


def test_non_numeric_value_is_rejected() -> None:
    assert "non-numeric" in normalise("=", "about ten", "nM").reason


def test_measurement_is_immutable() -> None:
    measurement = normalise("=", 1.0, "nM")
    assert isinstance(measurement, Measurement)
    with pytest.raises(AttributeError):
        measurement.value_nm = 2.0  # type: ignore[misc]


def test_pchembl_conversion_matches_chembl_convention() -> None:
    assert math.isclose(pchembl_from_nm(41.0), 7.387216, rel_tol=1e-6)
    with pytest.raises(ValueError, match="positive"):
        pchembl_from_nm(0.0)
