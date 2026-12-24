from __future__ import annotations

import random
from fractions import Fraction

import pytest

from river import preprocessing, stats


def exact_ewvar(xs, fading_factor):
    alpha = Fraction(fading_factor)
    mean = Fraction(xs[0])
    sq_mean = mean**2
    for x in map(Fraction, xs[1:]):
        mean = alpha * x + (1 - alpha) * mean
        sq_mean = alpha * x**2 + (1 - alpha) * sq_mean
    return float(sq_mean - mean**2)


@pytest.mark.parametrize("fading_factor", [0.01, 0.1, 0.5, 0.9])
@pytest.mark.parametrize("offset", [0, 1e4, 1e8, 1.75e9])
def test_ewvar_matches_exact_arithmetic(offset, fading_factor):
    rng = random.Random(42)
    xs = [offset + rng.gauss(0, 1) for _ in range(100)]
    ewvar = stats.EWVar(fading_factor)
    for x in xs:
        ewvar.update(x)
        assert ewvar.get() >= 0
    assert ewvar.get() == pytest.approx(exact_ewvar(xs, fading_factor), rel=1e-5)


def test_ewvar_adapts_to_level_change():
    rng = random.Random(42)
    xs = [rng.gauss(0, 1) for _ in range(100)] + [1e9 + rng.gauss(0, 1) for _ in range(400)]
    ewvar = stats.EWVar(0.2)
    for x in xs:
        ewvar.update(x)
    assert ewvar.get() == pytest.approx(exact_ewvar(xs, 0.2), rel=1e-5)


@pytest.mark.parametrize("value", [0.1, 1e8 + 0.1])
def test_ewvar_constant_is_zero(value):
    ewvar = stats.EWVar(0.5)
    for _ in range(50):
        ewvar.update(value)
        assert ewvar.get() == 0


def test_adaptive_standard_scaler_is_offset_invariant():
    rng = random.Random(42)
    xs = [rng.gauss(0, 1) for _ in range(200)]
    scaler, offset_scaler = (preprocessing.AdaptiveStandardScaler(0.1) for _ in range(2))
    for x in xs:
        scaler.learn_one({"x": x})
        offset_scaler.learn_one({"x": x + 1.75e9})
        assert offset_scaler.transform_one({"x": x + 1.75e9})["x"] == pytest.approx(
            scaler.transform_one({"x": x})["x"], abs=1e-4
        )
