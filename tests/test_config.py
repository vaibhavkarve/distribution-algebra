#!/usr/bin/env python3
"""Tests for `config_context`, which changes library-wide settings for one block."""

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from distribution_algebra import Normal, config_context, seed
from distribution_algebra.config import Config

sizes = st.none() | st.integers(min_value=1, max_value=10_000)
floats = st.none() | st.floats(allow_nan=False, allow_infinity=False)


def settings_now() -> tuple[np.random.Generator, int, float, float, float]:
    return Config.rng, Config.sample_size, Config.support_min, Config.support_max, Config.abs_tol


@given(
    rng=st.none() | st.integers(min_value=0, max_value=2**32),
    sample_size=sizes,
    support_min=floats,
    support_max=floats,
    abs_tol=floats,
)
@example(rng=None, sample_size=None, support_min=None, support_max=None, abs_tol=None)
@example(rng=1, sample_size=10, support_min=-1.0, support_max=1.0, abs_tol=0.5)
def test_settings_apply_inside_and_are_restored_after(
    rng: int | None,
    sample_size: int | None,
    support_min: float | None,
    support_max: float | None,
    abs_tol: float | None,
) -> None:
    before = settings_now()
    given_values = (rng, sample_size, support_min, support_max, abs_tol)
    with config_context(
        rng=rng,
        sample_size=sample_size,
        support_min=support_min,
        support_max=support_max,
        abs_tol=abs_tol,
    ):
        inside = settings_now()
        # A given rng is a fresh generator; a missing one keeps the shared generator.
        assert (inside[0] is before[0]) == (rng is None)
        for old, new, value in zip(before[1:], inside[1:], given_values[1:], strict=True):
            assert new == (old if value is None else value)
    assert settings_now() == before


def test_int_rng_is_reproducible() -> None:
    with config_context(rng=3):
        first = Normal(mean=0.0, var=1.0).draw(size=20)
    with config_context(rng=3):
        second = Normal(mean=0.0, var=1.0).draw(size=20)
    np.testing.assert_array_equal(first, second)


def test_changes_inside_the_block_are_undone() -> None:
    before = settings_now()
    with config_context():
        seed(0)
    assert settings_now() == before


def test_settings_are_restored_when_the_block_raises() -> None:
    before = settings_now()
    with pytest.raises(ZeroDivisionError), config_context(sample_size=5):
        _ = 1 / 0
    assert settings_now() == before


@config_context(sample_size=12)
def test_works_as_a_decorator() -> None:
    assert Normal(mean=0.0, var=1.0).to_vectorized().sample.shape == (12,)
