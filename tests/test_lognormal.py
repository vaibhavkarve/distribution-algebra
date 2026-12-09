#!/usr/bin/env python3

from math import isclose

from hypothesis import given
from hypothesis import strategies as st
from numpy import log

from distribution_algebra.config import Config
from distribution_algebra.lognormal import Lognormal
from tests.conftest import FLOAT16_MAX


@given(st.from_type(Lognormal))
def test_lognormal_to_normal_to_lognormal(x: Lognormal) -> None:
    assert x == Lognormal.from_normal_mean_var(x.normal_mean, x.normal_var)


@given(
    st.from_type(Lognormal),
    # Nonzero exponent in [-2, 2], built directly rather than filtered with
    # assume(): Hypothesis draws 0.0 very often at width=16.
    st.one_of(
        st.floats(min_value=-2, max_value=0, exclude_max=True, width=16),
        st.floats(min_value=0, max_value=2, exclude_min=True, width=16),
    ),
    st.floats(width=16, min_value=0.0, max_value=FLOAT16_MAX, exclude_min=True),
)
def test_power_and_scaling(x: Lognormal, a: float, b: float) -> None:
    scaled_and_powered: Lognormal = b * (x**a)
    assert isclose(
        scaled_and_powered.normal_mean, a * x.normal_mean + log(b), abs_tol=Config.abs_tol
    )
    assert isclose(
        scaled_and_powered.normal_var, a**2 * x.normal_var, abs_tol=Config.abs_tol
    ), (scaled_and_powered.var / scaled_and_powered.mean**2)
