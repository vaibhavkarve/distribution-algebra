#!/usr/bin/env python3

from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra.normal import Normal
from tests.conftest import FLOAT16_MAX

# Nonzero, finite half-precision floats. Built directly from two bounded
# ranges instead of filtering out 0.0 with assume(), which Hypothesis draws
# very often at width=16.
_nonzero_floats16 = st.one_of(
    st.floats(width=16, min_value=-FLOAT16_MAX, max_value=0.0, exclude_max=True),
    st.floats(width=16, min_value=0.0, max_value=FLOAT16_MAX, exclude_min=True),
)


@given(
    st.from_type(Normal),
    _nonzero_floats16,
    st.floats(width=64, allow_infinity=False, allow_nan=False),
)
def test_affine(x: Normal, a: float, b: float) -> None:
    assert a * x + b == Normal(mean=a * x.mean + b, var=a**2 * x.var)  # type: ignore


@given(st.from_type(Normal))
def test_central_measures(x: Normal) -> None:
    assert x.mean == x.median == x.mode
