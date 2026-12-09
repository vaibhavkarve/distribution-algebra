#!/usr/bin/env python3

import numpy as np
from hypothesis import strategies as st

from distribution_algebra.beta import Beta
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson

DISTRIBUTIONS: tuple[
    type[UnivariateDistribution[np.float64]] | type[UnivariateDistribution[np.int_]], ...  # type: ignore
] = (
    Normal,
    Lognormal,
    Poisson,
    Beta,
)

# Largest finite half-precision float. Unbounded `st.floats(width=16)` draws
# float64 values and rejects those that overflow float16, which trips
# Hypothesis' `filter_too_much` health check when several such strategies are
# combined. Bounding width=16 strategies to this range avoids the rejections.
FLOAT16_MAX: float = float(np.finfo(np.float16).max)


# Register a search-strategy for Normal distributions.
st.register_type_strategy(
    Normal,
    st.builds(
        Normal,
        mean=st.floats(width=16, min_value=-FLOAT16_MAX, max_value=FLOAT16_MAX),
        var=st.floats(
            width=16, min_value=0.0, max_value=FLOAT16_MAX, exclude_min=True
        ),
    ),
)


# Register a search-strategy for Poisson distributions.
st.register_type_strategy(
    Poisson,
    st.builds(
        Poisson,
        lam=st.floats(
            min_value=0, exclude_min=True, allow_infinity=False, allow_nan=False
        ),
    ),
)


# Register a search-strategy for Lognormal distributions.
st.register_type_strategy(
    Lognormal,
    st.builds(
        Lognormal,
        mean=st.floats(
            width=16, min_value=0.0, max_value=FLOAT16_MAX, exclude_min=True
        ),
        var=st.floats(
            width=16, min_value=0.0, max_value=FLOAT16_MAX, exclude_min=True
        ),
    ),
)


# Register a search-strategy for Beta distributions.
st.register_type_strategy(
    Beta,
    st.builds(
        Beta,
        alpha=st.floats(
            min_value=0.0, exclude_min=True, allow_infinity=False, allow_nan=False
        ),
        beta=st.floats(
            min_value=0.0, exclude_min=True, allow_infinity=False, allow_nan=False
        ),
    ),
)
