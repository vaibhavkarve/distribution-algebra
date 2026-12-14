"""Invalid parameters raise ValueError (or OverflowError), never AssertionError."""

from collections.abc import Callable

import numpy as np
import pytest

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.categorical import Categorical
from distribution_algebra.cauchy import Cauchy
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.distribution import VectorizedDistribution
from distribution_algebra.exponential import Exponential
from distribution_algebra.gamma import Gamma
from distribution_algebra.geometric import Geometric
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from distribution_algebra.uniform import Uniform


@pytest.mark.parametrize(
    "make",
    [
        lambda: Normal(mean=0.0, var=0.0),
        lambda: Normal(mean=0.0, var=-1.0),
        lambda: Lognormal(mean=0.0, var=1.0),
        lambda: Lognormal(mean=1.0, var=0.0),
        lambda: Beta(alpha=0.0, beta=1.0),
        lambda: Beta(alpha=1.0, beta=-1.0),
        lambda: Beta4(alpha=1.0, beta=1.0, minimum=1.0, maximum=1.0),
        lambda: Beta4(alpha=1.0, beta=1.0, minimum=2.0, maximum=1.0),
        lambda: Gamma(shape=0.0, scale=1.0),
        lambda: Gamma(shape=1.0, scale=-1.0),
        lambda: Exponential(rate=0.0),
        lambda: Exponential(rate=-1.0),
        lambda: ChiSquared(df=0.0),
        lambda: ChiSquared(df=-1.0),
        lambda: Uniform(low=1.0, high=1.0),
        lambda: Uniform(low=2.0, high=1.0),
        lambda: Cauchy(loc=0.0, scale=0.0),
        lambda: Cauchy(loc=0.0, scale=-1.0),
        lambda: Poisson(lam=0.0),
        lambda: Categorical({}),
        lambda: Categorical({1: 0.5, 2: 0.6}),
        lambda: Categorical({1: 1.5, 2: -0.5}),
        lambda: Binomial(n=-1, p=0.5),
        lambda: Binomial(n=1, p=1.5),
        lambda: NegativeBinomial(r=0.0, p=0.5),
        lambda: NegativeBinomial(r=1.0, p=0.0),
        lambda: NegativeBinomial(r=1.0, p=1.5),
        lambda: Geometric(p=0.0),
        lambda: Geometric(p=1.5),
        lambda: VectorizedDistribution(sample=np.array([1, 2]), is_continuous=True),
        lambda: VectorizedDistribution(sample=np.array([1.0, 2.0]), is_continuous=False),
    ],
)
def test_invalid_parameters_raise_value_error(make: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        make()


def test_unsupported_sample_dtype_raises_type_error() -> None:
    # A string array type-checks as an NDArray, so only this runtime check catches it.
    with pytest.raises(TypeError):
        VectorizedDistribution(sample=np.array(["a"]), is_continuous=False)


@pytest.mark.parametrize(
    "normal_var",
    [
        1e4,  # exp overflows.
        500.0,  # Each factor of the variance is finite, but their product is not.
    ],
)
def test_lognormal_from_normal_overflow_raises(normal_var: float) -> None:
    with pytest.raises(OverflowError):
        Lognormal.from_normal_mean_var(0.0, normal_var)


def test_valid_vectorized_distributions() -> None:
    VectorizedDistribution(sample=np.array([1, 2]), is_continuous=False)
    VectorizedDistribution(sample=np.array([1.0, 2.0]), is_continuous=True)
