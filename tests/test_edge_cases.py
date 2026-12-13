"""Edge cases and fallbacks that the other test files do not reach."""

import math
from math import log
from typing import Any

import numpy as np
import pytest
import scipy
from numpy.typing import NDArray

from distribution_algebra import (
    Beta,
    Binomial,
    Exponential,
    Gamma,
    Lognormal,
    Normal,
    Poisson,
    Uniform,
    UnivariateDistribution,
    VectorizedDistribution,
)
from distribution_algebra.config import Config, RngLike, resolve_rng
from distribution_algebra.distribution import _is_identity
from distribution_algebra.truncation import truncate


@pytest.fixture(autouse=True)
def _sample_size(monkeypatch: pytest.MonkeyPatch) -> None:
    # Other tests may leave Config.sample_size tiny; sampled checks need more. A fixed
    # seed keeps their sampled answers, such as a sampled quantile, reproducible.
    monkeypatch.setattr(Config, "sample_size", 20_000)
    monkeypatch.setattr(Config, "rng", np.random.default_rng(20261213))


class Dice(UnivariateDistribution[np.int_]):
    """A fair six-sided die, written as a user would, without attrs or closed forms."""

    @property
    def median(self) -> float:
        """Median 3.5."""
        return 3.5

    @property
    def mode(self) -> float:
        """Every face is a mode; return the first."""
        return 1

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        """Faces 1 to 6."""
        return np.int_(1), np.int_(6)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        """Roll the die `size` times."""
        return resolve_rng(rng).integers(1, 7, size=size)

    def pdf(self, linspace: NDArray[np.int_]) -> NDArray[np.float64]:
        """Return 1/6 on each face and 0 elsewhere."""
        x = np.asarray(linspace)
        return np.where((x >= 1) & (x <= 6), 1 / 6, 0.0)


# ---- Defaults for user-defined distributions ----------------------------------


def test_user_defined_distribution_gets_sampled_quantiles() -> None:
    die = Dice()
    assert 3.0 <= die.quantile(0.5) <= 4.0
    assert 0.4 < float(die.cdf(3.0)) < 0.6


class Logistic(UnivariateDistribution[np.float64]):
    """The standard logistic distribution, a user-defined base with infinite support."""

    @property
    def median(self) -> float:
        """Median 0."""
        return 0.0

    @property
    def mode(self) -> float:
        """Mode 0."""
        return 0.0

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The whole real line."""
        finfo = np.finfo(np.float64)
        return np.float64(finfo.min), np.float64(finfo.max)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` values."""
        return resolve_rng(rng).logistic(size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density."""
        e = np.exp(-np.abs(np.asarray(linspace, dtype=np.float64)))
        return e / (1 + e) ** 2

    def cdf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact cdf."""
        return 1 / (1 + np.exp(-np.asarray(x, dtype=np.float64)))


def test_truncating_a_user_defined_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    # The sampled quantile below has a standard error of about 0.05, so seed it to
    # keep the 0.1 tolerance from failing a few percent of runs.
    monkeypatch.setattr(Config, "rng", np.random.default_rng(0))
    # The negative half of the standard logistic has mean -2 log 2.
    lower_half = truncate(Logistic(), high=0.0)
    assert lower_half.mean == pytest.approx(-2 * log(2), abs=1e-6)
    # In the upper tail, quantiles come from the default sampled inverse cdf, so
    # they are close to, but not exactly, the logistic quantile.
    p_low = 1 / (1 + np.exp(-3.0))
    target = p_low + 0.5 * (1 - p_low)
    exact = log(target / (1 - target))
    assert float(truncate(Logistic(), low=3.0).quantile(0.5)) == pytest.approx(exact, abs=0.1)


def test_user_defined_distribution_repr_and_equality() -> None:
    assert repr(Dice()) == "Dice({})"
    assert Dice() == Dice()
    assert Dice() != Normal(mean=0, var=1)
    assert Dice().__eq__(3) is NotImplemented


def test_equality_compares_parameters_with_tolerance() -> None:
    class Coin(Dice):
        """A user-defined distribution with a parameter.

        The base class is frozen, so a plain subclass sets its parameters with
        `object.__setattr__`.
        """

        def __init__(self, bias: float) -> None:
            object.__setattr__(self, "bias", bias)

    assert Coin(0.5) == Coin(0.5 + 1e-9)
    assert Coin(0.5) != Coin(0.6)
    other = Coin(0.5)
    object.__setattr__(other, "extra", 1)
    assert Coin(0.5) != other


# ---- VectorizedDistribution warnings ----------------------------------------


def test_vectorized_zero_power_of_zero_warns() -> None:
    zeros = VectorizedDistribution(sample=np.zeros(4), is_continuous=True)
    with pytest.warns(UserWarning, match="0\\*\\*0"):
        _ = zeros**0


def test_vectorized_fractional_power_of_negative_warns() -> None:
    signs = VectorizedDistribution(sample=np.array([-1.0, 1.0]), is_continuous=True)
    with pytest.warns(UserWarning, match="positive"), np.errstate(invalid="ignore"):
        _ = signs**0.5


def test_vectorized_division_by_zero_warns() -> None:
    ones = VectorizedDistribution(sample=np.ones(4), is_continuous=True)
    with pytest.warns(UserWarning, match="divide"), np.errstate(divide="ignore"):
        _ = ones / 0


def test_vectorized_zero_base_to_zero_power_warns() -> None:
    zeros = VectorizedDistribution(sample=np.zeros(4), is_continuous=True)
    with pytest.warns(UserWarning, match="0\\*\\*0"):
        _ = 0 ** zeros


# ---- Named distributions ------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "p", "mode"),
    [(10, 0.0, 0), (10, 1.0, 10), (9, 0.5, 5), (10, 0.3, 3)],
)
def test_binomial_mode(n: int, p: float, mode: int) -> None:
    assert Binomial(n=n, p=p).mode == mode


def test_normal_rpow_falls_back_when_lognormal_overflows() -> None:
    result = 10 ** Normal(mean=0, var=300)
    assert isinstance(result, VectorizedDistribution)


def test_normal_from_sample_uses_unbiased_variance() -> None:
    fitted = Normal.from_sample(np.array([1.0, 2.0, 3.0]))
    assert fitted == Normal(mean=2.0, var=1.0)


def test_uniform_divided_by_number() -> None:
    assert Uniform(low=2.0, high=4.0) / 2 == Uniform(low=1.0, high=2.0)
    assert Uniform(low=2.0, high=4.0) / -2 == Uniform(low=-2.0, high=-1.0)
    ratio = Uniform(low=2.0, high=4.0) / Uniform(low=1.0, high=2.0)
    assert isinstance(ratio, VectorizedDistribution)


# ---- Truncation -----------------------------------------------------------------


def test_truncation_without_exact_rule_falls_back_to_sampling() -> None:
    kept = truncate(Beta(alpha=2, beta=2), low=0.2)
    assert isinstance(kept - 1, VectorizedDistribution)
    assert isinstance(kept / 2, VectorizedDistribution)
    assert isinstance(kept - Normal(mean=0, var=1), VectorizedDistribution)
    assert isinstance(kept / Uniform(low=1.0, high=2.0), VectorizedDistribution)


def test_truncating_a_very_wide_discrete_distribution() -> None:
    # Poisson(lam) with lam = 10**12 has a standard deviation of a million, too many
    # likely values to list one by one. It is close to Normal(lam, lam), so X given
    # X >= lam is close to a half-normal, with mean lam + sd * sqrt(2 / pi).
    lam, sd = 1e12, 1e6
    upper_half = truncate(Poisson(lam=lam), low=lam)
    assert upper_half.mean == pytest.approx(lam + sd * (2 / np.pi) ** 0.5, abs=0.02 * sd)
    sample = upper_half.draw(100, rng=0)
    assert sample.dtype == np.int_
    assert (sample >= lam).all()


def test_quantile_of_a_very_wide_discrete_distribution_in_its_upper_tail() -> None:
    # Poisson(2 * 10**10) is close to Normal(lam, lam). Given X above its mean, the
    # median is about lam + 0.674 sd, as for a half-normal.
    lam = 2e10
    sd = lam**0.5
    upper = truncate(Poisson(lam=lam), low=lam + 0.01 * sd)
    expected = lam + sd * scipy.stats.norm.ppf(0.75)
    assert float(upper.quantile(0.5)) == pytest.approx(expected, abs=0.02 * sd)


def test_sampling_a_very_wide_discrete_distribution_far_in_its_tail() -> None:
    # Binomial(10**12, 1/2) has a standard deviation of 500,000. Less than 0.1% of
    # its probability lies 3.5 standard deviations above the mean.
    n, sd = 10**12, 5e5
    low = n / 2 + 3.5 * sd
    sample = truncate(Binomial(n=n, p=0.5), low=low).draw(100, rng=0)
    assert sample.dtype == np.int_
    assert (sample >= low).all()
    assert np.median(sample) < low + sd


@pytest.mark.parametrize(
    "expression",
    [
        lambda x: x + 0,
        lambda x: 0 + x,
        lambda x: x - 0,
        lambda x: x + 0.0,
        lambda x: x * 1,
        lambda x: 1 * x,
        lambda x: x / 1,
        lambda x: x**1,
    ],
)
def test_identity_keeps_named_distribution(expression: Any) -> None:
    x = Exponential(rate=2.0)
    assert expression(x) is x


def test_sum_and_prod_stay_exact() -> None:
    total = sum(Exponential(rate=2.0) for _ in range(3))
    assert total == Gamma(shape=3.0, scale=0.5)
    product = math.prod(Lognormal(mean=1.0, var=1.0) for _ in range(2))
    assert isinstance(product, Lognormal)


def test_bool_is_not_an_identity() -> None:
    # `True == 1`, but adding or multiplying by a bool is not meant as an identity.
    x = Normal(mean=0.0, var=1.0)
    assert (x * True) == x  # Still correct, through the ordinary scaling rule.
    assert _is_identity("__mul__", True) is False


def test_vectorized_cdf() -> None:
    sampled = VectorizedDistribution(sample=np.array([1, 2, 2, 3]), is_continuous=False)
    assert sampled.cdf(0) == 0.0
    assert sampled.cdf(2) == 0.75
    np.testing.assert_allclose(sampled.cdf([1, 2.5, 3]), [0.25, 0.75, 1.0])


def test_vectorized_cdf_matches_exact() -> None:
    # A ratio of Normals falls back to sampling; it is a standard Cauchy.
    ratio = Normal(mean=0.0, var=1.0) / Normal(mean=0.0, var=1.0)
    assert isinstance(ratio, VectorizedDistribution)
    assert abs(float(ratio.cdf(1.0)) - 0.75) < 0.02
