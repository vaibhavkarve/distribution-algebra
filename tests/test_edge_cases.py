"""Edge cases and fallbacks that the other test files do not reach."""

from math import inf

import numpy as np
import pytest
from numpy.typing import NDArray

import distribution_algebra.truncation as truncation
from distribution_algebra import (
    Beta,
    Binomial,
    Lognormal,
    Normal,
    Poisson,
    Uniform,
    UnivariateDistribution,
    VectorizedDistribution,
)
from distribution_algebra.config import Config, RngLike, resolve_rng
from distribution_algebra.distribution import _same_operand_aware
from distribution_algebra.truncation import Truncated, _as_infinite, truncate


@pytest.fixture(autouse=True)
def _sample_size(monkeypatch: pytest.MonkeyPatch) -> None:
    # Other tests may leave Config.sample_size tiny; sampled checks need more.
    monkeypatch.setattr(Config, "sample_size", 20_000)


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
    assert die.quantile(0.5) in (3.0, 4.0)
    assert die._isf(0.0) == 6.0
    assert 0.4 < float(die.cdf(3.0)) < 0.6


def test_user_defined_distribution_repr_and_equality() -> None:
    assert repr(Dice()) == "Dice({})"
    assert Dice() == Dice()
    assert Dice() != Normal(mean=0, var=1)
    assert Dice().__eq__(3) is NotImplemented


def test_equality_compares_parameters_with_tolerance() -> None:
    class Coin(Dice):
        """A die with an attribute, to exercise parameter comparison."""

        def __init__(self, bias: float) -> None:
            object.__setattr__(self, "bias", bias)

    assert Coin(0.5) == Coin(0.5 + 1e-9)
    assert Coin(0.5) != Coin(0.6)
    other = Coin(0.5)
    object.__setattr__(other, "extra", 1)
    assert Coin(0.5) != other


def test_unsupported_type_parameter_raises() -> None:
    class Weird(UnivariateDistribution[np.float32]):  # ty: ignore[invalid-type-arguments]
        """A distribution over a dtype the library does not support."""

    with pytest.raises(TypeError, match="unsupported type"):
        _ = Weird().is_continuous  # ty: ignore[abstract-class-instantiation]


def test_same_operand_wrapper_is_not_applied_twice() -> None:
    wrapped = UnivariateDistribution.__add__
    assert _same_operand_aware("__add__", wrapped) is wrapped


# ---- VectorizedDistribution warnings ----------------------------------------


def test_vectorized_zero_power_of_zero_warns() -> None:
    zeros = VectorizedDistribution(sample=np.zeros(4), is_continuous=True)
    with pytest.warns(UserWarning, match="0\\*\\*0"):
        _ = zeros**0


def test_vectorized_division_by_zero_warns() -> None:
    ones = VectorizedDistribution(sample=np.ones(4), is_continuous=True)
    with pytest.warns(UserWarning, match="divide"), np.errstate(divide="ignore"):
        _ = ones / 0


def test_vectorized_zero_base_to_zero_power_warns() -> None:
    zeros = VectorizedDistribution(sample=np.zeros(4), is_continuous=True)
    with pytest.warns(UserWarning, match="0\\*\\*0"):
        _ = 0 ** zeros


def test_vectorized_negative_base_warns() -> None:
    ones = VectorizedDistribution(sample=np.ones(4), is_continuous=True)
    with pytest.warns(UserWarning, match="Base should be positive"):
        _ = (-2) ** ones


# ---- Named distributions ------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "p", "mode"),
    [(10, 0.0, 0), (10, 1.0, 10), (9, 0.5, 5), (10, 0.3, 3)],
)
def test_binomial_mode(n: int, p: float, mode: int) -> None:
    assert Binomial(n=n, p=p).mode == mode


def test_lognormal_from_normal_raises_when_variance_overflows() -> None:
    # Each factor of the variance is finite, but their product is not.
    with pytest.raises(OverflowError):
        Lognormal.from_normal_mean_var(0.0, 500.0)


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


def test_as_infinite_maps_float_extremes() -> None:
    finfo = np.finfo(np.float64)
    assert _as_infinite(float(finfo.max)) == inf
    assert _as_infinite(float(finfo.min)) == -inf
    assert _as_infinite(1.5) == 1.5


def test_sf_from_without_lower_end_is_one() -> None:
    assert truncate(Beta(alpha=2, beta=2), high=0.5)._sf_from == 1.0


def test_truncation_without_exact_rule_falls_back_to_sampling() -> None:
    kept = truncate(Beta(alpha=2, beta=2), low=0.2)
    assert isinstance(kept - 1, VectorizedDistribution)
    assert isinstance(kept / 2, VectorizedDistribution)
    assert isinstance(kept - Normal(mean=0, var=1), VectorizedDistribution)
    assert isinstance(kept / Uniform(low=1.0, high=2.0), VectorizedDistribution)


class InfinitePpfPoisson(Poisson):
    """A Poisson whose inverse cdf is infinite, as a user-defined base might be."""

    def _ppf(self, q: float) -> float:
        """Return infinity for every `q`."""
        return inf


def test_discrete_table_ignores_an_infinite_lower_start() -> None:
    kept = Truncated(base=InfinitePpfPoisson(lam=3), low=1, high=8)
    table = kept._discrete_table()
    assert table is not None
    assert table[0][0] == 1


def test_long_discrete_truncation_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    # Too many values to tabulate: moments are sampled, draws use rejection or
    # the inverse cdf on a grid.
    monkeypatch.setattr(truncation, "_MAX_DISCRETE_VALUES", 1024)
    wide = truncate(Poisson(lam=1e6), low=1e6)
    assert wide._discrete_table() is None
    assert wide.mean > 1e6
    sample = wide.draw(100, rng=0)
    assert sample.dtype == np.int_ and (sample >= 1e6).all()

    far = truncate(Poisson(lam=1e6), low=1e6 + 5_000)
    assert far.mass < truncation._MIN_REJECTION_MASS
    sample = far.draw(100, rng=0)
    assert sample.dtype == np.int_ and (sample >= 1e6 + 5_000).all()
