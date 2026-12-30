"""Check closed-form properties and algebra rules against reference values.

Two kinds of checks live here:

1. Every closed-form property of a distribution (mean, var, median, mode, pdf)
   is compared with `scipy.stats`, and `draw()` is compared with the
   distribution it claims to sample from.
2. Every algebra rule that returns a closed-form distribution (for example
   `Normal + Normal -> Normal`) is compared with Monte Carlo sampling of the
   same operation on independent draws.

The random generator is re-seeded before each test, so failures reproduce.
"""

from collections.abc import Callable, Iterable, Iterator
from math import exp, sqrt
from typing import Any

import numpy as np
import pytest
import scipy.stats
from numpy.typing import NDArray

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.cauchy import Cauchy
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import Config, config_context
from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution
from distribution_algebra.exponential import Exponential
from distribution_algebra.gamma import Gamma
from distribution_algebra.geometric import Geometric
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from distribution_algebra.uniform import Uniform

SEED: int = 20261209
N: int = 50_000
# Two-sample KS tests reject at this level. With a fixed seed the outcome is
# deterministic; the level only keeps the rule meaningful if the seed or the
# sample size changes.
KS_ALPHA: float = 1e-4



@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    with config_context(rng=SEED):
        yield


_LOGNORMAL = Lognormal(mean=2.0, var=1.5)

# Distribution instances paired with the matching frozen scipy distribution.
CASES: dict[str, tuple[Any, Any]] = {
    "Normal": (Normal(mean=1.5, var=4.0), scipy.stats.norm(loc=1.5, scale=2.0)),
    "Lognormal": (
        _LOGNORMAL,
        scipy.stats.lognorm(s=sqrt(_LOGNORMAL.normal_var), scale=exp(_LOGNORMAL.normal_mean)),
    ),
    "Beta": (Beta(alpha=2.5, beta=4.0), scipy.stats.beta(a=2.5, b=4.0)),
    "Beta4": (
        Beta4(alpha=2.5, beta=4.0, minimum=-1.0, maximum=3.0),
        scipy.stats.beta(a=2.5, b=4.0, loc=-1.0, scale=4.0),
    ),
    "Gamma": (Gamma(shape=2.5, scale=1.5), scipy.stats.gamma(a=2.5, scale=1.5)),
    "Gamma (shape < 1)": (Gamma(shape=0.6, scale=2.0), scipy.stats.gamma(a=0.6, scale=2.0)),
    "Exponential": (Exponential(rate=0.4), scipy.stats.expon(scale=2.5)),
    "ChiSquared": (ChiSquared(df=3.5), scipy.stats.chi2(df=3.5)),
    "ChiSquared (df < 2)": (ChiSquared(df=1.0), scipy.stats.chi2(df=1.0)),
    "Uniform": (Uniform(low=-1.5, high=4.0), scipy.stats.uniform(loc=-1.5, scale=5.5)),
    "Cauchy": (Cauchy(loc=1.5, scale=0.5), scipy.stats.cauchy(loc=1.5, scale=0.5)),
    "Poisson": (Poisson(lam=3.7), scipy.stats.poisson(mu=3.7)),
    "Binomial": (Binomial(n=12, p=0.3), scipy.stats.binom(n=12, p=0.3)),
    "NegativeBinomial": (NegativeBinomial(r=2.5, p=0.4), scipy.stats.nbinom(n=2.5, p=0.4)),
    # scipy's geom counts trials, from 1; shifting it by -1 counts failures.
    "Geometric": (Geometric(p=0.3), scipy.stats.geom(p=0.3, loc=-1)),
}
CONTINUOUS = [
    "Normal",
    "Lognormal",
    "Beta",
    "Beta4",
    "Gamma",
    "Gamma (shape < 1)",
    "Exponential",
    "ChiSquared",
    "ChiSquared (df < 2)",
    "Uniform",
    "Cauchy",
]
DISCRETE = ["Poisson", "Binomial", "NegativeBinomial", "Geometric"]


def _cases(names: Iterable[str] = CASES, **kwargs: Any) -> list[Any]:
    return [pytest.param(*CASES[name], id=name, **kwargs) for name in names]


@pytest.mark.parametrize(("dist", "ref"), _cases())
def test_mean_and_var_match_scipy(dist: Any, ref: Any) -> None:
    # nan_ok: a Cauchy has neither, and scipy says so with nan too.
    assert dist.mean == pytest.approx(ref.mean(), rel=1e-9, nan_ok=True)
    assert dist.var == pytest.approx(ref.var(), rel=1e-9, nan_ok=True)


@pytest.mark.parametrize(("dist", "ref"), _cases())
def test_median_is_a_median(dist: Any, ref: Any) -> None:
    """A median m satisfies P(X <= m) >= 1/2 and P(X >= m) >= 1/2."""
    m = dist.median
    if dist.is_continuous:
        assert m == pytest.approx(ref.median(), rel=1e-6)
    else:
        assert ref.cdf(m) >= 0.5
        assert ref.sf(m - 1) >= 0.5


@pytest.mark.parametrize(("dist", "ref"), _cases(CONTINUOUS))
def test_continuous_mode_maximizes_pdf(dist: Any, ref: Any) -> None:
    mode = dist.mode
    lo, hi = ref.support()
    eps = 1e-3 * sqrt(ref.var())
    for x in (mode - eps, mode + eps):
        if lo < x < hi:
            assert ref.pdf(mode) >= ref.pdf(x)


@pytest.mark.parametrize(("dist", "ref"), _cases(DISCRETE))
def test_discrete_mode_maximizes_pmf(dist: Any, ref: Any) -> None:
    k = np.arange(0, 100)
    assert ref.pmf(dist.mode) == pytest.approx(ref.pmf(k).max(), rel=1e-12)


def test_poisson_mode_for_integer_rate() -> None:
    assert Poisson(lam=3.0).mode in {2, 3}


@pytest.mark.parametrize(("dist", "ref"), _cases())
def test_pdf_matches_scipy(dist: Any, ref: Any) -> None:
    if dist.is_continuous:
        x = np.linspace(float(ref.ppf(0.001)), float(ref.ppf(0.999)), 201)
        np.testing.assert_allclose(dist.pdf(x), ref.pdf(x), rtol=1e-9)
    else:
        k = np.arange(0, 30)
        np.testing.assert_allclose(dist.pdf(k), ref.pmf(k), rtol=1e-9)


@pytest.mark.parametrize(("dist", "ref"), _cases())
def test_draw_follows_distribution(dist: Any, ref: Any) -> None:
    sample = dist.draw(size=N)
    assert len(sample) == N
    if dist.is_continuous:
        assert scipy.stats.kstest(sample, ref.cdf).pvalue > KS_ALPHA
    else:
        # Mean within 5 standard errors, and the empirical pmf close to the pmf.
        assert abs(sample.mean() - ref.mean()) < 5 * ref.std() / sqrt(N)
        k, counts = np.unique(sample, return_counts=True)
        np.testing.assert_allclose(counts / N, ref.pmf(k), atol=0.01)


# --- Algebra rules versus Monte Carlo sampling -----------------------------------

# Typed as Any: operators return Any, and the lambdas below mix them freely.
X: Any = Normal(mean=1.5, var=4.0)
Y: Any = Normal(mean=-2.0, var=0.5)
L: Any = Lognormal(mean=2.0, var=1.5)
M: Any = Lognormal(mean=0.5, var=0.1)
B: Any = Beta(alpha=2.5, beta=4.0)
B2: Any = Beta(alpha=2.5, beta=4.0)  # Same law as B, but an independent variable.
G: Any = Gamma(shape=2.5, scale=1.5)
H: Any = Gamma(shape=0.6, scale=1.5)  # Same scale as G.
E: Any = Exponential(rate=1 / 1.5)  # Same scale as G and H.
E2: Any = Exponential(rate=1 / 1.5)  # Same law as E, but an independent variable.
C: Any = ChiSquared(df=3.0)
C2: Any = ChiSquared(df=1.5)
G2: Any = Gamma(shape=2.5, scale=2.0)  # Scale 2, like every Chi-squared.
E_HALF: Any = Exponential(rate=0.5)  # Chi-squared with 2 degrees of freedom.
Z: Any = Normal(mean=0.0, var=1.0)
Z3: Any = Normal(mean=0.0, var=3.0)
X0: Any = Normal(mean=0.0, var=0.5)
U: Any = Uniform(low=-1.5, high=4.0)
U0: Any = Uniform(low=-2.0, high=2.0)  # Centered on 0.
U2: Any = Uniform(low=0.5, high=6.0)  # Same width as U.
U3: Any = Uniform(low=-3.0, high=2.5)  # Same width as U.
CY: Any = Cauchy(loc=1.5, scale=0.5)
CY2: Any = Cauchy(loc=-2.0, scale=2.0)
P: Any = Poisson(lam=3.7)
Q: Any = Poisson(lam=1.2)
BIN1: Any = Binomial(n=12, p=0.3)
BIN2: Any = Binomial(n=5, p=0.3)
NB1: Any = NegativeBinomial(r=2.5, p=0.4)
NB2: Any = NegativeBinomial(r=1.5, p=0.4)
GEO: Any = Geometric(p=0.4)  # Same p as NB1 and NB2.
GEO2: Any = Geometric(p=0.4)  # Same law as GEO, but an independent variable.


def _d(dist: Any) -> NDArray[Any]:
    sample: NDArray[Any] = dist.draw(size=N)
    return sample


RULES: list[Any] = [
    # Normal
    pytest.param(lambda: X + Y, lambda: _d(X) + _d(Y), id="Normal+Normal"),
    pytest.param(lambda: X - Y, lambda: _d(X) - _d(Y), id="Normal-Normal"),
    pytest.param(lambda: X + 3.0, lambda: _d(X) + 3.0, id="Normal+c"),
    pytest.param(lambda: X - 3.0, lambda: _d(X) - 3.0, id="Normal-c"),
    pytest.param(lambda: X * -2.5, lambda: _d(X) * -2.5, id="Normal*c"),
    pytest.param(lambda: X / 4.0, lambda: _d(X) / 4.0, id="Normal/c"),
    pytest.param(lambda: -X, lambda: -_d(X), id="-Normal"),
    pytest.param(lambda: 3.0 + X, lambda: 3.0 + _d(X), id="c+Normal"),
    pytest.param(lambda: -2.5 * X, lambda: -2.5 * _d(X), id="c*Normal"),
    pytest.param(lambda: 3.0 - X, lambda: 3.0 - _d(X), id="c-Normal"),
    pytest.param(lambda: 2.0**X, lambda: 2.0 ** _d(X), id="c**Normal"),
    # Lognormal
    pytest.param(lambda: L * M, lambda: _d(L) * _d(M), id="Lognormal*Lognormal"),
    pytest.param(lambda: L / M, lambda: _d(L) / _d(M), id="Lognormal/Lognormal"),
    pytest.param(lambda: L * 2.5, lambda: _d(L) * 2.5, id="Lognormal*c"),
    pytest.param(lambda: L / 2.5, lambda: _d(L) / 2.5, id="Lognormal/c"),
    pytest.param(lambda: L**0.5, lambda: _d(L) ** 0.5, id="Lognormal**c"),
    pytest.param(lambda: 2.5 * L, lambda: 2.5 * _d(L), id="c*Lognormal"),
    pytest.param(lambda: 2.5 / L, lambda: 2.5 / _d(L), id="c/Lognormal"),
    # Beta
    pytest.param(lambda: 1 - B, lambda: 1 - _d(B), id="1-Beta"),
    # Gamma
    pytest.param(lambda: G + H, lambda: _d(G) + _d(H), id="Gamma+Gamma"),
    pytest.param(lambda: G * 2.5, lambda: _d(G) * 2.5, id="Gamma*c"),
    pytest.param(lambda: 2.5 * G, lambda: 2.5 * _d(G), id="c*Gamma"),
    pytest.param(lambda: G / 4.0, lambda: _d(G) / 4.0, id="Gamma/c"),
    pytest.param(lambda: G + G, lambda: 2 * _d(G), id="Gamma+itself"),
    # Exponential
    pytest.param(lambda: E + E2, lambda: _d(E) + _d(E2), id="Exponential+Exponential"),
    pytest.param(lambda: E + G, lambda: _d(E) + _d(G), id="Exponential+Gamma"),
    pytest.param(lambda: G + E, lambda: _d(G) + _d(E), id="Gamma+Exponential"),
    pytest.param(lambda: 2.5 * E, lambda: 2.5 * _d(E), id="c*Exponential"),
    pytest.param(lambda: E / 4.0, lambda: _d(E) / 4.0, id="Exponential/c"),
    pytest.param(lambda: E + E, lambda: 2 * _d(E), id="Exponential+itself"),
    # Chi-squared
    pytest.param(lambda: C + C2, lambda: _d(C) + _d(C2), id="ChiSquared+ChiSquared"),
    pytest.param(lambda: C + G2, lambda: _d(C) + _d(G2), id="ChiSquared+Gamma"),
    pytest.param(lambda: G2 + C, lambda: _d(G2) + _d(C), id="Gamma+ChiSquared"),
    pytest.param(lambda: C + E_HALF, lambda: _d(C) + _d(E_HALF), id="ChiSquared+Exponential"),
    pytest.param(lambda: E_HALF + C, lambda: _d(E_HALF) + _d(C), id="Exponential+ChiSquared"),
    pytest.param(lambda: 2.5 * C, lambda: 2.5 * _d(C), id="c*ChiSquared"),
    pytest.param(lambda: C / 4.0, lambda: _d(C) / 4.0, id="ChiSquared/c"),
    pytest.param(lambda: C + C, lambda: 2 * _d(C), id="ChiSquared+itself"),
    pytest.param(lambda: Z**2, lambda: _d(Z) ** 2, id="StandardNormal**2"),
    pytest.param(lambda: Z * Z, lambda: _d(Z) ** 2, id="StandardNormal*itself"),
    pytest.param(lambda: Z3**2, lambda: _d(Z3) ** 2, id="CentredNormal**2"),
    # Absolute values
    pytest.param(lambda: abs(Z3), lambda: abs(_d(Z3)), id="abs(CentredNormal)"),
    pytest.param(lambda: abs(U0), lambda: abs(_d(U0)), id="abs(CentredUniform)"),
    # Uniform
    pytest.param(lambda: 2.5 * U + 1.0, lambda: 2.5 * _d(U) + 1.0, id="a*Uniform+b"),
    pytest.param(lambda: -2.0 * U, lambda: -2.0 * _d(U), id="negative*Uniform"),
    pytest.param(lambda: 3.0 - U, lambda: 3.0 - _d(U), id="c-Uniform"),
    pytest.param(lambda: U / -4.0, lambda: _d(U) / -4.0, id="Uniform/negative"),
    pytest.param(lambda: U + U, lambda: 2 * _d(U), id="Uniform+itself"),
    pytest.param(lambda: U + U2, lambda: _d(U) + _d(U2), id="Uniform+Uniform"),
    pytest.param(lambda: U - U2, lambda: _d(U) - _d(U2), id="Uniform-Uniform"),
    pytest.param(lambda: U + U2 + U3, lambda: _d(U) + _d(U2) + _d(U3), id="Uniform+Uniform+Uniform"),
    pytest.param(lambda: 2 * (U + U2) - 1, lambda: 2 * (_d(U) + _d(U2)) - 1, id="a*IrwinHall+b"),
    pytest.param(lambda: (U + U2) / -3, lambda: (_d(U) + _d(U2)) / -3, id="IrwinHall/negative"),
    # Cauchy
    pytest.param(lambda: CY + CY2, lambda: _d(CY) + _d(CY2), id="Cauchy+Cauchy"),
    pytest.param(lambda: CY - CY2, lambda: _d(CY) - _d(CY2), id="Cauchy-Cauchy"),
    pytest.param(lambda: -2.5 * CY + 1.0, lambda: -2.5 * _d(CY) + 1.0, id="a*Cauchy+b"),
    pytest.param(lambda: CY / -4.0, lambda: _d(CY) / -4.0, id="Cauchy/c"),
    pytest.param(lambda: -3.0 / CY, lambda: -3.0 / _d(CY), id="c/Cauchy"),
    pytest.param(lambda: 1.0 - CY, lambda: 1.0 - _d(CY), id="c-Cauchy"),
    pytest.param(lambda: CY + CY, lambda: 2 * _d(CY), id="Cauchy+itself"),
    pytest.param(lambda: Z3 / X0, lambda: _d(Z3) / _d(X0), id="CentredNormal/CentredNormal"),
    # Discrete
    pytest.param(lambda: P + Q, lambda: _d(P) + _d(Q), id="Poisson+Poisson"),
    pytest.param(lambda: BIN1 + BIN2, lambda: _d(BIN1) + _d(BIN2), id="Binomial+Binomial"),
    pytest.param(
        lambda: NB1 + NB2, lambda: _d(NB1) + _d(NB2), id="NegativeBinomial+NegativeBinomial"
    ),
    pytest.param(lambda: GEO + GEO2, lambda: _d(GEO) + _d(GEO2), id="Geometric+Geometric"),
    pytest.param(lambda: GEO + NB1, lambda: _d(GEO) + _d(NB1), id="Geometric+NegativeBinomial"),
]


@pytest.mark.parametrize(("closed_form", "sampler"), RULES)
def test_closed_form_rule_matches_sampling(
    closed_form: Callable[[], Any], sampler: Callable[[], NDArray[Any]]
) -> None:
    result: Any = closed_form()
    sampled = sampler()
    assert isinstance(closed_form(), UnivariateDistribution)
    if result.is_continuous:
        assert scipy.stats.ks_2samp(result.draw(size=N), sampled).pvalue > KS_ALPHA
    else:
        assert abs(sampled.mean() - result.mean) < 5 * sqrt(result.var / N)
        assert sampled.var() == pytest.approx(result.var, rel=0.05)


# --- Operations that fall back to sampling ----------------------------------------


@pytest.mark.parametrize(
    ("result", "mean", "var"),
    [
        # E[XY] = E[X]E[Y]; Var[XY] = (Var X + EX^2)(Var Y + EY^2) - (EX EY)^2.
        pytest.param(
            lambda: X * Y,
            X.mean * Y.mean,
            (X.var + X.mean**2) * (Y.var + Y.mean**2) - (X.mean * Y.mean) ** 2,
            id="Normal*Normal",
        ),
        pytest.param(lambda: B + B2, 2 * B.mean, 2 * B.var, id="Beta+Beta"),
        # B + B is one variable doubled (2B), so its variance is 4 Var B, not 2 Var B.
        pytest.param(lambda: B + B, 2 * B.mean, 4 * B.var, id="Beta+itself"),
        pytest.param(lambda: X + L, X.mean + L.mean, X.var + L.var, id="Normal+Lognormal"),
    ],
)
def test_vectorized_fallback_moments(result: Callable[[], Any], mean: float, var: float) -> None:
    value = result()
    assert isinstance(value, VectorizedDistribution)
    assert value.mean == pytest.approx(mean, abs=5 * sqrt(var / Config.sample_size))
    assert value.var == pytest.approx(var, rel=0.05)
