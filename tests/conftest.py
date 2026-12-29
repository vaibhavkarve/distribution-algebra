#!/usr/bin/env python3

from collections.abc import Callable
from math import exp, sqrt, ulp
from typing import Any

import numpy as np
import scipy
from hypothesis import example, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    Beta4,
    Binomial,
    Categorical,
    Cauchy,
    ChiSquared,
    Exponential,
    Gamma,
    Geometric,
    Hypergeometric,
    InverseGamma,
    IrwinHall,
    Laplace,
    Lognormal,
    Lomax,
    NegativeBinomial,
    Normal,
    Pareto,
    Poisson,
    PoissonBinomial,
    Rayleigh,
    StudentT,
    Uniform,
    UnivariateDistribution,
    Weibull,
)

# Some properties integrate or invert a distribution numerically, which can take
# longer than Hypothesis' default 200 ms deadline on a slow machine. Run with
# `--hypothesis-profile=thorough` to try 50 times as many examples per property.
settings.register_profile("default", deadline=None)
settings.register_profile("thorough", deadline=None, max_examples=5_000)
settings.load_profile("default")

DISTRIBUTIONS: tuple[
    type[UnivariateDistribution[np.float64]] | type[UnivariateDistribution[np.int_]], ...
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


# ---- Every named distribution, paired with scipy's version of it ------------------
#
# Parameter ranges are wide but stop short of floating-point limits (shapes of 0.05,
# probabilities of 1e-308, a width of 1e-3 at 1e5), where scipy itself loses
# precision and a failure says nothing about this library. Shapes go well below 1,
# where Beta, Gamma and Chi-squared densities are infinite at 0 or 1.

shapes = st.floats(min_value=0.2, max_value=50.0)
scales = st.floats(min_value=0.01, max_value=100.0)
locations = st.floats(min_value=-1e3, max_value=1e3)
widths = st.floats(min_value=0.01, max_value=1e3)
# A uniform draw rarely lands far in a tail, where inverse cdfs are hardest, so half
# the draws are spread evenly over orders of magnitude, from 1e-300 to 1.
tail_probabilities = st.floats(min_value=-300.0, max_value=0.0).map(lambda e: 10.0**e)
probabilities = st.one_of(
    st.floats(min_value=0.0, max_value=1.0, allow_subnormal=False), tail_probabilities
)
# Probabilities whose quantile is never a support end, which can be infinite.
inner_probabilities = st.one_of(
    st.floats(
        min_value=0.0, max_value=1.0, exclude_min=True, exclude_max=True, allow_subnormal=False
    ),
    tail_probabilities.filter(lambda q: q < 1.0),
)

# Success probabilities of Negative Binomial and Geometric. Below 1e-3 the counts
# spread over so many values (about 35 / p before the tail is negligible) that an
# exact truncated mean, summed over a table of at most a million values, falls back
# to sampling. Poisson rates stop at 1e3 for the same reason.
success_probabilities = st.one_of(
    st.just(1.0),
    st.floats(min_value=1e-3, max_value=1.0, exclude_max=True),
    st.floats(min_value=-3.0, max_value=0.0).map(lambda e: 10.0**e),
)


# Whole-number outcomes with random weights. A weight can be tiny next to the others, but
# not below 1e-5: scipy's reference computes a truncated cdf as a difference of
# cdfs, which loses about 1e-16 / weight of relative accuracy.
categoricals = st.dictionaries(
    st.integers(min_value=-50, max_value=50),
    st.one_of(st.floats(min_value=1e-3, max_value=1.0), st.floats(-5.0, 0.0).map(lambda e: 10.0**e)),
    min_size=1,
    max_size=12,
).map(lambda weights: Categorical({k: w / sum(weights.values()) for k, w in weights.items()}))


# Success probabilities of the trials of a Poisson-binomial. Below 1e-3 a tiny mass is
# lost to scipy's reference, which differences cdfs, so the draws stay above it.
trial_probabilities = st.one_of(st.just(0.0), st.just(1.0), st.floats(min_value=1e-3, max_value=1.0))


@st.composite
def named_distributions(draw: st.DrawFn) -> tuple[UnivariateDistribution[Any], Any]:
    """Draw a named distribution and the matching frozen scipy distribution."""
    name = draw(
        st.sampled_from(
            [
                "Normal",
                "Lognormal",
                "Beta",
                "Beta4",
                "Gamma",
                "Exponential",
                "InverseGamma",
                "Weibull",
                "Pareto",
                "ChiSquared",
                "Uniform",
                "IrwinHall",
                "Cauchy",
                "Laplace",
                "StudentT",
                "Binomial",
                "NegativeBinomial",
                "Geometric",
                "Hypergeometric",
                "Poisson",
                "PoissonBinomial",
                "Categorical",
            ]
        )
    )
    match name:
        case "Normal":
            mean, var = draw(locations), draw(scales)
            return Normal(mean=mean, var=var), scipy.stats.norm(mean, sqrt(var))
        case "Lognormal":
            # Drawn through log(X) ~ Normal(mu, sigma2). From sigma2 around 3 the tail
            # is so heavy that integrating it for a truncated mean warns that it
            # cannot converge.
            lognormal = Lognormal.from_normal_mean_var(
                draw(st.floats(min_value=-5.0, max_value=5.0)),
                draw(st.floats(min_value=0.01, max_value=2.0)),
            )
            return lognormal, scipy.stats.lognorm(
                s=sqrt(lognormal.normal_var), scale=exp(lognormal.normal_mean)
            )
        case "Beta":
            alpha, beta = draw(shapes), draw(shapes)
            return Beta(alpha=alpha, beta=beta), scipy.stats.beta(alpha, beta)
        case "Beta4":
            alpha, beta, low, width = draw(shapes), draw(shapes), draw(locations), draw(widths)
            # The library only has the ends, and `high - low` differs from the drawn
            # width by rounding, which shows in the cdf where it is steep.
            high = low + width
            return (
                Beta4(alpha=alpha, beta=beta, minimum=low, maximum=high),
                scipy.stats.beta(alpha, beta, loc=low, scale=high - low),
            )
        case "Gamma":
            shape, scale = draw(shapes), draw(scales)
            return Gamma(shape=shape, scale=scale), scipy.stats.gamma(shape, scale=scale)
        case "Exponential":
            rate = draw(scales)
            return Exponential(rate=rate), scipy.stats.expon(scale=1 / rate)
        case "InverseGamma":
            shape, scale = draw(shapes), draw(scales)
            return InverseGamma(shape=shape, scale=scale), scipy.stats.invgamma(shape, scale=scale)
        case "Weibull":
            shape, scale = draw(shapes), draw(scales)
            return Weibull(shape=shape, scale=scale), scipy.stats.weibull_min(shape, scale=scale)
        case "Pareto":
            # A location of 0 is the classic Pareto, which has rules of its own.
            shape, scale = draw(shapes), draw(scales)
            loc = draw(st.one_of(st.just(0.0), st.just(-scale), locations))
            return Pareto(shape=shape, scale=scale, loc=loc), scipy.stats.pareto(shape, loc=loc, scale=scale)
        case "ChiSquared":
            df = draw(shapes)
            return ChiSquared(df=df), scipy.stats.chi2(df)
        case "Uniform":
            low, width = draw(locations), draw(widths)
            high = low + width
            return Uniform(low=low, high=high), scipy.stats.uniform(low, high - low)
        case "IrwinHall":
            n, low, width = draw(st.integers(min_value=2, max_value=40)), draw(locations), draw(widths)
            return IrwinHall(n=n, low=low, width=width), scipy.stats.irwinhall(n, loc=low, scale=width)
        case "Cauchy":
            loc, scale = draw(locations), draw(scales)
            return Cauchy(loc=loc, scale=scale), scipy.stats.cauchy(loc, scale)
        case "Laplace":
            loc, scale = draw(locations), draw(scales)
            return Laplace(loc=loc, scale=scale), scipy.stats.laplace(loc, scale)
        case "StudentT":
            # Degrees of freedom of exactly 1 would be a Cauchy. Below 1 the tails are
            # so heavy that there is no mean; between 1 and 2 no variance.
            df = draw(st.floats(min_value=1.05, max_value=60.0))
            loc, scale = draw(locations), draw(scales)
            return StudentT(df=df, loc=loc, scale=scale), scipy.stats.t(df, loc, scale)
        case "Binomial":
            # For a tiny p > 0, scipy's Binomial pmf overflows (p < 1e-307) and its
            # inverse cdf fails to bracket a root near q = 1 (p around 1e-15).
            p = draw(st.one_of(st.just(0.0), st.floats(min_value=1e-9, max_value=1.0)))
            n = draw(st.integers(min_value=0, max_value=10_000))
            return Binomial(n=n, p=p), scipy.stats.binom(n, p)
        case "NegativeBinomial":
            r, p = draw(shapes), draw(success_probabilities)
            return NegativeBinomial(r=r, p=p), scipy.stats.nbinom(r, p)
        case "Geometric":
            p = draw(success_probabilities)
            return Geometric(p=p), scipy.stats.nbinom(1, p)
        case "Hypergeometric":
            # scipy divides by zero in the moments of a degenerate urn (nothing or
            # everything marked or drawn) and of a population below 4.
            population = draw(st.integers(min_value=4, max_value=2_000))
            successes = draw(st.integers(min_value=1, max_value=population - 1))
            draws = draw(st.integers(min_value=1, max_value=population - 1))
            return (
                Hypergeometric(population=population, successes=successes, draws=draws),
                scipy.stats.hypergeom(population, successes, draws),
            )
        case "PoissonBinomial":
            trials = PoissonBinomial(draw(st.lists(trial_probabilities, min_size=1, max_size=30)))
            counts = np.arange(len(trials.probabilities) + 1)
            return trials, scipy.stats.rv_discrete(values=(counts, trials.pdf(counts))).freeze()
        case "Categorical":
            categorical = draw(categoricals)
            return categorical, scipy.stats.rv_discrete(
                values=(categorical.values, categorical.probabilities)
            ).freeze()
        case _:
            lam = draw(st.floats(min_value=0.01, max_value=1e3))
            return Poisson(lam=lam), scipy.stats.poisson(lam)


def rounding(dist: Any, x: float) -> float:
    # How far a computed quantile x can be from the exact one: a few units in the last
    # place of x, or of the support ends when they are finite, since a quantile of
    # Beta4 or Uniform is computed on the scale of its interval.
    low, high = (float(end) for end in dist.support)
    scale = abs(x) if min(low, -high) < -1e300 else max(abs(x), abs(low), abs(high))
    return 4 * ulp(scale)


# One ordinary instance of every named distribution, paired with scipy's version.
# Each property also runs on all of these, so that every distribution's methods are
# exercised (and covered) on every run, whatever Hypothesis happens to draw.
_EXAMPLE_LOGNORMAL = Lognormal(mean=2.0, var=3.0)
_EXAMPLE_PB = PoissonBinomial([0.1, 0.5, 0.5, 0.9])
EVERY_NAMED: list[tuple[UnivariateDistribution[Any], Any]] = [
    (Normal(mean=1.0, var=4.0), scipy.stats.norm(loc=1.0, scale=2.0)),
    (
        _EXAMPLE_LOGNORMAL,
        scipy.stats.lognorm(
            s=sqrt(_EXAMPLE_LOGNORMAL.normal_var), scale=exp(_EXAMPLE_LOGNORMAL.normal_mean)
        ),
    ),
    (Beta(alpha=2.0, beta=5.0), scipy.stats.beta(2.0, 5.0)),
    (
        Beta4(alpha=2.0, beta=5.0, minimum=-3.0, maximum=7.0),
        scipy.stats.beta(2.0, 5.0, loc=-3.0, scale=10.0),
    ),
    (Gamma(shape=2.0, scale=1.5), scipy.stats.gamma(2.0, scale=1.5)),
    (ChiSquared(df=3), scipy.stats.chi2(3)),
    (InverseGamma(shape=3.0, scale=2.0), scipy.stats.invgamma(3.0, scale=2.0)),
    (Weibull(shape=1.5, scale=2.0), scipy.stats.weibull_min(1.5, scale=2.0)),
    (Rayleigh(scale=2.0), scipy.stats.rayleigh(scale=2.0)),
    (Pareto(shape=2.5, scale=1.5), scipy.stats.pareto(2.5, scale=1.5)),
    (Lomax(shape=0.8, scale=2.0), scipy.stats.pareto(0.8, loc=-2.0, scale=2.0)),
    (Exponential(rate=0.5), scipy.stats.expon(scale=2.0)),
    (Uniform(low=-1.0, high=3.0), scipy.stats.uniform(loc=-1.0, scale=4.0)),
    (
        IrwinHall(n=4, low=-1.0, width=0.5),
        scipy.stats.irwinhall(4, loc=-1.0, scale=0.5),
    ),
    (Cauchy(loc=1.0, scale=2.0), scipy.stats.cauchy(loc=1.0, scale=2.0)),
    (Laplace(loc=1.0, scale=2.0), scipy.stats.laplace(loc=1.0, scale=2.0)),
    (StudentT(df=1.5, loc=1.0, scale=2.0), scipy.stats.t(1.5, loc=1.0, scale=2.0)),
    (StudentT(df=5.0, loc=-1.0, scale=0.5), scipy.stats.t(5.0, loc=-1.0, scale=0.5)),
    (Binomial(n=20, p=0.3), scipy.stats.binom(20, 0.3)),
    (NegativeBinomial(r=3.5, p=0.4), scipy.stats.nbinom(3.5, 0.4)),
    (Geometric(p=0.25), scipy.stats.nbinom(1, 0.25)),
    (
        Hypergeometric(population=30, successes=12, draws=10),
        scipy.stats.hypergeom(30, 12, 10),
    ),
    (Poisson(lam=4.5), scipy.stats.poisson(4.5)),
    (
        _EXAMPLE_PB,
        scipy.stats.rv_discrete(values=(range(5), _EXAMPLE_PB.pdf(np.arange(5)))).freeze(),
    ),
    (
        Categorical({-2: 0.1, 0: 0.4, 3: 0.2, 7: 0.3}),
        scipy.stats.rv_discrete(values=([-2, 0, 3, 7], [0.1, 0.4, 0.2, 0.3])).freeze(),
    ),
]


def with_every_named_distribution(**kwargs: Any) -> Callable[[Any], Any]:
    # Add an explicit Hypothesis example for each of EVERY_NAMED, passed as `named`,
    # with `kwargs` for the property's other arguments.
    def decorate(test: Any) -> Any:
        for named in EVERY_NAMED:
            test = example(named=named, **kwargs)(test)
        return test

    return decorate

