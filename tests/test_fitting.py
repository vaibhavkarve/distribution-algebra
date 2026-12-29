"""Fitting distributions to data, to summary moments and quantiles, and to brackets."""

import re
import textwrap
from collections.abc import Callable
from math import inf, isclose
from pathlib import Path
from typing import Any

import attrs
import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    Beta4,
    Binomial,
    Categorical,
    Cauchy,
    ChiSquared,
    Die,
    Exponential,
    Fit,
    Gamma,
    Geometric,
    InverseGamma,
    Lognormal,
    Mixture,
    NegativeBinomial,
    Normal,
    P,
    Poisson,
    Uniform,
    UnivariateDistribution,
    fitting,
    truncate,
)

SAMPLE_SIZE = 400


@st.composite
def fittable(draw: st.DrawFn) -> tuple[UnivariateDistribution[Any], Callable[..., Fit[Any]]]:
    """Draw a distribution that can be fitted, and the call that fits data to its class."""
    shape = st.floats(min_value=0.5, max_value=20.0)
    scale = st.floats(min_value=0.1, max_value=50.0)
    match draw(st.integers(min_value=0, max_value=11)):
        case 0:
            return Normal(mean=draw(st.floats(-100, 100)), var=draw(scale)), Normal.fit
        case 1:
            mu, sigma2 = draw(st.floats(-3, 3)), draw(st.floats(0.05, 1.5))
            return Lognormal.from_normal_mean_var(mu, sigma2), Lognormal.fit
        case 2:
            return Gamma(shape=draw(shape), scale=draw(scale)), Gamma.fit
        case 3:
            return Beta(alpha=draw(shape), beta=draw(shape)), Beta.fit
        case 4:
            return ChiSquared(df=draw(shape)), ChiSquared.fit
        case 5:
            low = draw(st.floats(-100, 100))
            return Uniform(low=low, high=low + draw(scale)), Uniform.fit
        case 6:
            return Cauchy(loc=draw(st.floats(-100, 100)), scale=draw(scale)), Cauchy.fit
        case 7:
            return Poisson(lam=draw(st.floats(0.5, 100.0))), Poisson.fit
        case 8:
            n = draw(st.integers(min_value=1, max_value=200))
            return Binomial(n=n, p=draw(st.floats(0.05, 0.95))), lambda data, **kw: Binomial.fit(
                data, n, **kw
            )
        case 11:
            return InverseGamma(shape=draw(shape), scale=draw(scale)), InverseGamma.fit
        case 9:
            r, p = draw(st.floats(0.5, 20.0)), draw(st.floats(0.05, 0.7))
            return NegativeBinomial(r=r, p=p), NegativeBinomial.fit
        case _:
            weights = draw(st.lists(st.floats(0.05, 1.0), min_size=2, max_size=8))
            pmf = {value: w / sum(weights) for value, w in enumerate(weights)}
            return Categorical(pmf), Categorical.fit


def draws(dist: UnivariateDistribution[Any], seed: int, size: int = SAMPLE_SIZE) -> Any:
    """Draw `size` values from `dist`, reproducibly."""
    return dist.draw(size, np.random.default_rng(seed))


def log_likelihood(dist: UnivariateDistribution[Any], x: Any) -> float:
    """Return the log-likelihood of the values `x` under `dist`."""
    with np.errstate(divide="ignore"):
        return float(np.sum(np.log(dist.pdf(x))))


def parameters(dist: UnivariateDistribution[Any]) -> list[float]:
    """Return the floating-point parameters of a named distribution."""
    return [float(v) for v in attrs.astuple(dist) if isinstance(v, int | float)]


# ---- Fitting raw samples -----------------------------------------------------------


@given(fittable(), st.integers(min_value=0, max_value=2**32 - 1))
@example((Normal(mean=1.0, var=4.0), Normal.fit), 0)
@example((Lognormal(mean=2.0, var=3.0), Lognormal.fit), 0)
@example((Gamma(shape=2.0, scale=1.5), Gamma.fit), 0)
@example((InverseGamma(shape=3.0, scale=2.0), InverseGamma.fit), 0)
@example((Beta(alpha=2.0, beta=5.0), Beta.fit), 0)
@example((ChiSquared(df=3), ChiSquared.fit), 0)
@example((Uniform(low=-1.0, high=3.0), Uniform.fit), 0)
@example((Cauchy(loc=1.0, scale=2.0), Cauchy.fit), 0)
@example((Poisson(lam=4.5), Poisson.fit), 0)
@example((Binomial(n=20, p=0.3), lambda data, **kw: Binomial.fit(data, 20, **kw)), 0)
@example((NegativeBinomial(r=3.5, p=0.4), NegativeBinomial.fit), 0)
@example((Categorical({-2: 0.1, 0: 0.4, 3: 0.2, 7: 0.3}), Categorical.fit), 0)
def test_fit_matches_the_sample_it_was_drawn_from(
    case: tuple[UnivariateDistribution[Any], Callable[..., Fit[Any]]], seed: int
) -> None:
    dist, fit_to = case
    data = draws(dist, seed)
    fit = fit_to(data)
    assert isinstance(fit.distribution, type(dist))
    assert fit.n == SAMPLE_SIZE
    assert np.isfinite(fit.log_likelihood)
    # The KS statistic of a correct model is about 1 / sqrt(n) = 0.05; 0.2 is far out.
    assert 0 <= fit.ks < 0.2


@given(fittable(), st.integers(min_value=0, max_value=2**32 - 1))
@example((Normal(mean=1.0, var=4.0), Normal.fit), 0)
@example((Lognormal(mean=2.0, var=3.0), Lognormal.fit), 0)
@example((Gamma(shape=2.0, scale=1.5), Gamma.fit), 0)
@example((InverseGamma(shape=3.0, scale=2.0), InverseGamma.fit), 0)
@example((Beta(alpha=2.0, beta=5.0), Beta.fit), 0)
@example((ChiSquared(df=3), ChiSquared.fit), 0)
@example((Cauchy(loc=1.0, scale=2.0), Cauchy.fit), 0)
@example((NegativeBinomial(r=3.5, p=0.4), NegativeBinomial.fit), 0)
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_maximum_likelihood_beats_nearby_parameters(
    case: tuple[UnivariateDistribution[Any], Callable[..., Fit[Any]]], seed: int
) -> None:
    dist, fit_to = case
    if isinstance(dist, Uniform | Poisson | Binomial | Categorical):
        return  # Closed forms at the edge of the parameter space; no smooth maximum.
    data = draws(dist, seed)
    fit = fit_to(data)
    best = log_likelihood(fit.distribution, data)
    names = [f.name for f in attrs.fields(type(dist))]
    for name in names:
        for factor in (0.98, 1.02):
            nearby = attrs.evolve(
                fit.distribution, **{name: getattr(fit.distribution, name) * factor}
            )
            assert log_likelihood(nearby, data) <= best + 1e-6 * (1 + abs(best))


@given(fittable(), st.integers(min_value=0, max_value=2**32 - 1))
@example((Normal(mean=1.0, var=4.0), Normal.fit), 0)
@example((Poisson(lam=4.5), Poisson.fit), 0)
@example((Categorical({-2: 0.1, 0: 0.4, 3: 0.2, 7: 0.3}), Categorical.fit), 0)
@example((Gamma(shape=2.0, scale=1.5), Gamma.fit), 0)
@example((InverseGamma(shape=3.0, scale=2.0), InverseGamma.fit), 0)
@example((Beta(alpha=2.0, beta=5.0), Beta.fit), 0)
@example((Cauchy(loc=1.0, scale=2.0), Cauchy.fit), 0)
@example((Cauchy(loc=-11.0, scale=41.75), Cauchy.fit), 19238)
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_whole_number_weights_act_like_repeated_values(
    case: tuple[UnivariateDistribution[Any], Callable[..., Fit[Any]]], seed: int
) -> None:
    dist, fit_to = case
    if isinstance(dist, NegativeBinomial):
        return  # Thirty counts are often not spread out more than a Poisson.
    data = draws(dist, seed, size=30)
    weights = np.random.default_rng(seed).integers(1, 4, size=30)
    weighted = fit_to(data, weights=weights).distribution
    repeated = fit_to(np.repeat(data, weights)).distribution
    for a, b in zip(parameters(weighted), parameters(repeated), strict=True):
        assert isclose(a, b, rel_tol=1e-4, abs_tol=1e-6)


def test_cauchy_fit_of_values_near_the_smallest_floats_is_finite() -> None:
    fit = Cauchy.fit([0.0, 1.2265700683407441e-236, 1.3251105595364146e-243])
    assert fit.distribution.scale > 0
    assert np.isfinite(fit.distribution.loc)
    assert np.isfinite(fit.log_likelihood)


def test_zero_weight_values_are_ignored() -> None:
    fit = Uniform.fit([1.0, 2.0, 3.0, 1000.0], weights=[1, 1, 1, 0])
    assert fit.distribution == Uniform(low=1.0, high=3.0)
    assert fit.n == 3


@given(
    st.lists(st.floats(0.01, 100.0), min_size=2, max_size=40, unique=True),
    st.sampled_from(["Lognormal", "Gamma", "InverseGamma", "Uniform", "ChiSquared"]),
)
@example([1.0, 2.0, 4.0], "Lognormal")
@example([1.0, 2.0, 4.0], "Gamma")
@example([1.0, 2.0, 4.0], "InverseGamma")
@example([1.0, 2.0, 4.0], "Uniform")
@example([1.0, 2.0, 4.0], "ChiSquared")
def test_method_of_moments_matches_the_mean_and_variance(data: list[float], name: str) -> None:
    cls = {
        "Lognormal": Lognormal,
        "Gamma": Gamma,
        "InverseGamma": InverseGamma,
        "Uniform": Uniform,
        "ChiSquared": ChiSquared,
    }[name]
    fitted = cls.fit(data, method="moments").distribution
    if name == "ChiSquared":
        # A Chi-squared has one parameter: only the mean is matched.
        assert isclose(float(fitted.mean), np.mean(data), rel_tol=1e-9)
    else:
        assert isclose(float(fitted.mean), np.mean(data), rel_tol=1e-9)
        assert isclose(float(fitted.var), np.var(data), rel_tol=1e-6)


@given(st.lists(st.floats(0.01, 0.99), min_size=2, max_size=40, unique=True))
@example([0.2, 0.4, 0.5])
@example([0.010000000000000002, 0.01])  # Nearly equal data fits shapes near 1e33.
def test_beta_method_of_moments_matches_the_mean_and_variance(data: list[float]) -> None:
    fitted = Beta.fit(data, method="moments").distribution
    assert isclose(float(fitted.mean), np.mean(data), rel_tol=1e-9)
    assert isclose(float(fitted.var), np.var(data), rel_tol=1e-6)


@given(st.lists(st.integers(0, 60), min_size=2, max_size=40))
@example([0, 1, 5, 9, 2])
@example([36, 49, 49, 51, 60, 49])  # The mean and the variance are equal up to rounding.
def test_negative_binomial_method_of_moments_matches_the_mean_and_variance(
    data: list[int],
) -> None:
    # Leave out data whose variance equals its mean up to rounding: either outcome is right.
    assume(not isclose(np.var(data), np.mean(data), rel_tol=1e-9, abs_tol=0.0) or np.var(data) == 0)
    if not np.var(data) > np.mean(data):
        with pytest.raises(ValueError, match="spread to fit|needs 0 < mean < var"):
            NegativeBinomial.fit(data, method="moments")
        return
    fitted = NegativeBinomial.fit(data, method="moments").distribution
    assert isclose(float(fitted.mean), np.mean(data), rel_tol=1e-9)
    assert isclose(float(fitted.var), np.var(data), rel_tol=1e-6)


def test_beta4_fit_recovers_the_range_and_shapes() -> None:
    truth = Beta4(alpha=2.0, beta=5.0, minimum=-3.0, maximum=7.0)
    fit = Beta4.fit(draws(truth, 0, 20_000), minimum=-3.0, maximum=7.0)
    assert isclose(fit.distribution.alpha, 2.0, rel_tol=0.1)
    assert isclose(fit.distribution.beta, 5.0, rel_tol=0.1)
    moments = Beta4.fit(draws(truth, 0, 20_000), -3.0, 7.0, method="moments").distribution
    assert isclose(moments.alpha, 2.0, rel_tol=0.1)


def test_beta4_fit_estimates_the_end_points() -> None:
    truth = Beta4(alpha=2.0, beta=5.0, minimum=-3.0, maximum=7.0)
    data = draws(truth, 0, 5_000)
    fitted = Beta4.fit(data).distribution
    assert isclose(fitted.minimum, -3.0, abs_tol=0.3)
    assert isclose(fitted.maximum, 7.0, abs_tol=0.3)
    assert isclose(fitted.alpha, 2.0, rel_tol=0.25)
    assert isclose(fitted.beta, 5.0, rel_tol=0.25)


@given(
    data=st.lists(st.floats(-1e3, 1e3), min_size=3, max_size=30, unique=True),
    method=st.sampled_from(["mle", "moments"]),
)
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_beta4_fit_with_free_ends_encloses_the_data(data: list[float], method: Any) -> None:
    assume(max(data) - min(data) > 1e-6)
    fit = Beta4.fit(data, method=method)
    low, high = fit.distribution.support
    assert low < min(data)
    assert high > max(data)
    assert np.isfinite(fit.log_likelihood)


def test_beta4_fit_with_free_ends_never_fits_worse_than_the_widened_data() -> None:
    data = draws(Beta4(alpha=0.6, beta=0.8, minimum=0.0, maximum=1.0), 3, 200)
    gap = (data.max() - data.min()) / (len(data) + 1)
    widened = Beta4.fit(data, minimum=data.min() - gap, maximum=data.max() + gap)
    assert Beta4.fit(data).log_likelihood >= widened.log_likelihood - 1e-9


def test_beta4_fit_keeps_the_end_point_it_is_given() -> None:
    data = draws(Beta4(alpha=2.0, beta=5.0, minimum=10.0, maximum=20.0), 1, 300)
    only_minimum = Beta4.fit(data, minimum=10.0).distribution
    assert only_minimum.minimum == 10.0
    assert only_minimum.maximum > data.max()
    only_maximum = Beta4.fit(data, maximum=20.0).distribution
    assert only_maximum.maximum == 20.0
    assert only_maximum.minimum < data.min()


@pytest.mark.parametrize("minimum, maximum", [(10.0, None), (None, 20.0)])
def test_beta4_fit_with_one_end_given_searches_for_the_other(
    minimum: float | None, maximum: float | None
) -> None:
    data = draws(Beta4(alpha=3.0, beta=3.0, minimum=10.0, maximum=20.0), 1, 300)
    gap = (data.max() - data.min()) / (len(data) + 1)
    widened = Beta4.fit(
        data,
        data.min() - gap if minimum is None else minimum,
        data.max() + gap if maximum is None else maximum,
    )
    fit = Beta4.fit(data, minimum, maximum)
    assert fit.log_likelihood > widened.log_likelihood + 1e-3


@given(
    data=st.lists(st.floats(-1e3, 1e3), min_size=3, max_size=30, unique=True),
    given_ends=st.sampled_from([(None, None), (-2e3, None), (None, 2e3), (-2e3, 2e3)]),
)
@example([0.0, 1.0, 5.0], (None, None))
@example([0.0, 1.0, 5.0], (-2.0, None))
@example([0.0, 1.0, 5.0], (None, 8.0))
@example([0.0, 1.0, 5.0], (-2.0, 8.0))
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_beta4_moments_fit_only_widens_the_data_by_one_gap(
    data: list[float], given_ends: tuple[float | None, float | None]
) -> None:
    assume(max(data) - min(data) > 1e-6)
    gap = (max(data) - min(data)) / (len(data) + 1)
    minimum, maximum = given_ends
    low, high = Beta4.fit(data, minimum, maximum, method="moments").distribution.support
    assert isclose(low, min(data) - gap if minimum is None else minimum)
    assert isclose(high, max(data) + gap if maximum is None else maximum)


@given(
    st.lists(st.floats(0.01, 0.99), min_size=3, max_size=30, unique=True),
    st.floats(-100.0, 100.0),
    st.floats(0.5, 100.0),
    st.sampled_from(["mle", "moments"]),
)
@example([0.1, 0.4, 0.5, 0.9], 0.0, 1.0, "mle")
@example([0.1, 0.4, 0.5, 0.9], 0.0, 1.0, "moments")
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_beta4_fit_with_both_ends_given_is_a_beta_fit_of_the_rescaled_data(
    unit: list[float], minimum: float, width: float, method: Any
) -> None:
    assume(max(unit) - min(unit) > 1e-3)
    fit = Beta4.fit([minimum + width * u for u in unit], minimum, minimum + width, method=method)
    reference = Beta.fit(unit, method=method).distribution
    assert isclose(fit.distribution.alpha, reference.alpha, rel_tol=1e-6)
    assert isclose(fit.distribution.beta, reference.beta, rel_tol=1e-6)


def test_beta4_fit_falls_back_to_the_widened_data_when_the_likelihood_has_no_maximum() -> None:
    data = draws(Normal(mean=0.0, var=1.0), 0, 2_000)
    gap = (data.max() - data.min()) / (len(data) + 1)
    distribution = Beta4.fit(data).distribution
    assert isclose(distribution.minimum, data.min() - gap)
    assert isclose(distribution.maximum, data.max() + gap)


def test_beta4_fit_rejects_a_value_outside_the_given_end_point() -> None:
    with pytest.raises(ValueError, match="needs values in"):
        Beta4.fit([1.0, 2.0, 3.0], minimum=2.0)
    with pytest.raises(ValueError, match="needs values in"):
        Beta4.fit([1.0, 2.0, 3.0], maximum=2.0)
    with pytest.raises(ValueError, match="spread to fit"):
        Beta4.fit([2.0, 2.0])


def test_fit_recovers_parameters_from_a_large_sample() -> None:
    gamma = Gamma.fit(draws(Gamma(shape=3.0, scale=2.0), 1, 50_000)).distribution
    assert isclose(gamma.shape, 3.0, rel_tol=0.05)
    assert isclose(gamma.scale, 2.0, rel_tol=0.05)
    cauchy = Cauchy.fit(draws(Cauchy(loc=1.0, scale=2.0), 1, 50_000)).distribution
    assert isclose(cauchy.loc, 1.0, abs_tol=0.1)
    assert isclose(cauchy.scale, 2.0, rel_tol=0.05)
    nbinom = NegativeBinomial.fit(draws(NegativeBinomial(r=3.5, p=0.4), 1, 50_000)).distribution
    assert isclose(nbinom.r, 3.5, rel_tol=0.1)
    assert isclose(nbinom.p, 0.4, rel_tol=0.05)
    chi = ChiSquared.fit(draws(ChiSquared(df=4.0), 1, 50_000)).distribution
    assert isclose(chi.df, 4.0, rel_tol=0.05)
    beta = Beta.fit(draws(Beta(alpha=2.0, beta=5.0), 1, 50_000)).distribution
    assert isclose(beta.alpha, 2.0, rel_tol=0.05)
    assert isclose(beta.beta, 5.0, rel_tol=0.05)


def test_binomial_fit_estimates_p() -> None:
    assert Binomial.fit([2, 3, 4], n=10).distribution == Binomial(n=10, p=0.3)


@given(
    st.integers(min_value=5, max_value=30),
    st.floats(0.3, 0.9),
    st.integers(min_value=0, max_value=2**32 - 1),
)
@example(20, 0.5, 0)
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_binomial_fit_estimates_the_number_of_tries(n: int, p: float, seed: int) -> None:
    data = draws(Binomial(n=n, p=p), seed, 5_000)
    fitted = Binomial.fit(data).distribution
    assert isclose(fitted.n * fitted.p, data.mean(), rel_tol=1e-9)
    assert abs(fitted.n - n) <= max(2, 0.3 * n)
    assert fitted.n >= data.max()


def test_binomial_fit_with_known_tries_ignores_the_search() -> None:
    assert Binomial.fit([2, 3, 4], 10, max_tries=1).distribution == Binomial(n=10, p=0.3)


def test_categorical_fit_is_the_weighted_frequency() -> None:
    fit = Categorical.fit([1, 1, 2, 5], weights=[1, 1, 1, 1])
    assert fit.distribution == Categorical({1: 0.5, 2: 0.25, 5: 0.25})
    assert fit.ks == 0.0


def test_poisson_fit_is_the_mean() -> None:
    assert isclose(Poisson.fit([3, 5, 2, 4, 6, 3]).distribution.lam, 23 / 6)


def test_normal_fit_uses_divisor_n() -> None:
    assert Normal.fit([1.0, 2.0, 3.0]).distribution == Normal(mean=2.0, var=2 / 3)


def test_fit_reports_how_well_it_matches() -> None:
    data = draws(Normal(mean=0.0, var=1.0), 0)
    good = Normal.fit(data)
    skewed = Normal.fit(draws(Gamma(shape=1.0, scale=1.0), 0))
    assert good.ks < skewed.ks
    assert good.sample is not None
    assert good.weights is not None
    assert good.edges is None
    assert good.counts is None
    assert np.isclose(good.weights.sum(), 1.0)
    lognormal = Lognormal.fit(np.exp(data))
    assert isclose(lognormal.log_likelihood, good.log_likelihood - float(np.sum(data)))


# ---- Summary moments and quantiles --------------------------------------------------


@given(
    st.sampled_from(["Gamma", "InverseGamma", "Beta", "Uniform", "NegativeBinomial"]),
    st.floats(0.5, 20.0),
    st.floats(0.05, 0.7),
)
@example("Gamma", 3.0, 0.4)
@example("InverseGamma", 3.0, 0.4)
@example("Beta", 3.0, 0.4)
@example("Uniform", 3.0, 0.4)
@example("NegativeBinomial", 3.0, 0.4)
def test_from_moments_reproduces_the_mean_and_variance(name: str, a: float, b: float) -> None:
    truth: Any = {
        "Gamma": Gamma(shape=a, scale=b),
        "InverseGamma": InverseGamma(shape=a + 2, scale=b),  # Above 2, so it has a variance.
        "Beta": Beta(alpha=a, beta=a + b),
        "Uniform": Uniform(low=b, high=a + b),
        "NegativeBinomial": NegativeBinomial(r=a, p=b),
    }[name]
    rebuilt = type(truth).from_moments(float(truth.mean), float(truth.var))
    assert isclose(float(rebuilt.mean), float(truth.mean), rel_tol=1e-9)
    assert isclose(float(rebuilt.var), float(truth.var), rel_tol=1e-9)


@given(
    st.sampled_from(["Normal", "Lognormal", "Gamma", "Cauchy"]),
    st.floats(0.5, 20.0),
    st.floats(0.5, 20.0),
    st.floats(0.02, 0.3),
    st.floats(0.7, 0.98),
)
@example("Normal", 3.0, 2.0, 0.1, 0.9)
@example("Lognormal", 3.0, 2.0, 0.1, 0.9)
@example("Gamma", 3.0, 2.0, 0.1, 0.9)
@example("Cauchy", 3.0, 2.0, 0.1, 0.9)
def test_from_quantiles_passes_through_the_given_quantiles(
    name: str, a: float, b: float, p_low: float, p_high: float
) -> None:
    truth: Any = {
        "Normal": Normal(mean=a, var=b),
        "Lognormal": Lognormal.from_normal_mean_var(a / 10, b / 10),
        "Gamma": Gamma(shape=a, scale=b),
        "Cauchy": Cauchy(loc=a, scale=b),
    }[name]
    low = (p_low, float(truth.quantile(p_low)))
    high = (p_high, float(truth.quantile(p_high)))
    rebuilt = type(truth).from_quantiles(low, high)
    assert isclose(float(rebuilt.quantile(p_low)), low[1], rel_tol=1e-6, abs_tol=1e-9)
    assert isclose(float(rebuilt.quantile(p_high)), high[1], rel_tol=1e-6, abs_tol=1e-9)
    assert all(
        isclose(x, y, rel_tol=1e-4) for x, y in zip(parameters(rebuilt), parameters(truth), strict=True)
    )


def test_from_quantiles_of_a_report() -> None:
    income = Lognormal.from_quantiles(low=(0.1, 40_000), high=(0.9, 200_000))
    assert isclose(float(income.quantile(0.1)), 40_000, rel_tol=1e-9)
    assert isclose(float(income.quantile(0.9)), 200_000, rel_tol=1e-9)


# ---- Brackets ------------------------------------------------------------------------


@given(
    st.sampled_from(["Normal", "Lognormal", "Gamma", "InverseGamma", "Beta", "ChiSquared", "Cauchy", "Uniform"]),
    st.floats(1.0, 20.0),
    st.floats(1.0, 20.0),
)
@example("Normal", 5.0, 3.0)
@example("Lognormal", 5.0, 3.0)
@example("Gamma", 5.0, 3.0)
@example("InverseGamma", 5.0, 3.0)
@example("Beta", 5.0, 3.0)
@example("ChiSquared", 5.0, 3.0)
@example("Cauchy", 5.0, 3.0)
@example("Uniform", 5.0, 3.0)
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_fit_brackets_recovers_the_distribution_the_counts_came_from(
    name: str, a: float, b: float
) -> None:
    truth: Any = {
        "Normal": Normal(mean=a, var=b),
        "Lognormal": Lognormal.from_normal_mean_var(a / 10, b / 10),
        "Gamma": Gamma(shape=a, scale=b),
        "InverseGamma": InverseGamma(shape=a, scale=b),
        "Beta": Beta(alpha=a, beta=b),
        "ChiSquared": ChiSquared(df=a),
        "Cauchy": Cauchy(loc=a, scale=b),
        "Uniform": Uniform(low=a, high=a + b),
    }[name]
    probabilities = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]
    inner = [float(truth.quantile(p)) for p in probabilities]
    first, last = {
        "Normal": (-inf, inf),
        "Cauchy": (-inf, inf),
        "Beta": (0.0, 1.0),
        "Uniform": (a - 1.0, a + b + 1.0),
    }.get(name, (0.0, inf))
    edges = [first, *inner, last]
    # Expected counts out of a million households.
    cdf = np.concatenate([[0.0], [float(truth.cdf(e)) for e in inner], [1.0]])
    counts = 1e6 * np.diff(cdf)
    fit = type(truth).fit_brackets(edges, counts)
    assert fit.n == 1_000_000
    assert fit.ks < 1e-3
    for x, y in zip(parameters(fit.distribution), parameters(truth), strict=True):
        assert isclose(x, y, rel_tol=1e-2)


def test_fit_brackets_fits_households_per_income_bracket() -> None:
    fit = Lognormal.fit_brackets(
        edges=[0, 25_000, 50_000, 100_000, 200_000, inf], counts=[120, 180, 300, 280, 120]
    )
    assert fit.n == 1000
    assert fit.sample is None
    assert fit.weights is None
    assert fit.edges is not None
    assert fit.counts is not None
    assert 50_000 < float(fit.distribution.median) < 100_000
    assert np.isfinite(fit.log_likelihood)
    assert fit.ks < 0.1


# ---- Bad input ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: Normal.fit([]), "no data"),
        (lambda: Normal.fit([1.0, np.nan]), "infinite or missing"),
        (lambda: Normal.fit([1.0, np.inf]), "infinite or missing"),
        (lambda: Normal.fit([1.0, 2.0], weights=[1.0]), "one weight per value"),
        (lambda: Normal.fit([1.0, 2.0], weights=[1.0, -1.0]), "not negative"),
        (lambda: Normal.fit([1.0, 2.0], weights=[1.0, np.nan]), "not negative"),
        (lambda: Normal.fit([1.0, 2.0], weights=[0.0, 0.0]), "At least one weight"),
        (lambda: Normal.fit([2.0, 2.0, 2.0]), "all equal"),
        (lambda: Uniform.fit([2.0, 2.0]), "all equal"),
        (lambda: Lognormal.fit([1.0, 0.0]), "needs values in"),
        (lambda: Gamma.fit([1.0, -1.0]), "needs values in"),
        (lambda: Gamma.fit([2.0, 2.0, 2.0]), "all equal"),
        (lambda: Gamma.fit([2.0, 2.0, 2.0], method="moments"), "all equal"),
        (lambda: Gamma.fit([1.0, 1.0 + 1e-7]), "nearly so"),
        (lambda: Beta.fit([0.2, 1.0]), "needs values in"),
        (lambda: Beta.fit([0.5, 0.5]), "all equal"),
        (lambda: Beta.fit([0.5, 0.5 + 1e-12]), "too close together"),
        (lambda: Beta4.fit([1.0, 5.0], minimum=1.0, maximum=5.0), "needs values in"),
        (lambda: ChiSquared.fit([1.0, 0.0]), "needs values in"),
        (lambda: ChiSquared.fit([1e300, 2e300]), "No degrees of freedom"),
        (lambda: Poisson.fit([1.5, 2.0]), "whole numbers"),
        (lambda: Poisson.fit([-1, 2]), "whole numbers"),
        (lambda: Poisson.fit([0, 0]), "Every count is 0"),
        (lambda: Binomial.fit([1, 11], n=10), "whole numbers"),
        (lambda: Binomial.fit([1, 2], n=0), "at least 1"),
        (lambda: Binomial.fit([0, 1, 1, 4]), "less spread out"),
        (lambda: Binomial.fit([1, 2, 2, 3], max_tries=3), "still rising"),
        (lambda: NegativeBinomial.fit([1, 1, 2]), "use Poisson.fit"),
        (lambda: NegativeBinomial.fit([0, 0], method="moments"), "all equal"),
        (lambda: NegativeBinomial.fit([1, 1, 2], method="moments"), "needs 0 < mean < var"),
        (lambda: Categorical.fit([1.5, 2.0]), "whole numbers"),
        (lambda: Cauchy.fit([1.0, 1.0, 1.0, 2.0]), "must exceed"),
    ],
)
def test_fit_rejects_bad_input_with_a_clear_message(call: Callable[[], Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: Normal.from_quantiles((0.9, 1.0), (0.1, 2.0)), "probability"),
        (lambda: Normal.from_quantiles((0.1, 3.0), (0.9, 2.0)), "must exceed"),
        (lambda: Lognormal.from_quantiles((0.1, -1.0), (0.9, 2.0)), "must be positive"),
        (lambda: Gamma.from_quantiles((0.1, 1.0), (0.9, 1.0000001)), "No shape"),
        (lambda: Gamma.from_moments(1.0, 0.0), "positive variance"),
        (lambda: Gamma.from_moments(float("inf"), 1.0), "finite mean"),
        (lambda: Beta.from_moments(2.0, 0.1), "0 < mean < 1"),
        (lambda: Beta.from_moments(0.5, 0.3), "var < mean"),
        (lambda: Uniform.from_moments(1.0, -1.0), "positive variance"),
        (lambda: NegativeBinomial.from_moments(3.0, 2.0), "needs 0 < mean < var"),
        (lambda: Normal.fit_brackets([0, 1, 2], [1]), "one more edge"),
        (lambda: Normal.fit_brackets([0, 1], [1]), "at least two counts"),
        (lambda: Normal.fit_brackets([0, 2, 1, 3], [1, 1, 1]), "increasing"),
        (lambda: Normal.fit_brackets([0, 1, 2, 3], [1, -1, 1]), "not negative"),
        (lambda: Normal.fit_brackets([0, 1, 2, 3], [1, np.nan, 1]), "not negative"),
        (lambda: Normal.fit_brackets([0, 1, 2, 3], [0, 5, 0]), "at least two brackets"),
    ],
)
def test_constructors_reject_bad_input_with_a_clear_message(
    call: Callable[[], Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        call()


def test_a_uniform_cannot_be_fitted_to_an_open_ended_bracket() -> None:
    with pytest.raises(ValueError, match="finite edges"):
        Uniform.fit_brackets([0, 1, 2, inf], [5, 5, 5])
    with pytest.raises(ValueError, match="finite edges"):
        Uniform.fit_brackets([-inf, 1, 2, 3], [5, 5, 5])


def test_a_uniform_fitted_to_two_neighboring_brackets_keeps_their_ratio() -> None:
    fit = Uniform.fit_brackets([0, 1, 2, 3, 4], [0, 30, 10, 0])
    low, high = fit.distribution.low, fit.distribution.high
    assert 1 <= low < 2 < high <= 3
    assert float(fit.distribution.cdf(2)) == pytest.approx(0.75, abs=1e-3)


def test_a_beta_cannot_be_fitted_outside_zero_to_one() -> None:
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        Beta.fit_brackets([0, 0.5, 2], [5, 5])


def test_fit_brackets_survives_a_search_that_overflows() -> None:
    # Nearly all households in the first bracket: the best Lognormal is absurdly wide,
    # and the search passes through variances too large for a float.
    fit = Lognormal.fit_brackets([0, 2.9, 7.3, 8.9, inf], [1e6, 0, 1, 10])
    assert np.isfinite(fit.log_likelihood)
    assert fit.ks < 1e-3


def test_every_code_block_on_the_fitting_page_runs() -> None:
    page = (Path(__file__).resolve().parent.parent / "docs" / "fitting-data.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", page, flags=re.DOTALL)
    assert len(blocks) == 12
    for block in blocks:
        exec(block, {})  # noqa: S102 (the documented examples)


def test_the_fitting_example_on_the_use_cases_page_runs() -> None:
    page = (Path(__file__).resolve().parent.parent / "docs" / "use-cases.md").read_text()
    section = page.split("## Fitting a distribution to data")[1].split("\n## ")[0]
    (block,) = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    namespace: dict[str, Any] = {}
    exec(block, namespace)  # noqa: S102 (the documented example)
    assert isclose(namespace["lognormal"].ks, 0.126, abs_tol=5e-4)
    assert isclose(namespace["gamma"].ks, 0.132, abs_tol=5e-4)
    assert isclose(float(namespace["rent"].median), 2235, abs_tol=1)
    assert isclose(float(namespace["rent"].ci(0.9)[0]), 1376, abs_tol=1)
    assert isclose(float(P(namespace["rent"] > 3_000)), 0.16, abs_tol=0.005)


@pytest.mark.parametrize(
    "documented",
    [
        fitting,
        Normal.fit,
        Lognormal.fit,
        Lognormal.fit_brackets,
        Beta.fit_brackets,
        Gamma.fit,
        Beta.fit,
        Poisson.fit,
        Mixture.fit,
        Mixture.fit_brackets,
    ],
    ids=lambda documented: getattr(documented, "__qualname__", "fitting module"),
)
def test_the_examples_in_the_docstrings_run(documented: Any) -> None:
    blocks = re.findall(r"```python\n(.*?)```", documented.__doc__, flags=re.DOTALL)
    assert blocks
    for block in blocks:
        exec(textwrap.dedent(block), {})  # noqa: S102 (the documented examples)


FITTABLE: tuple[type[UnivariateDistribution[Any]], ...] = (
    Normal,
    Lognormal,
    Gamma,
    InverseGamma,
    Beta,
    Beta4,
    ChiSquared,
    Uniform,
    Cauchy,
    Poisson,
    Binomial,
    NegativeBinomial,
    Categorical,
    Mixture,
)


def test_the_fitting_page_lists_exactly_the_classes_with_fit() -> None:
    page = (Path(__file__).resolve().parent.parent / "docs" / "fitting-data.md").read_text()
    section = page.split("## Which distributions can be fitted")[1].split("## What cannot")[0]
    listed = set(re.findall(r"^\| `(\w+)` \| `\w+\.fit\(", section, flags=re.MULTILINE))
    assert listed == {cls.__name__ for cls in FITTABLE}
    for cls in FITTABLE:
        assert hasattr(cls, "fit")


def test_what_the_fitting_page_says_cannot_be_fitted_has_no_fit() -> None:
    for unfittable in (
        Exponential,
        Geometric,
        Die,
        truncate(Normal(mean=0.0, var=1.0), low=0.0),
        Normal(mean=0.0, var=1.0) * Gamma(shape=2.0, scale=1.0),
    ):
        assert not hasattr(unfittable, "fit")
    # A combination that comes out as a named distribution is just that class.
    assert (Normal(mean=0.0, var=1.0) + Normal(mean=1.0, var=1.0)).fit == Normal.fit


@pytest.mark.parametrize("name", ["from_moments", "from_quantiles", "fit_brackets"])
def test_the_summary_constructors_table_matches_the_classes(name: str) -> None:
    page = (Path(__file__).resolve().parent.parent / "docs" / "fitting-data.md").read_text()
    table = page.split("| Distribution | `from_moments`")[1].split("\n\n")[0]
    column = {"from_moments": 1, "from_quantiles": 2, "fit_brackets": 3}[name]
    for row in table.splitlines()[2:]:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        if cells[0] == "every other class":
            continue
        cls = {c.__name__: c for c in FITTABLE}[cells[0].strip("`")]
        assert hasattr(cls, name) == cells[column].startswith("yes")
    listed = {row.strip("|").split("|")[0].strip().strip("`") for row in table.splitlines()[2:]}
    for cls in FITTABLE:
        if cls.__name__ not in listed:
            assert not hasattr(cls, name)
