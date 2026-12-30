"""Smoke tests for distribution_algebra.plotting, rendered off-screen with Agg."""

from collections.abc import Iterator
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Rectangle

from distribution_algebra import plotting
from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.cauchy import Cauchy
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import Config, config_context
from distribution_algebra.distribution import VectorizedDistribution
from distribution_algebra.exponential import Exponential
from distribution_algebra.gamma import Gamma
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from distribution_algebra.truncation import Truncated, truncate
from distribution_algebra.uniform import Uniform

# Render off-screen so the tests run without a display.
matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")


@pytest.mark.parametrize(
    "dist",
    [
        Normal(mean=0.0, var=1.0),
        Lognormal(mean=2.0, var=1.0),
        Beta(alpha=2.0, beta=3.0),
        Beta4(alpha=2.0, beta=3.0, minimum=-1.0, maximum=2.0),
        Gamma(shape=2.0, scale=1.5),
        Exponential(rate=0.5),
        ChiSquared(df=3.0),
        Uniform(low=-1.0, high=3.0),
        Cauchy(loc=1.0, scale=2.0),
        Poisson(lam=4.0),
        Binomial(n=10, p=0.4),
        truncate(Normal(mean=0.0, var=1.0), low=-1.0, high=2.0),
        truncate(Poisson(lam=3.0), low=1),
    ],
    ids=lambda d: (
        f"Truncated {type(d.base).__name__}" if isinstance(d, Truncated) else type(d).__name__
    ),
)
def test_plot_univariate_draws_pdf_and_histogram(dist: Any) -> None:
    _, ax = plt.subplots()
    lines = plotting.plot(dist, ax=ax)
    assert len(lines) == 1
    xs, ys = lines[0].get_data()
    assert len(xs) > 0
    assert np.all(np.isfinite(ys))
    assert np.all(np.asarray(ys) >= 0)
    # The sample histogram (continuous) or bar chart (discrete) is drawn too.
    assert len(ax.patches) > 0


@pytest.mark.parametrize(
    "dist",
    [Normal(mean=0.0, var=1.0), Cauchy(loc=1.0, scale=2.0), Normal(mean=100.0, var=1.0)],
    ids=["Normal", "Cauchy", "Normal outside the plotting window"],
)
@config_context(sample_size=100_000, rng=0)
def test_histogram_of_a_named_distribution_matches_its_density(dist: Any) -> None:
    # A Cauchy sample reaches far enough out to squeeze 100 bins into one spike, so
    # only the middle of the distribution is binned, on the scale of the density.
    _, ax = plt.subplots()
    plotting.plot(dist, ax=ax)
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    assert len(bars) == 100
    low, high = bars[0].get_x(), bars[-1].get_x() + bars[-1].get_width()
    assert float(dist.quantile(0.001)) <= low < high <= float(dist.quantile(0.999))
    area = sum(bar.get_height() * bar.get_width() for bar in bars)
    assert area == pytest.approx(float(dist.cdf(high) - dist.cdf(low)), abs=0.01)


def test_plot_uses_current_axes_by_default() -> None:
    _, ax = plt.subplots()
    plotting.plot(Normal(mean=0.0, var=1.0))
    assert len(ax.lines) == 1


def test_plot_vectorized_continuous() -> None:
    _, ax = plt.subplots()
    vdist = VectorizedDistribution(sample=Config.rng.normal(size=1_000), is_continuous=True)
    plotting.plot(vdist, ax=ax)
    assert len(ax.patches) == 100  # One patch per histogram bin.


def test_plot_vectorized_discrete() -> None:
    _, ax = plt.subplots()
    vdist = VectorizedDistribution(sample=np.array([1, 1, 2, 3, 3, 3]), is_continuous=False)
    plotting.plot(vdist, ax=ax)
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    heights = sorted(bar.get_height() for bar in bars)
    assert heights == pytest.approx([1 / 6, 2 / 6, 3 / 6])


def test_plot_unsupported_type_raises() -> None:
    with pytest.raises(NotImplementedError):
        plotting.plot(1.0)


def test_plot_all_distributions() -> None:
    fig = plotting.plot_all_distributions()
    assert len(fig.axes) == 6
    assert all(ax.lines for ax in fig.axes)


def test_plot_fit_of_a_continuous_sample_draws_histogram_and_pdf() -> None:
    fit = Normal.fit(Normal(mean=0.0, var=1.0).draw(500, np.random.default_rng(0)))
    _, ax = plt.subplots()
    (line,) = plotting.plot(fit, ax=ax)
    assert fit.sample is not None
    assert len(ax.patches) == 100
    assert line.get_xdata()[0] == fit.sample.min()
    assert np.allclose(line.get_ydata(), fit.distribution.pdf(line.get_xdata()))


def test_the_histogram_of_a_fitted_sample_is_on_the_density_scale() -> None:
    data = Normal(mean=50.0, var=400.0).draw(500, np.random.default_rng(1))
    weights = np.random.default_rng(2).integers(1, 4, size=500)
    for fit in (Normal.fit(data), Normal.fit(data, weights=weights)):
        _, ax = plt.subplots()
        plotting.plot(fit, ax=ax)
        area = sum(bar.get_height() * bar.get_width() for bar in ax.containers[0])
        assert area == pytest.approx(1.0)


def test_plot_fit_of_counts_draws_bars_and_pmf_points() -> None:
    fit = Poisson.fit([1, 2, 2, 3, 3, 3, 6])
    _, ax = plt.subplots()
    (points,) = plotting.plot(fit, ax=ax)
    assert len(ax.patches) == 4
    assert list(points.get_xdata()) == [1, 2, 3, 6]
    assert np.allclose(points.get_ydata(), fit.distribution.pdf(np.array([1, 2, 3, 6])))


def test_plot_fit_of_brackets_draws_a_bar_per_finite_bracket() -> None:
    fit = Lognormal.fit_brackets([0, 25, 50, 100, np.inf], [20, 30, 35, 15])
    _, ax = plt.subplots()
    (line,) = plotting.plot(fit, ax=ax)
    assert len(ax.patches) == 3
    assert line.get_xdata()[-1] == 100
