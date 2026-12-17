#!/usr/bin/env python3
"""Plot distributions with [matplotlib](https://matplotlib.org/).

matplotlib is an optional dependency. Install it with the `plot` extra:

```sh
pip install "distribution-algebra[plot]"
```

`plot` draws on a matplotlib axis (`ax=`, or the current one) and returns the
artists it drew, so you can style or label them afterwards.

```python
import matplotlib.pyplot as plt

from distribution_algebra import Normal, Poisson
from distribution_algebra.plotting import plot

plot(Normal(mean=0, var=1))
plot(Poisson(lam=4))
plt.show()
```

Continuous distributions are drawn as a density histogram of their sample,
with the probability density function on top for named distributions.
Discrete distributions are drawn as bars of relative frequency, with the
probability mass function as points on top for named distributions.

For an alternative backend that returns Vega-Altair charts, see
`distribution_algebra.altair_plotting`.
"""

from collections import Counter as counter
from functools import singledispatch
from textwrap import wrap
from typing import Any, cast

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
except ModuleNotFoundError as err:  # pragma: no cover
    raise ModuleNotFoundError(
        "distribution_algebra.plotting needs matplotlib, which is an optional "
        "dependency. Install it with `pip install \"distribution-algebra[plot]\"`."
    ) from err
from numpy.typing import NDArray

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.config import Config
from distribution_algebra.distribution import T_in, UnivariateDistribution, VectorizedDistribution
from distribution_algebra.fitting import Fit
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson


@singledispatch
def plot(*_: Any, ax: None | plt.Axes = None, **kwargs: Any) -> Any:  #type: ignore[name-defined]
    """Plot a distribution on a matplotlib axis.

    Dispatches on the type of the distribution: see
    `plot_univariate_distribution` and `plot_vectorized_distribution`.

    Args:
        ax: The axis to draw on. Defaults to the current axis.
        **kwargs: Passed on to matplotlib's `hist` or `bar`, for example
            `label` or `color`.

    Raises:
        NotImplementedError: If the argument is not a distribution.
    """
    raise NotImplementedError


@plot.register(UnivariateDistribution)
def plot_univariate_distribution(
    udist: UnivariateDistribution[T_in],
    ax: None | plt.Axes = None,
    **kwargs: Any,
) -> list[Line2D]:
    """Plot a named distribution: a sample histogram plus its exact pdf or pmf.

    Args:
        udist: The distribution to plot.
        ax: The axis to draw on. Defaults to the current axis.
        **kwargs: Passed on to the histogram or bars of the sample.

    Returns:
        The line (continuous) or points (discrete) of the pdf or pmf.
    """
    ax = ax or plt.gca()
    if not udist.is_continuous:
        plot_vectorized_distribution(udist.to_vectorized(), ax=ax, **kwargs)
        arange: NDArray[np.float64] = np.arange(
            start=max(udist.support[0], Config.support_min),  # type: ignore[type-var]
            # `arange` excludes `stop`, so add 1 to include the support's maximum.
            stop=min(udist.support[1], Config.support_max) + 1,  # type: ignore[type-var, operator]
        )  # type: ignore[type-var]
        return ax.plot(arange, udist.pdf(arange), "o", color="r")  # type: ignore
    density, edges = udist._central_histogram(bins=100)
    ax.hist(edges[:-1], bins=edges.tolist(), weights=density, alpha=0.25, **kwargs)
    linspace: NDArray[np.float64] = np.linspace(  # type: ignore[call-overload]
        start=max(udist.support[0], Config.support_min),  # type: ignore[type-var]
        stop=min(udist.support[1], Config.support_max),  # type: ignore[type-var]
        num=Config.sample_size,
    )
    return ax.plot(linspace, udist.pdf(linspace), color="r")  # type: ignore


@plot.register(Fit)
def plot_fit(fit: Fit[Any], ax: None | plt.Axes = None, **kwargs: Any) -> list[Line2D]:
    """Plot a fit: the data it was fitted to, with the fitted pdf or pmf on top.

    Raw observations are drawn as a weighted density histogram (continuous) or bars
    of relative frequency (discrete). Bracketed counts are drawn as bars of density,
    one per bracket with finite edges.

    Args:
        fit: The fit to plot.
        ax: The axis to draw on. Defaults to the current axis.
        **kwargs: Passed on to the histogram or bars of the data.

    Returns:
        The line (continuous) or points (discrete) of the fitted pdf or pmf.
    """
    ax = ax or plt.gca()
    dist = fit.distribution
    if fit.edges is not None and fit.counts is not None:
        finite = np.isfinite(fit.edges[:-1]) & np.isfinite(fit.edges[1:])
        widths = np.diff(fit.edges)[finite]
        density = fit.counts[finite] / fit.counts.sum() / widths
        ax.bar(fit.edges[:-1][finite], density, width=widths, align="edge", alpha=0.25, **kwargs)
        edges = fit.edges[np.isfinite(fit.edges)]
        grid = np.linspace(edges.min(), edges.max(), num=Config.sample_size)
        return ax.plot(grid, dist.pdf(grid), color="r")
    assert fit.sample is not None
    if not dist.is_continuous:
        values, inverse = np.unique(fit.sample, return_inverse=True)
        heights = np.bincount(inverse.ravel(), weights=fit.weights)
        ax.bar(values, heights, alpha=0.25, align="center", width=0.2, **kwargs)
        return ax.plot(values, dist.pdf(values), "o", color="r")
    ax.hist(fit.sample, bins=100, weights=fit.weights, density=True, alpha=0.25, **kwargs)
    grid = np.linspace(fit.sample.min(), fit.sample.max(), num=Config.sample_size)
    return ax.plot(grid, dist.pdf(grid), color="r")


@plot.register(VectorizedDistribution)
def plot_vectorized_distribution(
    vdist: VectorizedDistribution[T_in],
    ax: None | plt.Axes = None,
    **kwargs: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Polygon]]:
    """Plot a sample-based distribution as a histogram or bar chart.

    Continuous samples become a 100-bin density histogram. Discrete samples
    become bars of relative frequency.

    Args:
        vdist: The distribution to plot.
        ax: The axis to draw on. Defaults to the current axis.
        **kwargs: Passed on to matplotlib's `hist` or `bar`.

    Returns:
        What matplotlib's `hist` or `bar` returned.
    """
    ax = ax or plt.gca()
    assert ax is not None

    if not vdist.is_continuous:
        sample_counter: counter[T_in] = counter(vdist.sample)
        x: NDArray[np.float64] = np.array(list(sample_counter.keys()), dtype=np.float64)
        heights: NDArray[np.float64] = np.array(
            list(sample_counter.values()), dtype=np.float64
        ) / len(vdist.sample)
        return ax.bar(x, heights, alpha=0.25, align="center", width=0.2, **kwargs)

    return cast(
        tuple[NDArray[np.float64], NDArray[np.float64], list[Polygon]],
        ax.hist(
            vdist.sample,
            bins=100,
            alpha=0.25,
            density=True,
            align="left",
            **kwargs,
        ),
    )


def plot_all_distributions() -> Figure:
    """Return a gallery of every named distribution, one per subplot.

    Run `python -m distribution_algebra.plotting` to see it.
    """
    plt.xkcd()
    axes: tuple[tuple[plt.Axes, ...], ...]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))  # type: ignore[assignment]

    # Normal distributions.
    ax: plt.Axes = axes[0][0]
    a: Normal = Normal(mean=-5.0, var=9.0)
    b: Normal = Normal(mean=1.0, var=4.0)
    plot(a, ax=ax, label=f"{a}")
    b_plot = plot(b, ax=ax, label=f"{b}")
    b_plot[0].set_label("Prob. density func.")
    ax.legend()

    # Lognormal distributions.
    ax = axes[0][1]
    l1: Lognormal = Lognormal(mean=10, var=10.0)
    l1_plot = plot(l1, ax=ax, label=f"{l1}")
    l1_plot[0].set_label("Prob. density func.")
    ax.legend()

    # Beta distributions.
    ax = axes[0][2]
    b1: Beta = Beta(alpha=1, beta=1)
    b2: Beta = Beta(alpha=9, beta=3)
    plot(b1, ax=ax, label=f"{b1}")
    b2_plot = plot(b2, ax=ax, label=f"{b2}")
    b2_plot[0].set_label("Prob. density func.")
    ax.legend()

    # Poisson distributions.
    ax = axes[1][0]
    ax.set_xticks(range(20))
    p1: Poisson = Poisson(lam=4)
    p1_plot = plot(p1, ax=ax, label=f"{p1}")
    p1_plot[0].set_label("Prob. mass func.")
    ax.legend()

    # Beta4 distributions.
    ax = axes[1][1]
    b41: Beta4 = Beta4(alpha=9, beta=3, minimum=5, maximum=8)
    b41_plot = plot(b41, ax=ax, label="\n".join(wrap(f"{b41}", width=30)))
    b41_plot[0].set_label("Prob. density func.")
    ax.legend()

    # Binomial distributions.
    ax = axes[1][2]
    binom: Binomial = Binomial(n=16, p=0.5)
    binom_plot = plot(binom, ax=ax, label=f"{binom}")
    binom_plot[0].set_label("Prob. mass func.")
    ax.legend()

    plt.tight_layout(rect=(0, 0.03, 1, 0.95))
    plt.suptitle("Plotting various univariate random distributions")
    return fig


if __name__ == "__main__":
    plot_all_distributions()
    plt.show()
