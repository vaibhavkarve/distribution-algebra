#!/usr/bin/env python3
"""Plot distributions with [Vega-Altair](https://altair-viz.github.io/).

This is an alternative to `distribution_algebra.plotting`, which uses
matplotlib. Both backends are optional extras; install the one you use:

```sh
pip install "distribution-algebra[altair]"
```

`plot` returns an Altair chart instead of drawing on an axis. Display it in a
notebook, call `.save("chart.html")` on it, or combine charts with Altair's
`+`, `|` and `&` operators.

```python
from distribution_algebra import Normal, Poisson
from distribution_algebra.altair_plotting import plot

plot(Normal(mean=0, var=1)) | plot(Poisson(lam=4))
```

Continuous distributions are drawn as a density histogram of their sample,
with the probability density function on top for named distributions.
Discrete distributions (including point masses such as `Normal(...) * 0`) are
drawn as bars of relative frequency, with the probability mass function as
points on top for named distributions.

Samples are binned with numpy before they reach Altair, so a chart holds a
few hundred rows rather than the full sample and stays under Altair's default
row limit.
"""

from collections import Counter
from functools import singledispatch
from typing import Any

import numpy as np

try:
    import altair as alt
except ModuleNotFoundError as err:  # pragma: no cover
    raise ModuleNotFoundError(
        "distribution_algebra.altair_plotting needs altair, which is an optional "
        'dependency. Install it with `pip install "distribution-algebra[altair]"`.'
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

BINS: int = 100
"""Number of histogram bins used for continuous samples."""

SAMPLE_COLOR: str = "#4c78a8"
PDF_COLOR: str = "#e45756"


def _rows(**columns: NDArray[Any]) -> list[dict[str, float]]:
    """Turn equal-length arrays into a list of records for `alt.Data`."""
    names = list(columns)
    return [
        dict(zip(names, map(float, values), strict=True))
        for values in zip(*columns.values(), strict=True)
    ]


@singledispatch
def plot(*_: Any, title: str | None = None, **kwargs: Any) -> Any:
    """Return an Altair chart of a distribution.

    Params:
       title: optional chart title.
       **kwargs: passed to `alt.Chart.properties`, for example `width=400`.

    Raises:
       NotImplementedError: if the argument is not a distribution.
    """
    raise NotImplementedError


@plot.register(VectorizedDistribution)
def plot_vectorized_distribution(
    vdist: VectorizedDistribution[T_in], title: str | None = None, **kwargs: Any
) -> alt.Chart:
    """Histogram (continuous) or relative-frequency bars (discrete) of the sample."""
    properties: dict[str, Any] = {"title": title, **kwargs} if title else kwargs

    if not vdist.is_continuous:
        sample_counter: Counter[Any] = Counter(vdist.sample.tolist())
        x = np.array(sorted(sample_counter), dtype=np.float64)
        frequency = np.array([sample_counter[v] for v in sorted(sample_counter)]) / len(
            vdist.sample
        )
        data = alt.Data(values=_rows(x=x, frequency=frequency))
        return (
            alt.Chart(data, mark=alt.MarkDef("bar", opacity=0.5, color=SAMPLE_COLOR, size=8))
            .encode(
                x=alt.X("x:Q", title="x"),
                y=alt.Y("frequency:Q", title="probability"),
                tooltip=["x:Q", "frequency:Q"],
            )
            .properties(**properties)
        )

    density, edges = np.histogram(vdist.sample, bins=BINS, density=True)
    return _histogram_chart(density, edges, properties)


def _histogram_chart(
    density: NDArray[np.float64], edges: NDArray[np.float64], properties: dict[str, Any]
) -> alt.Chart:
    """Return a bar chart of a density histogram, given its bar heights and bin edges."""
    data = alt.Data(values=_rows(bin_start=edges[:-1], bin_end=edges[1:], density=density))
    return (
        alt.Chart(data, mark=alt.MarkDef("bar", opacity=0.5, color=SAMPLE_COLOR, binSpacing=0))
        .encode(
            x=alt.X("bin_start:Q", title="x"),
            x2="bin_end:Q",
            y=alt.Y("density:Q", title="density"),
            # With both x and x2 set, Vega-Lite draws a bar as a thin tick at y
            # unless y2 is given too, so anchor each bar at zero.
            y2=alt.datum(0),
            tooltip=["bin_start:Q", "bin_end:Q", "density:Q"],
        )
        .properties(**properties)
    )


@plot.register(UnivariateDistribution)
def plot_univariate_distribution(
    udist: UnivariateDistribution[Any], title: str | None = None, **kwargs: Any
) -> alt.LayerChart:
    """Sample histogram or bars, layered with the pdf line or pmf points."""
    sample_chart = (
        _histogram_chart(*udist._central_histogram(BINS), {})
        if udist.is_continuous
        else plot_vectorized_distribution(udist.to_vectorized())
    )
    lower = float(max(udist.support[0], Config.support_min))
    upper = float(min(udist.support[1], Config.support_max))

    if udist.is_continuous:
        linspace: NDArray[np.float64] = np.linspace(lower, upper, num=1_000)
        # Vega-Lite JSON cannot hold inf or nan, so drop such points (e.g. a pdf
        # that diverges at the edge of its support) instead of warning about them.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pdf = udist.pdf(linspace)
        finite = np.isfinite(pdf)
        data = alt.Data(values=_rows(x=linspace[finite], pdf=pdf[finite]))
        pdf_chart = alt.Chart(data, mark=alt.MarkDef("line", color=PDF_COLOR)).encode(
            x="x:Q", y=alt.Y("pdf:Q", title="density"), tooltip=["x:Q", "pdf:Q"]
        )
    else:
        # `arange` excludes `stop`, so add 1 to include the support's maximum.
        arange: NDArray[np.int_] = np.arange(int(lower), int(upper) + 1)
        data = alt.Data(values=_rows(x=arange, pmf=udist.pdf(arange)))
        pdf_chart = alt.Chart(
            data, mark=alt.MarkDef("point", color=PDF_COLOR, filled=True, size=40)
        ).encode(x="x:Q", y=alt.Y("pmf:Q", title="probability"), tooltip=["x:Q", "pmf:Q"])

    properties: dict[str, Any] = {"title": title or str(udist), **kwargs}
    return alt.LayerChart(layer=[sample_chart, pdf_chart], **properties)


@plot.register(Fit)
def plot_fit(fit: Fit[Any], title: str | None = None, **kwargs: Any) -> alt.LayerChart:
    """Return a chart of a fit: its data, layered with the fitted pdf line or pmf points.

    Raw observations are drawn as a weighted density histogram (continuous) or bars
    of relative frequency (discrete). Bracketed counts are drawn as bars of density,
    one per bracket with finite edges.
    """
    dist = fit.distribution
    if fit.edges is not None and fit.counts is not None:
        finite = np.isfinite(fit.edges[:-1]) & np.isfinite(fit.edges[1:])
        density = fit.counts[finite] / fit.counts.sum() / np.diff(fit.edges)[finite]
        data_chart = _histogram_chart(density, fit.edges[np.isfinite(fit.edges)], {})
        lower, upper = (float(v) for v in fit.edges[np.isfinite(fit.edges)][[0, -1]])
    elif dist.is_continuous:
        assert fit.sample is not None
        density, edges = np.histogram(fit.sample, bins=BINS, weights=fit.weights, density=True)
        data_chart = _histogram_chart(density, edges, {})
        lower, upper = float(fit.sample.min()), float(fit.sample.max())
    else:
        assert fit.sample is not None
        values, inverse = np.unique(fit.sample, return_inverse=True)
        frequency = np.bincount(inverse.ravel(), weights=fit.weights)
        data = alt.Data(values=_rows(x=values, frequency=frequency))
        data_chart = alt.Chart(
            data, mark=alt.MarkDef("bar", opacity=0.5, color=SAMPLE_COLOR, size=8)
        ).encode(
            x=alt.X("x:Q", title="x"),
            y=alt.Y("frequency:Q", title="probability"),
            tooltip=["x:Q", "frequency:Q"],
        )
        lower, upper = float(values.min()), float(values.max())

    if dist.is_continuous:
        grid: NDArray[np.float64] = np.linspace(lower, upper, num=1_000)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pdf = dist.pdf(grid)
        finite_pdf = np.isfinite(pdf)
        data = alt.Data(values=_rows(x=grid[finite_pdf], pdf=pdf[finite_pdf]))
        fit_chart = alt.Chart(data, mark=alt.MarkDef("line", color=PDF_COLOR)).encode(
            x="x:Q", y=alt.Y("pdf:Q", title="density"), tooltip=["x:Q", "pdf:Q"]
        )
    else:
        points = np.arange(int(lower), int(upper) + 1)
        data = alt.Data(values=_rows(x=points, pmf=dist.pdf(points)))
        fit_chart = alt.Chart(
            data, mark=alt.MarkDef("point", color=PDF_COLOR, filled=True, size=40)
        ).encode(x="x:Q", y=alt.Y("pmf:Q", title="probability"), tooltip=["x:Q", "pmf:Q"])

    properties: dict[str, Any] = {"title": title or str(dist), **kwargs}
    return alt.LayerChart(layer=[data_chart, fit_chart], **properties)


def plot_all_distributions() -> alt.VConcatChart:
    """Return a grid of charts, one for each named distribution."""
    distributions: list[UnivariateDistribution[Any]] = [
        Normal(mean=1.0, var=4.0),  # pyright: ignore
        Lognormal(mean=10, var=10.0),  # pyright: ignore
        Beta(alpha=9, beta=3),  # pyright: ignore
        Poisson(lam=4),  # pyright: ignore
        Beta4(alpha=9, beta=3, minimum=5, maximum=8),  # pyright: ignore
        Binomial(n=16, p=0.5),  # pyright: ignore
    ]
    charts = [
        plot(dist, title=type(dist).__name__, width=260, height=180) for dist in distributions
    ]
    return alt.vconcat(alt.hconcat(*charts[:3]), alt.hconcat(*charts[3:])).properties(
        title="Plotting various univariate random distributions"
    )


if __name__ == "__main__":
    plot_all_distributions().save("distributions.html")
    print("Wrote distributions.html")
