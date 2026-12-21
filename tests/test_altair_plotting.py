"""Smoke tests for distribution_algebra.altair_plotting."""

import json
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pytest

from distribution_algebra import altair_plotting
from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.cauchy import Cauchy
from distribution_algebra.config import Config, config_context
from distribution_algebra.distribution import VectorizedDistribution, point_mass
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson


def layer_values(chart: alt.LayerChart) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Return the data rows of the sample layer and of the pdf/pmf layer."""
    sample_layer, pdf_layer = chart.to_dict()["layer"]
    return sample_layer["data"]["values"], pdf_layer["data"]["values"]


@pytest.mark.parametrize(
    "dist",
    [
        Normal(mean=0.0, var=1.0),
        Lognormal(mean=2.0, var=1.0),
        Beta(alpha=2.0, beta=3.0),
        Beta4(alpha=2.0, beta=3.0, minimum=-1.0, maximum=2.0),
        Cauchy(loc=1.0, scale=2.0),
    ],
    ids=lambda d: type(d).__name__,
)
def test_plot_continuous_draws_histogram_and_pdf_line(dist: Any) -> None:
    chart = altair_plotting.plot(dist)
    assert isinstance(chart, alt.LayerChart)
    spec = chart.to_dict()
    assert [layer["mark"]["type"] for layer in spec["layer"]] == ["bar", "line"]
    assert spec["title"] == str(dist)
    histogram, pdf = layer_values(chart)
    assert len(histogram) == altair_plotting.BINS
    ys = np.array([row["pdf"] for row in pdf])
    assert len(ys) > 0
    assert np.all(np.isfinite(ys))
    assert np.all(ys >= 0)
    # The spec must be valid JSON: no inf or nan.
    json.dumps(spec, allow_nan=False)


@pytest.mark.parametrize(
    "dist",
    [Normal(mean=0.0, var=1.0), Cauchy(loc=1.0, scale=2.0), Normal(mean=100.0, var=1.0)],
    ids=["Normal", "Cauchy", "Normal outside the plotting window"],
)
@config_context(sample_size=100_000, rng=0)
def test_histogram_of_a_named_distribution_matches_its_density(dist: Any) -> None:
    # A Cauchy sample reaches far enough out to squeeze the bins into one spike, so
    # only the middle of the distribution is binned, on the scale of the density.
    histogram, _ = layer_values(altair_plotting.plot(dist))
    assert len(histogram) == altair_plotting.BINS
    low, high = histogram[0]["bin_start"], histogram[-1]["bin_end"]
    assert float(dist.quantile(0.001)) <= low < high <= float(dist.quantile(0.999))
    area = sum(row["density"] * (row["bin_end"] - row["bin_start"]) for row in histogram)
    assert area == pytest.approx(float(dist.cdf(high) - dist.cdf(low)), abs=0.01)


@pytest.mark.parametrize(
    "dist", [Poisson(lam=4.0), Binomial(n=10, p=0.4)], ids=lambda d: type(d).__name__
)
def test_plot_discrete_draws_bars_and_pmf_points(dist: Any) -> None:
    chart = altair_plotting.plot(dist)
    spec = chart.to_dict()
    assert [layer["mark"]["type"] for layer in spec["layer"]] == ["bar", "point"]
    bars, pmf = layer_values(chart)
    assert sum(row["frequency"] for row in bars) == pytest.approx(1.0)
    xs = [row["x"] for row in pmf]
    assert xs == [float(x) for x in range(int(xs[0]), int(xs[-1]) + 1)]
    assert all(row["pmf"] >= 0 for row in pmf)


def test_plot_binomial_pmf_covers_whole_support() -> None:
    _, pmf = layer_values(altair_plotting.plot(Binomial(n=10, p=0.4)))
    assert [row["x"] for row in pmf] == [float(k) for k in range(11)]


def test_plot_vectorized_continuous() -> None:
    vdist = VectorizedDistribution(sample=Config.rng.normal(size=1_000), is_continuous=True)
    chart = altair_plotting.plot(vdist)
    assert isinstance(chart, alt.Chart)
    spec = chart.to_dict()
    # Bars must span from zero up to the density, not be drawn as ticks at it.
    assert spec["encoding"]["y2"] == {"datum": 0}
    rows = spec["data"]["values"]
    assert len(rows) == altair_plotting.BINS
    widths = np.array([row["bin_end"] - row["bin_start"] for row in rows])
    assert sum(row["density"] for row in rows) * widths[0] == pytest.approx(1.0)


def test_plot_vectorized_discrete() -> None:
    vdist = VectorizedDistribution(sample=np.array([1, 1, 2, 3, 3, 3]), is_continuous=False)
    rows = altair_plotting.plot(vdist).to_dict()["data"]["values"]
    assert rows == [
        {"x": 1.0, "frequency": pytest.approx(2 / 6)},
        {"x": 2.0, "frequency": pytest.approx(1 / 6)},
        {"x": 3.0, "frequency": pytest.approx(3 / 6)},
    ]


def test_plot_point_mass_is_a_single_bar() -> None:
    spec = altair_plotting.plot(point_mass(0)).to_dict()
    assert spec["mark"]["type"] == "bar"
    assert spec["data"]["values"] == [{"x": 0.0, "frequency": 1.0}]


def test_plot_passes_title_and_properties() -> None:
    spec = altair_plotting.plot(Normal(mean=0.0, var=1.0), title="N", width=123).to_dict()
    assert spec["title"] == "N"
    assert spec["width"] == 123


def test_plot_unsupported_type_raises() -> None:
    with pytest.raises(NotImplementedError):
        altair_plotting.plot(1.0)


def test_plot_all_distributions(tmp_path: Path) -> None:
    chart = altair_plotting.plot_all_distributions()
    spec = chart.to_dict()
    assert [len(row["hconcat"]) for row in spec["vconcat"]] == [3, 3]
    out = tmp_path / "chart.html"
    chart.save(out)
    assert "vega" in out.read_text()


def test_plot_fit_of_a_continuous_sample_layers_histogram_and_pdf_line() -> None:
    fit = Normal.fit(Normal(mean=0.0, var=1.0).draw(500, np.random.default_rng(0)))
    chart = altair_plotting.plot(fit)
    spec = chart.to_dict()
    assert [layer["mark"]["type"] for layer in spec["layer"]] == ["bar", "line"]
    assert spec["title"] == str(fit.distribution)
    histogram, pdf = layer_values(chart)
    assert len(histogram) == altair_plotting.BINS
    assert len(pdf) == 1_000


def test_plot_fit_of_counts_layers_bars_and_pmf_points() -> None:
    fit = Poisson.fit([1, 2, 2, 3, 3, 3, 6])
    chart = altair_plotting.plot(fit, title="Permits")
    spec = chart.to_dict()
    assert [layer["mark"]["type"] for layer in spec["layer"]] == ["bar", "point"]
    assert spec["title"] == "Permits"
    frequencies, pmf = layer_values(chart)
    assert [row["x"] for row in frequencies] == [1, 2, 3, 6]
    assert [row["x"] for row in pmf] == [1, 2, 3, 4, 5, 6]


def test_plot_fit_of_brackets_layers_a_bar_per_finite_bracket() -> None:
    fit = Lognormal.fit_brackets([0, 25, 50, 100, np.inf], [20, 30, 35, 15])
    bars, pdf = layer_values(altair_plotting.plot(fit))
    assert len(bars) == 3
    assert pdf[-1]["x"] == 100
