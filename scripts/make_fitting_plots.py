#!/usr/bin/env python3
"""Draw the figures on the "Fitting distributions to data" docs page.

Every curve comes from the library's fits, and every sample is a seeded draw from
it, so the output is deterministic. The page's figure of the `ks` statistic is
`ks-statistic.png`, drawn by make_theory_plots.py.

Run `just fitting-plots` to redraw them into docs/assets/fitting/.
"""

from collections.abc import Callable
from math import inf
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from make_theory_plots import (
    BINOMIAL,
    CAUCHY,
    GAMMA,
    HIGHLIGHT,
    INK,
    MUTED,
    NORMAL,
    PAPER,
    Floats,
    canvas,
    grid,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from distribution_algebra import (
    Binomial,
    Gamma,
    Lognormal,
    Mixture,
    Normal,
    Poisson,
    best_fit,
    seed,
)

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "fitting"

THOUSANDS = FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0")


def save(fig: Figure, name: str) -> None:
    """Save `fig` as `name`.png in the output folder and close it."""
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor=PAPER, metadata={"Software": None})
    plt.close(fig)


def histogram(ax: Axes, data: Floats, low: float, high: float, bins: int = 30) -> None:
    """Draw the data as a density histogram from `low` to `high`."""
    ax.hist(data, bins=bins, range=(low, high), density=True, color=MUTED, alpha=0.25, label="data")


def density_axis(ax: Axes) -> None:
    """Label `ax` as a density and hide the small numbers on its vertical scale."""
    ax.set_ylabel("density")
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)


def fitted_density() -> None:
    """A histogram of incomes with the fitted Lognormal density on top."""
    seed(1)
    data = Lognormal(mean=100_000, var=60_000**2).draw(300)
    fit = Lognormal.fit(data)
    x = grid(1, 320_000)
    fig, (ax,) = canvas()
    histogram(ax, data, 0, 320_000)
    ax.plot(x, fit.distribution.pdf(x), color=GAMMA, linewidth=2, label="fitted Lognormal")
    ax.set_xlim(0, 320_000)
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.set_xlabel("household income")
    density_axis(ax)
    ax.legend(frameon=False, fontsize=9.5)
    save(fig, "fit")


def methods() -> None:
    """Maximum likelihood and moments agree on a mild skew and part on a long tail."""
    months = np.array([14, 18, 22, 25, 31, 40], dtype=float)
    seed(2)
    skewed = Lognormal(mean=10, var=15**2).draw(200)
    fig, (left, right) = canvas(2, width=8.0, height=3.2)
    panels: list[tuple[Axes, Floats, type[Gamma] | type[Lognormal], float, str]] = [
        (left, months, Gamma, 60, "Gamma, mild skew"),
        (right, skewed, Lognormal, 30, "Lognormal, long tail"),
    ]
    for ax, data, family, high, title in panels:
        x = grid(0.01, high)
        if len(data) < 20:
            ax.plot(data, np.zeros_like(data), "|", color=INK, markersize=16, clip_on=False, label="data")
        else:
            histogram(ax, data, 0, high)
        ax.plot(x, family.fit(data).distribution.pdf(x), color=GAMMA, linewidth=2, label="maximum likelihood")
        by_moments = family.fit(data, method="moments").distribution
        ax.plot(x, by_moments.pdf(x), color=HIGHLIGHT, linewidth=2, linestyle="--", label="moments")
        ax.set_xlim(0, high)
        ax.set_ylim(0, 1.45 * max(line.get_ydata().max() for line in ax.lines[-2:]))
        ax.set_title(title, fontsize=10, color=MUTED)
        ax.set_xlabel("$x$")
        ax.legend(frameon=False, fontsize=8.5)
    density_axis(left)
    right.set_yticklabels([])
    right.tick_params(axis="y", length=0)
    save(fig, "methods")


def families() -> None:
    """Candidate families over the same data, ranked by AIC."""
    seed(3)
    data = Gamma(shape=3, scale=10).draw(200)
    fits = best_fit(data, [Lognormal, Gamma, Normal])
    styles = {Gamma: (GAMMA, "-"), Lognormal: (CAUCHY, "--"), Normal: (NORMAL, ":")}
    x = grid(0.01, 100)
    fig, (ax,) = canvas(height=3.4)
    histogram(ax, data, -10, 100, bins=33)
    for rank, fit in enumerate(fits, start=1):
        dist = fit.distribution
        parameters = 2
        aic = 2 * parameters - 2 * fit.log_likelihood
        color, style = styles[type(dist)]
        curve = grid(-10, 100) if isinstance(dist, Normal) else x
        ax.plot(
            curve,
            dist.pdf(curve),
            color=color,
            linestyle=style,
            linewidth=2,
            label=f"{rank}. {type(dist).__name__}, AIC {aic:,.0f}",
        )
    ax.set_xlim(-10, 100)
    ax.set_xlabel("$x$")
    density_axis(ax)
    ax.legend(frameon=False, fontsize=9.5)
    save(fig, "families")


def weights() -> None:
    """Weighting the middle value narrows the fit; weighting an end value moves it."""
    data = [3.0, 4.0, 5.0]
    plain = Normal.fit(data).distribution
    x = grid(1.5, 6.8)
    fig, axes = canvas(2, width=8.0, height=3.0, shared=True)
    cases = (([1, 2, 1], "4.0 counts twice"), ([1, 1, 2], "5.0 counts twice"))
    for ax, (counts, title) in zip(axes, cases, strict=True):
        weighted = Normal.fit(data, weights=counts).distribution
        ax.plot(x, plain.pdf(x), color=MUTED, linewidth=1.8, linestyle="--", label="no weights")
        ax.plot(x, weighted.pdf(x), color=HIGHLIGHT, linewidth=2, label="weighted")
        for value, count in zip(data, counts, strict=True):
            ax.plot(value, 0.02, "o", color=INK, markersize=5 * np.sqrt(count), clip_on=False)
        ax.set_title(title, fontsize=10, color=MUTED)
        ax.set_xlabel("$x$")
        ax.set_ylim(0, 0.72)
    axes[0].set_ylabel("density")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "weights")


def quantiles() -> None:
    """The Lognormal through a 10th percentile of 40,000 and a 90th of 200,000."""
    dist = Lognormal.from_quantiles(low=(0.1, 40_000), high=(0.9, 200_000))
    x = grid(1, 320_000)
    fig, (ax,) = canvas()
    ax.plot(x, dist.pdf(x), color=GAMMA, linewidth=2)
    for tail, label, offset in ((x <= 40_000, "10% below $40,000", 43_000), (x >= 200_000, "10% above $200,000", 204_000)):
        ax.fill_between(x[tail], dist.pdf(x[tail]), color=HIGHLIGHT, alpha=0.4)
        ax.text(offset, 1e-5, label.replace("$", "\\$"), color=HIGHLIGHT, fontsize=10)
    for value in (40_000, 200_000):
        ax.axvline(value, color=HIGHLIGHT, linewidth=1, linestyle=":")
    ax.set_xlim(0, 320_000)
    ax.set_ylim(0, 1.15e-5)
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.set_xlabel("household income")
    density_axis(ax)
    save(fig, "quantiles")


def brackets() -> None:
    """Counts per income bracket with the fitted density, the last bracket open-ended."""
    edges = [0, 25_000, 50_000, 100_000, 200_000, inf]
    counts = np.array([120, 180, 300, 280, 120])
    fit = Lognormal.fit_brackets(edges=edges, counts=counts)
    shown = 320_000
    bounds = np.array([*edges[:-1], shown], dtype=float)
    widths = np.diff(bounds)
    # Bar areas are the shares, so the bars and the density share one scale.
    heights = counts / counts.sum() / widths
    x = grid(1, shown)
    fig, (ax,) = canvas(height=3.4)
    bars = ax.bar(bounds[:-1], heights, width=widths, align="edge", color=MUTED, alpha=0.25, edgecolor=MUTED, label="counts")
    bars[-1].set_hatch("//")
    for left, width, count in zip(bounds[:-1], widths, counts, strict=True):
        ax.text(left + width / 2, 2e-7, f"{count}", ha="center", fontsize=9, color=INK)
    ax.plot(x, fit.distribution.pdf(x), color=GAMMA, linewidth=2, label="fitted Lognormal")
    ax.text(260_000, 2.2e-6, "\\$200,000\nor more", ha="center", fontsize=9, color=MUTED)
    ax.set_xlim(0, shown)
    ax.set_ylim(0, 1.05e-5)
    ax.set_xticks([0, 25_000, 50_000, 100_000, 200_000])
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.set_xlabel("household income")
    density_axis(ax)
    ax.legend(frameon=False, fontsize=9.5)
    save(fig, "brackets")


def clusters() -> None:
    """One Lognormal against a mixture of two on counts with two humps."""
    edges = [0, 1_000, 1_500, 2_000, 3_000, 4_000, inf]
    counts = np.array([80, 60, 120, 400, 250, 90])
    shown = 6_000
    bounds = np.array([*edges[:-1], shown], dtype=float)
    widths = np.diff(bounds)
    heights = counts / counts.sum() / widths
    x = grid(1, shown)
    fig, axes = canvas(2, width=8.0, height=3.2, shared=True)
    for ax, components, color in zip(axes, (1, 2), (MUTED, HIGHLIGHT), strict=True):
        fit = Mixture.fit_brackets(edges, counts, Lognormal, components=components)
        bars = ax.bar(bounds[:-1], heights, width=widths, align="edge", color=MUTED, alpha=0.25, edgecolor=MUTED)
        bars[-1].set_hatch("//")
        ax.plot(x, fit.distribution.pdf(x), color=INK if components == 1 else color, linewidth=2)
        title = "one component" if components == 1 else "two components"
        ax.set_title(f"{title}: ks = {fit.ks:.3f}", fontsize=10, color=MUTED)
        ax.set_xlim(0, shown)
        ax.xaxis.set_major_formatter(THOUSANDS)
        ax.set_xlabel("monthly rent")
    density_axis(axes[0])
    save(fig, "clusters")


def count_clusters() -> None:
    """One Poisson against a mixture of two on lags that form two groups."""
    lags = np.array([3, 4, 4, 5, 5, 6, 6, 7, 19, 22, 23, 25, 26, 28])
    months = np.arange(0, 36)
    shares = np.array([np.mean(lags == month) for month in months])
    fig, axes = canvas(2, width=8.0, height=3.2, shared=True)
    for ax, components, color in zip(axes, (1, 2), (INK, HIGHLIGHT), strict=True):
        fit = Mixture.fit(lags, Poisson, components=components)
        ax.bar(months, shares, width=0.8, color=MUTED, alpha=0.35, label="data")
        ax.plot(months, fit.distribution.pdf(months), "o-", color=color, markersize=4, linewidth=1.4)
        title = "one component" if components == 1 else "two components"
        ax.set_title(f"{title}: ks = {fit.ks:.3f}", fontsize=10, color=MUTED)
        ax.set_xlim(-1, 36)
        ax.set_xlabel("months from permit to completion")
    axes[0].set_ylabel("probability")
    save(fig, "count-clusters")


def tries() -> None:
    """The likelihood of the number of tries: a clear peak, and a nearly flat one."""
    defects = np.array([12, 14, 15, 13, 16, 11, 14, 15, 12, 13, 14, 16])
    rare = np.array([1, 3, 2, 6, 2, 4, 3, 1, 5, 3, 2, 4])
    fig, axes = canvas(2, width=8.0, height=3.2, shared=False)
    cases = ((axes[0], defects, "counts near the number of tries"), (axes[1], rare, "rare successes"))
    for ax, data, title in cases:
        best = int(Binomial.fit(data).distribution.n)
        candidates = np.arange(int(data.max()), 61)
        log_likelihood = np.array(
            [np.sum(np.log(Binomial(n=int(n), p=float(data.mean() / n)).pdf(data))) for n in candidates]
        )
        relative = np.exp(log_likelihood - log_likelihood.max())
        ax.plot(candidates, relative, color=BINOMIAL, linewidth=2)
        ax.axvline(best, color=HIGHLIGHT, linewidth=1.4, linestyle="--")
        ax.text(best + 1.5, 1.05, f"best $n = {best}$", color=HIGHLIGHT, fontsize=10)
        ax.set_title(title, fontsize=10, color=MUTED)
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 1.18)
        ax.set_xlabel("number of tries $n$")
    axes[0].set_ylabel("likelihood relative to the best")
    save(fig, "tries")


PLOTS: dict[str, Callable[[], None]] = {
    "fit": fitted_density,
    "methods": methods,
    "families": families,
    "weights": weights,
    "quantiles": quantiles,
    "brackets": brackets,
    "clusters": clusters,
    "count-clusters": count_clusters,
    "tries": tries,
}

if __name__ == "__main__":
    for make in PLOTS.values():
        make()
