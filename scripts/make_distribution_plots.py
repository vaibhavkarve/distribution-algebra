#!/usr/bin/env python3
"""Draw the plots on the "Which distribution?" docs page.

Each plot is made with the library's own matplotlib backend
(`distribution_algebra.plotting.plot`): a histogram of a sample, with the exact
pdf or pmf on top. Each distribution gets its brand family color, and its
parameter settings are told apart by line style. The output is deterministic:
the sample is seeded and the PNG metadata carries no version or date.

Run `just distribution-plots` to redraw them into docs/assets/distributions/.
"""

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from distribution_algebra import (
    Beta,
    Beta4,
    Binomial,
    Cauchy,
    ChiSquared,
    Die,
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
    Weibull,
    config_context,
    seed,
)
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.plotting import plot

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "distributions"

# Colors match scripts/make_brand_assets.py.
INK = "#1d2433"
PAPER = "#fbfaf6"
MUTED = "#5b6170"
HAIRLINE = "#e4e1d8"
NORMAL = "#009e73"
LOGNORMAL = "#d55e00"
BINOMIAL = "#0072b2"
BETA = "#b07a00"
POISSON = "#b04e8d"
GAMMA = "#2c7fb8"
INVGAMMA = "#3f7f2f"
EXPON = "#007a7a"
CHI2 = "#b2182b"
UNIFORM = "#857f00"
CAUCHY = "#6a3d9a"
LAPLACE = "#a3323d"
HYPERGEOMETRIC = "#2e7d32"
STUDENT = "#4a7a96"
NEGBIN = "#8c564b"
CATEGORICAL = "#3a4a8a"
WEIBULL = "#7b3f00"
PARETO = "#9d4edd"

STYLES = ["-", "--", ":"]
MARKERS = ["o", "s", "^"]

plt.rcParams.update(
    {
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def draw(
    name: str,
    color: str,
    dists: list[tuple[str, UnivariateDistribution]],
    xlim: tuple[float, float],
    discrete: bool = False,
    ymax: float | None = None,
    legend_loc: str = "best",
) -> None:
    """Plot each (label, distribution) pair on one axis and save it as `name`.png."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=150)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.grid(axis="y", color=HAIRLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for i, (label, dist) in enumerate(dists):
        seed(i)
        if discrete:
            lines = plot(dist, ax=ax, color=color)
            for line in lines:
                line.set(
                    color=color,
                    marker=MARKERS[i],
                    markersize=4.5,
                    linestyle=STYLES[i],
                    linewidth=1.2,
                    label=label,
                )
        else:
            lines = plot(dist, ax=ax, color=color)
            for line in lines:
                line.set(color=color, linestyle=STYLES[i], linewidth=2.0, label=label)
    ax.set_xlim(*xlim)
    # Headroom above the tallest curve keeps the legend clear of the plot.
    ax.set_ylim(0, ymax or ax.get_ylim()[1] * 1.3)
    ax.legend(frameon=False, fontsize=9, loc=legend_loc)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor=PAPER, metadata={"Software": None})
    plt.close(fig)


def draw_cauchy() -> None:
    """Plot two Cauchys, binned only over the visible range: their tails reach far out."""
    with config_context(support_min=-8, support_max=8):
        draw(
            "cauchy",
            CAUCHY,
            [
                (r"$\mathrm{Cauchy}(0, 1)$", Cauchy(loc=0, scale=1)),
                (r"$\mathrm{Cauchy}(2, 0.5)$", Cauchy(loc=2, scale=0.5)),
            ],
            xlim=(-8, 8),
        )


PLOTS: dict[str, Callable[[], None]] = {
    "normal": lambda: draw(
        "normal",
        NORMAL,
        [
            (r"$\mathrm{Normal}(0, 1)$", Normal(mean=0, var=1)),
            (r"$\mathrm{Normal}(2, 4)$", Normal(mean=2, var=4)),
        ],
        xlim=(-5, 9),
    ),
    "cauchy": lambda: draw_cauchy(),
    "laplace": lambda: draw(
        "laplace",
        LAPLACE,
        [
            (r"$\mathrm{Laplace}(0, 1)$", Laplace(loc=0, scale=1)),
            (r"$\mathrm{Laplace}(2, 0.5)$", Laplace(loc=2, scale=0.5)),
        ],
        xlim=(-6, 6),
    ),
    "studentt": lambda: draw(
        "studentt",
        STUDENT,
        [
            (r"$\mathrm{StudentT}(3)$", StudentT(df=3)),
            (r"$\mathrm{StudentT}(10, 2, 0.5)$", StudentT(df=10, loc=2, scale=0.5)),
        ],
        xlim=(-6, 6),
    ),
    "hypergeometric": lambda: draw(
        "hypergeometric",
        HYPERGEOMETRIC,
        [
            (
                r"$\mathrm{Hypergeometric}(52, 13, 13)$",
                Hypergeometric(population=52, successes=13, draws=13),
            ),
            (
                r"$\mathrm{Hypergeometric}(100, 60, 20)$",
                Hypergeometric(population=100, successes=60, draws=20),
            ),
        ],
        xlim=(-0.5, 20.5),
        discrete=True,
    ),
    "binomial": lambda: draw(
        "binomial",
        BINOMIAL,
        [
            (r"$\mathrm{Binomial}(10, 0.5)$", Binomial(n=10, p=0.5)),
            (r"$\mathrm{Binomial}(20, 0.15)$", Binomial(n=20, p=0.15)),
        ],
        xlim=(-0.5, 12.5),
        discrete=True,
    ),
    "poisson_binomial": lambda: draw(
        "poisson_binomial",
        BINOMIAL,
        [
            (r"$\mathrm{PoissonBinomial}([0.1, 0.5, 0.9])$", PoissonBinomial([0.1, 0.5, 0.9])),
            (
                r"$\mathrm{PoissonBinomial}([0.2]\times 4 + [0.8]\times 4)$",
                PoissonBinomial([0.2] * 4 + [0.8] * 4),
            ),
        ],
        xlim=(-0.5, 8.5),
        discrete=True,
    ),
    "poisson": lambda: draw(
        "poisson",
        POISSON,
        [
            (r"$\mathrm{Poisson}(1.5)$", Poisson(lam=1.5)),
            (r"$\mathrm{Poisson}(6)$", Poisson(lam=6)),
        ],
        xlim=(-0.5, 14.5),
        discrete=True,
    ),
    "geometric": lambda: draw(
        "geometric",
        NEGBIN,
        [
            (r"$\mathrm{Geometric}(0.5)$", Geometric(p=0.5)),
            (r"$\mathrm{Geometric}(0.2)$", Geometric(p=0.2)),
        ],
        xlim=(-0.5, 14.5),
        discrete=True,
    ),
    "negative_binomial": lambda: draw(
        "negative_binomial",
        NEGBIN,
        [
            (r"$\mathrm{NegativeBinomial}(3, 0.5)$", NegativeBinomial(r=3, p=0.5)),
            (r"$\mathrm{NegativeBinomial}(5, 0.4)$", NegativeBinomial(r=5, p=0.4)),
        ],
        xlim=(-0.5, 14.5),
        discrete=True,
    ),
    "categorical": lambda: draw(
        "categorical",
        CATEGORICAL,
        [
            (r"$\mathrm{Die}(6)$", Die(6)),
            (r"$\mathrm{Die}(6) + \mathrm{Die}(6)$", Die(6) + Die(6)),
        ],
        xlim=(0.5, 12.5),
        discrete=True,
    ),
    "lognormal": lambda: draw(
        "lognormal",
        LOGNORMAL,
        [
            (r"mean $1$, variance $0.1$", Lognormal(mean=1, var=0.1)),
            (r"mean $1$, variance $0.5$", Lognormal(mean=1, var=0.5)),
        ],
        xlim=(0, 4),
    ),
    "pareto": lambda: draw(
        "pareto",
        PARETO,
        [
            (r"$\mathrm{Pareto}(1, 1)$", Pareto(shape=1)),
            (r"$\mathrm{Pareto}(2, 1)$", Pareto(shape=2)),
            (r"$\mathrm{Pareto}(4, 1)$", Pareto(shape=4)),
        ],
        xlim=(0, 6),
    ),
    "exponential": lambda: draw(
        "exponential",
        EXPON,
        [
            (r"$\mathrm{Exponential}(0.5)$", Exponential(rate=0.5)),
            (r"$\mathrm{Exponential}(1)$", Exponential(rate=1)),
            (r"$\mathrm{Exponential}(2)$", Exponential(rate=2)),
        ],
        xlim=(0, 6),
    ),
    "gamma": lambda: draw(
        "gamma",
        GAMMA,
        [
            (r"$\mathrm{Gamma}(1, 2)$, the Exponential", Gamma(shape=1, scale=2)),
            (r"$\mathrm{Gamma}(3, 1)$", Gamma(shape=3, scale=1)),
            (r"$\mathrm{Gamma}(9, 0.5)$", Gamma(shape=9, scale=0.5)),
        ],
        xlim=(0, 10),
    ),
    "inverse_gamma": lambda: draw(
        "inverse_gamma",
        INVGAMMA,
        [
            (r"$\mathrm{InverseGamma}(1, 1)$", InverseGamma(shape=1, scale=1)),
            (r"$\mathrm{InverseGamma}(3, 3)$", InverseGamma(shape=3, scale=3)),
            (r"$\mathrm{InverseGamma}(9, 9)$", InverseGamma(shape=9, scale=9)),
        ],
        xlim=(0, 4),
    ),
    "weibull": lambda: draw(
        "weibull",
        WEIBULL,
        [
            (r"$\mathrm{Weibull}(0.8, 1)$", Weibull(shape=0.8, scale=1)),
            (r"$\mathrm{Weibull}(2, 1)$", Weibull(shape=2, scale=1)),
            (r"$\mathrm{Weibull}(5, 1)$", Weibull(shape=5, scale=1)),
        ],
        xlim=(0, 2.5),
        # Weibull(0.8, 1) goes to infinity at 0, so cap the y-axis.
        ymax=2.0,
    ),
    "rayleigh": lambda: draw(
        "rayleigh",
        WEIBULL,
        [
            (r"$\mathrm{Rayleigh}(0.5)$", Rayleigh(scale=0.5)),
            (r"$\mathrm{Rayleigh}(1)$", Rayleigh(scale=1)),
            (r"$\mathrm{Rayleigh}(2)$", Rayleigh(scale=2)),
        ],
        xlim=(0, 6),
    ),
    "lomax": lambda: draw(
        "lomax",
        PARETO,
        [
            (r"$\mathrm{Lomax}(1, 1)$", Lomax(shape=1, scale=1)),
            (r"$\mathrm{Lomax}(2, 1)$", Lomax(shape=2, scale=1)),
            (r"$\mathrm{Lomax}(4, 1)$", Lomax(shape=4, scale=1)),
        ],
        xlim=(0, 4),
    ),
    "chisquared": lambda: draw(
        "chisquared",
        CHI2,
        [
            (r"$\chi^2(1)$", ChiSquared(df=1)),
            (r"$\chi^2(3)$", ChiSquared(df=3)),
            (r"$\chi^2(8)$", ChiSquared(df=8)),
        ],
        xlim=(0, 16),
        # ChiSquared(1) goes to infinity at 0, so cap the y-axis.
        ymax=0.6,
    ),
    "beta": lambda: draw(
        "beta",
        BETA,
        [
            (r"$\mathrm{Beta}(2, 5)$", Beta(alpha=2, beta=5)),
            (r"$\mathrm{Beta}(5, 5)$", Beta(alpha=5, beta=5)),
            (r"$\mathrm{Beta}(0.5, 0.5)$", Beta(alpha=0.5, beta=0.5)),
        ],
        xlim=(0, 1),
        # Beta(0.5, 0.5) goes to infinity at both ends, so cap the y-axis.
        ymax=4.5,
        legend_loc="upper center",
    ),
    "uniform": lambda: draw(
        "uniform",
        UNIFORM,
        [
            (r"$\mathrm{Uniform}(0, 1)$", Uniform(low=0, high=1)),
            (r"$\mathrm{Uniform}(1, 3)$", Uniform(low=1, high=3)),
            (r"$\mathrm{Uniform}(-1, 4)$", Uniform(low=-1, high=4)),
        ],
        xlim=(-2, 5),
    ),
    "irwinhall": lambda: draw(
        "irwinhall",
        UNIFORM,
        [
            (r"$n=2$", IrwinHall(n=2, low=0, width=1)),
            (r"$n=3$", IrwinHall(n=3, low=0, width=1)),
            (r"$n=6$", IrwinHall(n=6, low=0, width=1)),
        ],
        xlim=(-0.5, 6.5),
    ),
    "beta4": lambda: draw(
        "beta4",
        BETA,
        [
            (r"$\alpha=2,\ \beta=4$ on $[3, 10]$", Beta4(alpha=2, beta=4, minimum=3, maximum=10)),
            (r"$\alpha=4,\ \beta=2$ on $[3, 10]$", Beta4(alpha=4, beta=2, minimum=3, maximum=10)),
        ],
        xlim=(2, 11),
    ),
}


if __name__ == "__main__":
    for make in PLOTS.values():
        make()
