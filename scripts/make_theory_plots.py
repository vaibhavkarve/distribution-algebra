#!/usr/bin/env python3
"""Draw the figures on the "Mathematical theory" docs page.

Every curve, bar and sample comes from the library: exact `pdf`, `cdf` and
`quantile` values, draws from named distributions, and sums, scalings and
truncations built with the algebra. The annotations (shaded areas, guide lines,
labels) are drawn on top for teaching. The output is deterministic: samples are
seeded and the PNG metadata carries no version or date.

Run `just theory-plots` to redraw them into docs/assets/theory/.
"""

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from distribution_algebra import (
    Binomial,
    Cauchy,
    Die,
    Exponential,
    Gamma,
    Lognormal,
    Normal,
    Poisson,
    config_context,
    random_sum,
    seed,
    truncate,
)
from distribution_algebra.distribution import VectorizedDistribution

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "theory"

# Colors match scripts/make_brand_assets.py.
INK = "#1d2433"
PAPER = "#fbfaf6"
MUTED = "#5b6170"
HAIRLINE = "#e4e1d8"
NORMAL = "#009e73"
BINOMIAL = "#0072b2"
GAMMA = "#2c7fb8"
EXPON = "#007a7a"
CAUCHY = "#6a3d9a"
CATEGORICAL = "#3a4a8a"
HIGHLIGHT = "#d55e00"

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

Floats = NDArray[np.float64]


def canvas(
    ncols: int = 1,
    width: float = 6.4,
    height: float = 3.2,
    shared: bool = False,
) -> tuple[Figure, list[Axes]]:
    """Return a styled figure with `ncols` side-by-side axes, optionally sharing both scales."""
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), dpi=150, sharex=shared, sharey=shared)
    fig.patch.set_facecolor(PAPER)
    flat = list(np.atleast_1d(axes))
    for ax in flat:
        ax.set_facecolor(PAPER)
        ax.grid(axis="y", color=HAIRLINE, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, flat


def save(fig: Figure, name: str) -> None:
    """Save `fig` as `name`.png in the output folder and close it."""
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor=PAPER, metadata={"Software": None})
    plt.close(fig)


def grid(lo: float, hi: float, n: int = 600) -> Floats:
    """Return `n` evenly spaced points from `lo` to `hi`."""
    return np.linspace(lo, hi, n)


def probability_space() -> None:
    """A fair die: an event is a set of outcomes, and its probability adds up."""
    die = Die(6)
    faces = np.arange(1, 7)
    fig, (ax,) = canvas(height=2.8)
    event = np.isin(faces, [2, 4, 6])
    ax.bar(faces, die.pdf(faces), color=[HIGHLIGHT if e else MUTED for e in event], width=0.6)
    ax.set_xticks(faces)
    ax.set_ylim(0, 0.24)
    ax.set_xlabel("outcome $\\omega$")
    ax.set_ylabel("$P(\\{\\omega\\})$")
    ax.text(
        3.5,
        0.2,
        "event $A = \\{2, 4, 6\\}$:  $P(A) = \\frac{1}{6} + \\frac{1}{6} + \\frac{1}{6} = \\frac{1}{2}$",
        ha="center",
        color=HIGHLIGHT,
        fontsize=11,
    )
    save(fig, "probability-space")


def pmf() -> None:
    """A pmf, with an event shaded and its probability as the sum of its bars."""
    dist = Binomial(n=10, p=0.4)
    x = np.arange(0, 11)
    fig, (ax,) = canvas()
    inside = (x >= 3) & (x <= 5)
    ax.bar(x, dist.pdf(x), color=[HIGHLIGHT if i else BINOMIAL for i in inside], width=0.6)
    total = dist.pdf(x[inside]).sum()
    ax.set_xticks(x)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$p_X(x)$")
    ax.text(
        10.4,
        0.22,
        f"$P(3 \\leq X \\leq 5) = p_X(3) + p_X(4) + p_X(5) \\approx {total:.2f}$",
        ha="right",
        color=HIGHLIGHT,
        fontsize=10.5,
    )
    ax.set_ylim(0, 0.26)
    save(fig, "pmf")


def pdf() -> None:
    """A pdf, with the area under it over an interval shaded."""
    dist = Normal(mean=0, var=1)
    x = grid(-4, 4)
    a, b = -1.0, 2.0
    fig, (ax,) = canvas()
    ax.plot(x, dist.pdf(x), color=NORMAL, linewidth=2)
    inside = (x >= a) & (x <= b)
    ax.fill_between(x[inside], dist.pdf(x[inside]), color=HIGHLIGHT, alpha=0.35)
    area = float(dist.cdf(b) - dist.cdf(a))
    ax.text(
        2.2,
        0.3,
        f"$P({a:.0f} < X < {b:.0f}) = \\int_{{{a:.0f}}}^{{{b:.0f}}} f_X(x)\\, dx$\n$\\approx {area:.2f}$",
        ha="left",
        color=HIGHLIGHT,
        fontsize=10.5,
    )
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f_X(x)$")
    ax.set_ylim(0, 0.45)
    save(fig, "pdf")


def cdf() -> None:
    """The cdf of a discrete and of a continuous variable, and interval probabilities."""
    discrete = Binomial(n=6, p=0.5)
    smooth = Normal(mean=0, var=1)
    fig, (left, right) = canvas(2, width=7.2, height=3.2)
    steps = np.arange(-1, 8)
    left.step(steps, discrete.cdf(steps), where="post", color=BINOMIAL, linewidth=2)
    left.plot(np.arange(0, 7), discrete.cdf(np.arange(0, 7)), "o", color=BINOMIAL, markersize=4)
    left.set_title("discrete: a staircase", fontsize=10, color=MUTED)
    left.set_xlabel("$x$")
    left.set_ylabel("$F_X(x)$")
    x = grid(-4, 4)
    right.plot(x, smooth.cdf(x), color=NORMAL, linewidth=2)
    a, b = -1.0, 1.0
    for point, label in ((a, "a"), (b, "b")):
        height = float(smooth.cdf(point))
        right.plot([point, point], [0, height], color=MUTED, linewidth=0.8, linestyle=":")
        right.plot([-4, point], [height, height], color=MUTED, linewidth=0.8, linestyle=":")
        right.text(point, -0.09, f"${label}$", ha="center", color=MUTED)
    low, high = float(smooth.cdf(a)), float(smooth.cdf(b))
    right.annotate(
        "",
        xy=(-3.6, high),
        xytext=(-3.6, low),
        arrowprops={"arrowstyle": "<->", "color": HIGHLIGHT, "linewidth": 1.4},
    )
    right.text(-3.45, (low + high) / 2, "$F(b) - F(a)$", color=HIGHLIGHT, va="center", fontsize=10)
    right.set_title("continuous: a smooth rise", fontsize=10, color=MUTED)
    right.set_xlabel("$x$")
    save(fig, "cdf")


def survival() -> None:
    """The survival function mirrors the cdf: it starts at one and decays."""
    wait = Exponential(rate=1)
    x = grid(0, 5)
    fig, (ax,) = canvas()
    ax.plot(x, wait.cdf(x), color=EXPON, linewidth=2, label="$F_X(x) = P(X \\leq x)$")
    ax.plot(x, 1 - wait.cdf(x), color=HIGHLIGHT, linewidth=2, linestyle="--", label="$S_X(x) = P(X > x)$")
    ax.axvline(1, color=MUTED, linewidth=0.8, linestyle=":")
    ax.plot([1, 1], [float(wait.cdf(1)), float(1 - wait.cdf(1))], "o", color=INK, markersize=4)
    ax.text(1.08, 0.5, "the two add to $1$", color=MUTED, fontsize=9.5, va="center")
    ax.set_xlabel("$x$")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1.25)
    ax.legend(frameon=False, loc="upper right", ncols=2, fontsize=9)
    save(fig, "survival")


def quantile() -> None:
    """The quantile function inverts the cdf, and feeds uniform draws into any distribution."""
    dist = Gamma(shape=3, scale=1)
    fig, (left, right) = canvas(2, width=7.2, height=3.3)
    x = grid(0, 9)
    q = 0.8
    where = float(dist.quantile(q))
    left.plot(x, dist.cdf(x), color=GAMMA, linewidth=2)
    left.plot([0, where], [q, q], color=HIGHLIGHT, linewidth=1.2)
    left.plot([where, where], [q, 0], color=HIGHLIGHT, linewidth=1.2)
    left.text(0.1, q + 0.03, "$q = 0.8$", color=HIGHLIGHT, fontsize=10)
    left.text(where + 0.1, 0.04, f"$F_X^{{-1}}(q) \\approx {where:.1f}$", color=HIGHLIGHT, fontsize=10)
    left.set_xlabel("$x$")
    left.set_ylabel("$F_X(x)$")
    left.set_xlim(0, 9)
    seed(0)
    uniform_draws = np.linspace(0.0005, 0.9995, 3000)
    np.random.default_rng(0).shuffle(uniform_draws)
    mapped = np.array([float(dist.quantile(u)) for u in uniform_draws])
    right.hist(mapped, bins=45, density=True, color=GAMMA, alpha=0.45, range=(0, 9))
    right.plot(x, dist.pdf(x), color=INK, linewidth=1.6, label="exact density")
    right.set_xlabel("$F_X^{-1}(U)$ for $U$ uniform on $(0, 1)$")
    right.set_xlim(0, 9)
    right.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "quantile")


def location() -> None:
    """Mean, median and mode of a skewed distribution fall in different places."""
    dist = Gamma(shape=2, scale=1)
    x = grid(0, 8)
    fig, (ax,) = canvas()
    ax.plot(x, dist.pdf(x), color=GAMMA, linewidth=2)
    marks = [
        (float(dist.mode), "mode", "#7a3a00", 0.46),
        (float(dist.median), "median", NORMAL, 0.40),
        (float(dist.mean), "mean", HIGHLIGHT, 0.34),
    ]
    for value, label, color, height in marks:
        ax.plot([value, value], [0, float(dist.pdf(value))], color=color, linewidth=1.4)
        ax.text(value + 0.08, height, f"{label} ${value:.2f}$".replace("$1.00$", "$1$").replace("$2.00$", "$2$"), color=color, fontsize=10)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f_X(x)$")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 0.52)
    save(fig, "mean-median-mode")


def spread() -> None:
    """Two bell curves with the same mean and different standard deviations."""
    fig, (ax,) = canvas()
    x = grid(-7, 7)
    for var, color, style in ((1, NORMAL, "-"), (4, "#7a3a00", "--")):
        dist = Normal(mean=0, var=var)
        sigma = float(np.sqrt(dist.var))
        ax.plot(x, dist.pdf(x), color=color, linestyle=style, linewidth=2, label=f"$\\sigma = {sigma:.0f}$")
        top = float(dist.pdf(sigma))
        ax.plot([-sigma, sigma], [top, top], color=color, linewidth=1.2)
        ax.plot([-sigma, sigma], [top, top], "|", color=color, markersize=9)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f_X(x)$")
    ax.set_xlim(-7, 7)
    ax.set_ylim(0, 0.5)
    ax.legend(frameon=False, fontsize=10)
    save(fig, "variance")


def conditional() -> None:
    """Conditioning on the event {X > 1}: restrict the density to the event and rescale."""
    base = Normal(mean=0, var=1)
    given = truncate(base, low=1)
    x = grid(-3.5, 4)
    inside = grid(1, 4)
    fig, (ax,) = canvas()
    ax.plot(x, base.pdf(x), color=NORMAL, linewidth=2, label="$f_X(x)$")
    mass = float(1 - base.cdf(1))
    ax.fill_between(inside, base.pdf(inside), color=NORMAL, alpha=0.25, label=f"$P(X > 1) \\approx {mass:.2f}$")
    ax.plot(inside, given.pdf(inside), color=HIGHLIGHT, linewidth=2, label="$f_{X \\mid X > 1}(x)$")
    ax.axvline(1, color=MUTED, linewidth=0.8, linestyle=":")
    ax.text(2.0, 1.0, "the same shape, rescaled\nby $1 / P(X > 1)$", color=HIGHLIGHT, fontsize=10)
    ax.set_xlabel("$x$")
    ax.set_xlim(-3.5, 4)
    ax.set_ylim(0, 1.7)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    save(fig, "conditional")


def joint_pairs(rho: float, size: int = 1500) -> tuple[Floats, Floats]:
    """Draw `size` pairs (X, Y) of standard Normals with correlation `rho`, built by the algebra."""
    x = Normal(mean=0, var=1).to_vectorized()
    noise = Normal(mean=0, var=1)
    y = rho * x + float(np.sqrt(1 - rho**2)) * noise
    return np.asarray(x.sample)[:size], np.asarray(y.sample)[:size]


def joint() -> None:
    """A joint distribution as a scatter of pairs, with each marginal alongside."""
    seed(3)
    x, y = joint_pairs(0.7)
    fig = plt.figure(figsize=(5.2, 5.0), dpi=150)
    fig.patch.set_facecolor(PAPER)
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4), hspace=0.05, wspace=0.05)
    main = fig.add_subplot(gs[1, 0])
    top = fig.add_subplot(gs[0, 0], sharex=main)
    side = fig.add_subplot(gs[1, 1], sharey=main)
    for ax in (main, top, side):
        ax.set_facecolor(PAPER)
    main.scatter(x, y, s=5, color=NORMAL, alpha=0.35, linewidths=0)
    grid_x = grid(-4, 4)
    marginal = Normal(mean=0, var=1)
    top.hist(x, bins=40, density=True, color=NORMAL, alpha=0.4)
    top.plot(grid_x, marginal.pdf(grid_x), color=INK, linewidth=1.4)
    side.hist(y, bins=40, density=True, orientation="horizontal", color=NORMAL, alpha=0.4)
    side.plot(marginal.pdf(grid_x), grid_x, color=INK, linewidth=1.4)
    top.axis("off")
    side.axis("off")
    main.set_xlim(-4, 4)
    main.set_ylim(-4, 4)
    main.set_xlabel("$X$")
    main.set_ylabel("$Y$")
    main.text(-3.8, 3.4, "marginals on the edges,\njoint distribution inside", color=MUTED, fontsize=9.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "joint.png", facecolor=PAPER, metadata={"Software": None})
    plt.close(fig)


def correlation() -> None:
    """Scatter plots for several correlations, and a dependent pair with correlation zero."""
    seed(5)
    fig, axes = canvas(4, width=9.2, height=2.6, shared=True)
    panels: list[tuple[str, Floats, Floats]] = []
    for rho in (0.9, 0.0, -0.7):
        x, y = joint_pairs(rho, 600)
        panels.append((f"$\\rho \\approx {np.corrcoef(x, y)[0, 1]:.2f}$", x, y))
    x = Normal(mean=0, var=1).to_vectorized()
    squared = x * x
    xs, ys = np.asarray(x.sample)[:600], np.asarray(squared.sample)[:600]
    panels.append((f"$Y = X^2 - 1$, $\\rho \\approx {np.corrcoef(xs, ys)[0, 1]:.2f}$", xs, ys - 1))
    for ax, (title, px, py) in zip(axes, panels, strict=True):
        ax.scatter(px, py, s=4, color=NORMAL, alpha=0.4, linewidths=0)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_xlabel("$X$")
    axes[0].set_ylabel("$Y$")
    save(fig, "correlation")


def convolution() -> None:
    """Adding independent dice: the distribution of the sum is a convolution."""
    one = Die(6)
    two = Die(6) + Die(6)
    fig, (left, right) = canvas(2, width=7.2, height=3.0)
    faces = np.arange(1, 7)
    totals = np.arange(2, 13)
    left.bar(faces, one.pdf(faces), color=CATEGORICAL, width=0.6)
    left.set_title("one die", fontsize=10, color=MUTED)
    right.bar(totals, two.pdf(totals), color=CATEGORICAL, width=0.6)
    right.set_title("two independent dice added", fontsize=10, color=MUTED)
    left.set_xticks(faces)
    right.set_xticks(totals)
    for ax in (left, right):
        ax.set_ylim(0, 0.2)
        ax.set_xlabel("value")
    left.set_ylabel("probability")
    save(fig, "convolution")


def random_sum_figure() -> None:
    """A random number of claims, each of a random size, and their total."""
    seed(11)
    count = Poisson(lam=3)
    size = Gamma(shape=2, scale=1)
    with config_context(sample_size=200_000):
        total = random_sum(count=count, summand=size)
    fig, (left, middle, right) = canvas(3, width=9.2, height=2.8)
    numbers = np.arange(0, 11)
    left.bar(numbers, count.pdf(numbers), color=BINOMIAL, width=0.6)
    left.set_title("number of claims $N$", fontsize=10, color=MUTED)
    x = grid(0.001, 10)
    middle.plot(x, size.pdf(x), color=GAMMA, linewidth=2)
    middle.fill_between(x, size.pdf(x), color=GAMMA, alpha=0.3)
    middle.set_title("size of one claim $X$", fontsize=10, color=MUTED)
    sample = total.sample
    positive = sample[sample > 0]
    right.hist(
        positive,
        bins=60,
        range=(0, 20),
        weights=np.full(len(positive), 3.0 / len(sample)),
        color=GAMMA,
        alpha=0.6,
    )
    right.bar([0], [np.mean(sample == 0)], color=HIGHLIGHT, width=0.5, label="$P(S = 0)$")
    right.legend(frameon=False, fontsize=9.5)
    right.set_title("total $S$", fontsize=10, color=MUTED)
    save(fig, "random-sum")


def dependence() -> None:
    """The same coin three ways: independent copy, itself, and its opposite."""
    seed(7)
    coin = Binomial(n=1, p=0.5)
    other = Binomial(n=1, p=0.5)
    cases = [
        ("$X + X'$", coin + other, BINOMIAL),
        ("$X + X$", coin + coin, "#7a3a00"),
        ("$X + (1 - X)$", coin + (1 - coin), HIGHLIGHT),
    ]
    fig, axes = canvas(3, width=8.4, height=2.8, shared=True)
    for ax, (title, total, color) in zip(axes, cases, strict=True):
        sample = np.asarray(total.sample if isinstance(total, VectorizedDistribution) else total.draw(20000))
        values, counts = np.unique(sample, return_counts=True)
        ax.bar(values, counts / counts.sum(), color=color, width=0.5)
        ax.set_xticks([0, 1, 2])
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xlabel("value")
    axes[0].set_ylabel("probability")
    save(fig, "dependence")


def running_means() -> None:
    """The running average of draws settles on the mean."""
    dist = Exponential(rate=1)
    steps = np.arange(1, 2001)
    fig, (ax,) = canvas()
    for index in range(5):
        seed(index)
        draws = dist.draw(2000)
        ax.plot(steps, np.cumsum(draws) / steps, linewidth=1.3, alpha=0.8, color=EXPON)
    ax.axhline(float(dist.mean), color=HIGHLIGHT, linewidth=1.6, linestyle="--", label="mean $\\mu = 1$")
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel("number of draws $n$")
    ax.set_ylabel("$\\bar{X}_n$")
    ax.set_ylim(0.2, 2.6)
    save(fig, "law-of-large-numbers")


def central_limit() -> None:
    """Standardized averages of Exponentials approach the standard Normal curve."""
    fig, axes = canvas(4, width=9.2, height=2.6, shared=True)
    z = grid(-3.5, 3.5)
    reference = Normal(mean=0, var=1)
    for ax, n in zip(axes, (1, 2, 10, 50), strict=True):
        total = Exponential(rate=1)
        for _ in range(n - 1):
            total = total + Exponential(rate=1)
        # The sum of n independent Exponentials is a Gamma; standardize its average.
        mean_n = total / n
        density = mean_n.pdf(1 + z / np.sqrt(n)) / np.sqrt(n)
        ax.fill_between(z, density, color=EXPON, alpha=0.35)
        ax.plot(z, density, color=EXPON, linewidth=1.6)
        ax.plot(z, reference.pdf(z), color=INK, linewidth=1.2, linestyle="--")
        ax.set_title(f"$n = {n}$", fontsize=10.5, color=INK)
        ax.set_xlabel("standardized average")
        ax.set_ylim(0, 0.9)
    save(fig, "central-limit-theorem")


def tail_bounds() -> None:
    """Markov and Chebyshev bounds sit above the true tail probabilities."""
    wait = Gamma(shape=2, scale=1)
    bell = Normal(mean=0, var=1)
    fig, (left, right) = canvas(2, width=7.2, height=3.2)
    a = grid(0.5, 8)
    left.plot(a, 1 - wait.cdf(a), color=GAMMA, linewidth=2, label="$P(Y \\geq a)$")
    left.plot(a, np.minimum(1, float(wait.mean) / a), color=HIGHLIGHT, linewidth=2, linestyle="--", label="$E[Y] / a$")
    left.set_xlabel("$a$")
    left.set_ylim(0, 1.05)
    left.set_title("Markov", fontsize=10, color=MUTED)
    left.legend(frameon=False, fontsize=9.5)
    k = grid(0.5, 4)
    right.plot(k, 2 * (1 - bell.cdf(k)), color=NORMAL, linewidth=2, label="$P(|X - \\mu| \\geq k)$")
    right.plot(k, np.minimum(1, float(bell.var) / k**2), color=HIGHLIGHT, linewidth=2, linestyle="--", label="$\\sigma^2 / k^2$")
    right.set_xlabel("$k$")
    right.set_ylim(0, 1.05)
    right.set_title("Chebyshev", fontsize=10, color=MUTED)
    right.legend(frameon=False, fontsize=9.5)
    save(fig, "tail-bounds")


def no_mean() -> None:
    """Running averages of Cauchy draws never settle, unlike Normal ones."""
    steps = np.arange(1, 5001)
    fig, (left, right) = canvas(2, width=7.6, height=3.2, shared=True)
    for index in range(4):
        seed(index)
        with config_context(support_min=-1e6, support_max=1e6):
            cauchy = Cauchy(loc=0, scale=1).draw(5000)
        normal = Normal(mean=0, var=1).draw(5000)
        left.plot(steps, np.cumsum(normal) / steps, color=NORMAL, linewidth=1.2, alpha=0.85)
        right.plot(steps, np.cumsum(cauchy) / steps, color=CAUCHY, linewidth=1.2, alpha=0.85)
    for ax, title in ((left, "Normal draws"), (right, "Cauchy draws")):
        ax.axhline(0, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlabel("number of draws $n$")
        ax.set_title(title, fontsize=10, color=MUTED)
    left.set_ylabel("$\\bar{X}_n$")
    left.set_ylim(-6, 6)
    save(fig, "cauchy-running-mean")


def likelihood() -> None:
    """The log-likelihood of a Normal mean peaks at the sample mean, where `fit` puts it."""
    seed(3)
    data = Normal(mean=2, var=1).draw(15)
    fit = Normal.fit(data)
    var = float(fit.distribution.var)
    means = grid(0.5, 3.5)
    log_likelihood = [
        float(np.sum(np.log(Normal(mean=m, var=var).pdf(data)))) for m in means
    ]
    fig, (ax,) = canvas(height=2.8)
    ax.plot(means, log_likelihood, color=NORMAL, linewidth=2)
    best = float(fit.distribution.mean)
    ax.axvline(best, color=HIGHLIGHT, linewidth=1.4, linestyle="--")
    ax.set_xlabel("candidate mean $\\mu$")
    ax.set_ylabel("$\\ell(\\mu)$")
    ax.text(best + 0.08, min(log_likelihood) * 0.2 + max(log_likelihood) * 0.8, "$\\hat\\mu = \\bar{x}$", color=HIGHLIGHT, fontsize=11)
    save(fig, "likelihood")


def ks_statistic() -> None:
    """The Kolmogorov-Smirnov statistic is the largest gap between the data's cdf and the fit's."""
    seed(4)
    data = np.sort(Gamma(shape=3, scale=1).draw(40))
    fit = Lognormal.fit(data)
    x = grid(float(data.min()) * 0.8, float(data.max()) * 1.05)
    fig, (ax,) = canvas(height=3.0)
    steps = np.arange(1, len(data) + 1) / len(data)
    ax.step(data, steps, where="post", color=MUTED, linewidth=1.4, label="data $\\hat F$")
    ax.plot(x, fit.distribution.cdf(x), color=EXPON, linewidth=2, label="fitted $F$")
    fitted = fit.distribution.cdf(data)
    gaps = np.maximum(np.abs(steps - fitted), np.abs(steps - 1 / len(data) - fitted))
    at = int(np.argmax(gaps))
    ax.vlines(data[at], fitted[at], steps[at] if gaps[at] == abs(steps[at] - fitted[at]) else steps[at] - 1 / len(data), color=HIGHLIGHT, linewidth=2.4)
    ax.set_xlabel("$x$")
    ax.set_ylabel("cumulative share")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title(f"largest gap = {fit.ks:.2f}", fontsize=10, color=HIGHLIGHT)
    save(fig, "ks-statistic")


PLOTS: dict[str, Callable[[], None]] = {
    "probability-space": probability_space,
    "pmf": pmf,
    "pdf": pdf,
    "cdf": cdf,
    "survival": survival,
    "quantile": quantile,
    "location": location,
    "spread": spread,
    "conditional": conditional,
    "joint": joint,
    "correlation": correlation,
    "convolution": convolution,
    "random-sum": random_sum_figure,
    "dependence": dependence,
    "running-means": running_means,
    "central-limit": central_limit,
    "tail-bounds": tail_bounds,
    "no-mean": no_mean,
    "likelihood": likelihood,
    "ks-statistic": ks_statistic,
}

if __name__ == "__main__":
    for make in PLOTS.values():
        make()
