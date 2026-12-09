#!/usr/bin/env python3

from collections import Counter as counter
from functools import singledispatch
from textwrap import wrap
from typing import Any, cast

import numpy as np

try:
    import matplotlib.pyplot as plt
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
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson


@singledispatch
def plot(*_: Any, ax: None | plt.Axes = None, **kwargs: Any) -> Any:  #type: ignore[name-defined]  # pyright: ignore
    raise NotImplementedError


@plot.register(UnivariateDistribution)
def plot_univariate_distribution(
    udist: UnivariateDistribution[T_in],
    ax: None | plt.Axes = None,  # type: ignore
    **kwargs: Any,
) -> list[Line2D]:  # pyright: ignore
    ax = ax or plt.gca()
    plot_vectorized_distribution(udist.to_vectorized(), ax=ax, **kwargs)
    if not udist.is_continuous:
        arange: NDArray[np.float64] = np.arange(
            start=max(udist.support[0], Config.support_min),  # type: ignore[type-var]
            # `arange` excludes `stop`, so add 1 to include the support's maximum.
            stop=min(udist.support[1], Config.support_max) + 1,  # type: ignore[type-var, operator]
        )  # type: ignore[type-var]
        return ax.plot(arange, udist.pdf(arange), "o", color="r")  # type: ignore
    linspace: NDArray[np.float64] = np.linspace(  # type: ignore[call-overload]
        start=max(udist.support[0], Config.support_min),  # type: ignore[type-var]
        stop=min(udist.support[1], Config.support_max),  # type: ignore[type-var]
        num=Config.sample_size,
    )
    return ax.plot(linspace, udist.pdf(linspace), color="r")  # type: ignore


@plot.register(VectorizedDistribution)
def plot_vectorized_distribution(
    vdist: VectorizedDistribution[T_in],
    ax: None | plt.Axes = None,  # type: ignore
    **kwargs: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Polygon]]:
    ax = ax or plt.gca()
    assert ax is not None

    if not vdist.is_continuous:
        sample_counter: counter[T_in] = counter(vdist.sample)  # pyright: ignore
        x: NDArray[np.float64] = np.array(list(sample_counter.keys()), dtype=np.float64)
        heights: NDArray[np.float64] = np.array(
            list(sample_counter.values()), dtype=np.float64  # pyright: ignore
        ) / len(vdist.sample)
        return ax.bar(x, heights, alpha=0.25, align="center", width=0.2, **kwargs)  # type: ignore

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


def plot_all_distributions() -> None:
    plt.xkcd()
    axes: tuple[tuple[plt.Axes, ...], ...]  # type: ignore
    _, axes = plt.subplots(2, 3, figsize=(16, 9))  # type: ignore[assignment]

    # Normal distributions.
    ax: plt.Axes = axes[0][0]  # type: ignore
    a: Normal = Normal(mean=-5.0, var=9.0)  # pyright: ignore
    b: Normal = Normal(mean=1.0, var=4.0)  # pyright: ignore
    plot(a, ax=ax, label=f"{a}")
    b_plot = plot(b, ax=ax, label=f"{b}")
    b_plot[0].set_label("Prob. density func.")
    ax.legend()

    # Lognormal distributions.
    ax = axes[0][1]
    l1: Lognormal = Lognormal(mean=10, var=10.0)  # pyright: ignore
    l1_plot = plot(l1, ax=ax, label=f"{l1}")
    l1_plot[0].set_label("Prob. density func.")
    ax.legend()

    # Beta distributions.
    ax = axes[0][2]
    b1: Beta = Beta(alpha=1, beta=1)  # pyright: ignore
    b2: Beta = Beta(alpha=9, beta=3)  # pyright: ignore
    plot(b1, ax=ax, label=f"{b1}")
    b2_plot = plot(b2, ax=ax, label=f"{b2}")
    b2_plot[0].set_label("Prob. density func.")
    ax.legend()

    # Poisson distributions.
    ax = axes[1][0]
    ax.set_xticks(range(20))
    p1: Poisson = Poisson(lam=4)  # pyright: ignore
    p1_plot = plot(p1, ax=ax, label=f"{p1}")
    p1_plot[0].set_label("Prob. mass func.")
    ax.legend()

    # Beta4 distributions.
    ax = axes[1][1]
    b41: Beta4 = Beta4(alpha=9, beta=3, minimum=5, maximum=8)  # pyright: ignore
    b41_plot = plot(b41, ax=ax, label="\n".join(wrap(f"{b41}", width=30)))
    b41_plot[0].set_label("Prob. density func.")
    ax.legend()

    # Binomial distributions.
    ax = axes[1][2]
    binom: Binomial = Binomial(n=16, p=0.5)  # pyright: ignore
    binom_plot = plot(binom, ax=ax, label=f"{binom}")
    binom_plot[0].set_label("Prob. mass func.")
    ax.legend()

    plt.tight_layout(rect=(0, 0.03, 1, 0.95))
    plt.suptitle("Plotting various univariate random distributions")
    plt.show()


if __name__ == "__main__":
    plot_all_distributions()
