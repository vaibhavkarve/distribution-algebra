#!/usr/bin/env python3
r"""The Poisson distribution, the number of events in a fixed window.

A Poisson variable with rate $\lambda > 0$ has probability mass function

$$
P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \qquad k = 0, 1, 2, \dots,
$$

and both its mean and its variance are $\lambda$.

Exact rules, for independent operands:

* $\mathrm{Pois}(\lambda_1) + \mathrm{Pois}(\lambda_2) = \mathrm{Pois}(\lambda_1 + \lambda_2)$.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import floor
from typing import Any

import attr
import numpy as np
import scipy
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.fitting import (
    Fit,
    prepare,
    require_whole,
    summarize,
)


@attr.frozen(kw_only=True)
class Poisson(UnivariateDistribution[np.int_]):
    r"""Poisson distribution with rate $\lambda$.

    Params:
       lam: the rate $\lambda > 0$, the average number of events per window.

    Example:
       ```python
       from distribution_algebra import Poisson

       # A shop gets 3 calls and 5 emails an hour on average.
       contacts = Poisson(lam=3) + Poisson(lam=5)  # Poisson(8)
       ```
    """

    lam: float = attr.field(validator=attr.validators.gt(0.0))

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        """Draw `size` independent event counts."""
        return resolve_rng(rng).poisson(lam=self.lam, size=size)

    @property
    def mean(self) -> float:
        r"""Mean $\lambda$."""
        return self.lam

    @property
    def var(self) -> float:
        r"""Variance $\lambda$."""
        return self.lam

    @property
    def median(self) -> float:
        r"""Exact median, computed from the inverse CDF.

        The closed form $\lfloor \lambda + 1/3 - 1/(50\lambda) \rfloor$ is only an
        approximation and goes negative for small $\lambda$, so we use scipy's exact value instead.
        """
        return float(scipy.stats.poisson.median(mu=self.lam))

    @property
    def mode(self) -> float:
        r"""Mode of the distribution.

        For integer $\lambda$ both $\lambda$ and $\lambda - 1$ are modes; we return the larger
        one, $\lambda$.
        """
        return floor(self.lam)

    def pdf(self, arange: NDArray[np.int_]) -> NDArray[np.float64]:  # type: ignore
        """Return the probability mass $P(X = k)$ at each whole number $k$ in `arange`."""
        return scipy.stats.poisson.pmf(arange, mu=self.lam)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return scipy's exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return np.asarray(
            scipy.stats.poisson.cdf(x, mu=self.lam),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return scipy's exact survival function $P(X > x)$, accurate far into the upper tail."""
        return np.asarray(
            scipy.stats.poisson.sf(x, mu=self.lam),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return scipy's exact inverse survival function at `q`."""
        return float(
            scipy.stats.poisson.isf(q, mu=self.lam)
        )

    def _ppf(self, q: float) -> float:
        """Return scipy's exact inverse CDF at `q`."""
        # scipy returns -1 at q = 0 and inf at q = 1; `quantile` clips both to the support.
        return float(scipy.stats.poisson.ppf(q, mu=self.lam))

    def __add__(self, other: Any) -> Any:
        """Return `self + other`.

        Two independent Poissons add exactly, with the rates adding up. Anything
        else falls back to sampling.
        """
        match other:
            case Poisson():
                return Poisson(lam=self.lam + other.lam)
            case _:
                return super().__add__(other)

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        """The whole numbers from 0 up, with the largest integer standing in for infinity."""
        return np.int_(0), np.int_(np.iinfo(np.int_).max)

    @classmethod
    def fit(cls, data: ArrayLike, *, weights: ArrayLike | None = None) -> Fit[Poisson]:
        """Fit a Poisson to counts by maximum likelihood.

        The estimate is the mean count, which is also the method of moments estimate.

        Params:
           data: the observed counts, whole numbers from 0 up.
           weights: how much each count matters. Defaults to equal weights.

        Raises:
           ValueError: if there is no data, a value is not a whole number from 0 up,
              the weights are invalid, or every count is 0.

        Example:
           ```python
           from distribution_algebra import Fit, Poisson

           # Permits issued per week.
           permits: list[int] = [3, 5, 2, 4, 6, 3]
           fit: Fit[Poisson] = Poisson.fit(permits)
           fit.distribution  # Poisson(lam=3.83)
           ```
        """
        x, w = prepare(data, weights)
        require_whole(x)
        lam = float(np.sum(w * x))
        if not lam > 0:
            raise ValueError("Every count is 0, so the rate cannot be positive.")
        return summarize(cls(lam=lam), x, w, discrete=True)
