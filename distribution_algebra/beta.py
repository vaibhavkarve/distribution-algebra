#!/usr/bin/env python3

from math import nan
from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution


@frozen(kw_only=True)
class Beta(UnivariateDistribution[np.float64]):
    alpha: float = field(validator=validators.gt(0.0))
    beta: float = field(validator=validators.gt(0.0))

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        return resolve_rng(rng).beta(a=self.alpha, b=self.beta, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        return cast(
            NDArray[np.float64],
            scipy.stats.beta.pdf(
                x=linspace, a=self.alpha, b=self.beta
            ),
        )

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def var(self) -> float:
        α: float = self.alpha
        β: float = self.beta
        return α * β / (α + β) ** 2 / (α + β + 1)

    @property
    def median(self) -> float:
        r"""Exact median, computed from the inverse CDF.

        The closed form $(\alpha - 1/3) / (\alpha + \beta - 2/3)$ is only an approximation, so we
        use scipy's exact value instead.
        """
        return float(scipy.stats.beta.median(a=self.alpha, b=self.beta))

    @property
    def mode(self) -> float:
        r"""Mode of the distribution, or `nan` when it is not unique.

        When $\alpha, \beta \le 1$ the density is either flat ($\alpha = \beta = 1$) or
        has two peaks at $0$ and $1$, so there is no single mode and we return `nan`.
        """
        if self.alpha > 1 and self.beta > 1:
            return (self.alpha - 1) / (self.alpha + self.beta - 2)
        if self.alpha <= 1 and self.beta > 1:
            return 0
        if self.alpha > 1 and self.beta <= 1:
            return 1
        return nan

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        return np.float64(0.0), np.float64(1.0)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact cdf, P(X <= x), at each point of `x`."""
        return np.asarray(
            scipy.stats.beta.cdf(x, a=self.alpha, b=self.beta),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function, P(X > x), at each point of `x`."""
        return np.asarray(
            scipy.stats.beta.sf(x, a=self.alpha, b=self.beta),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return the exact inverse of the survival function at `q`."""
        return float(
            scipy.stats.beta.isf(q, a=self.alpha, b=self.beta)
        )

    def _ppf(self, q: float) -> float:
        return float(scipy.stats.beta.ppf(q, a=self.alpha, b=self.beta))

    def __rsub__(self, other: Any) -> Any:
        match other:
            case 1:
                return Beta(alpha=self.beta, beta=self.alpha)
            case _:
                return super().__rsub__(other)
