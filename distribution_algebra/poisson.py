#!/usr/bin/env python3
from math import floor
from typing import Any

import attr
import numpy as np
import scipy
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution


@attr.frozen(kw_only=True)
class Poisson(UnivariateDistribution[np.int_]):
    lam: float = attr.field(validator=attr.validators.gt(0.0))  # rate parameter.

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        return resolve_rng(rng).poisson(lam=self.lam, size=size)

    @property
    def mean(self) -> float:
        return self.lam

    @property
    def var(self) -> float:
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
        return scipy.stats.poisson.pmf(arange, mu=self.lam)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact cdf, P(X <= x), at each point of `x`."""
        return np.asarray(
            scipy.stats.poisson.cdf(x, mu=self.lam),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function, P(X > x), at each point of `x`."""
        return np.asarray(
            scipy.stats.poisson.sf(x, mu=self.lam),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return the exact inverse of the survival function at `q`."""
        return float(
            scipy.stats.poisson.isf(q, mu=self.lam)
        )

    def _ppf(self, q: float) -> float:
        # scipy returns -1 at q = 0 and inf at q = 1; `quantile` clips both to the support.
        return float(scipy.stats.poisson.ppf(q, mu=self.lam))

    def __add__(self, other: Any) -> Any:
        match other:
            case Poisson():
                return Poisson(lam=self.lam + other.lam)
            case _:
                return super().__add__(other)

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        return np.int_(0), np.int_(np.iinfo(np.int_).max)
