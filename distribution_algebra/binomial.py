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
class Binomial(UnivariateDistribution[np.int_]):
    # Total number of trials with yes-or-no questions.
    n: int = attr.field(validator=attr.validators.ge(0))
    # Probability of yes/success outcome.
    p: float = attr.field(validator=[attr.validators.ge(0.0), attr.validators.le(1.0)])

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        return resolve_rng(rng).binomial(n=self.n, p=self.p, size=size)

    @property
    def mean(self) -> float:
        return self.n * self.p

    @property
    def var(self) -> float:
        return self.n * self.p * (1 - self.p)

    @property
    def median(self) -> float:
        r"""Exact median: the smallest $k$ with $P(X \le k) \ge 1/2$.

        `round(n * p)` is not always a median, so we use scipy's exact value instead.
        """
        return float(scipy.stats.binom.median(n=self.n, p=self.p))

    @property
    def mode(self) -> int:  # type: ignore[return]
        np_plus_p: float = float((self.n + 1) * self.p)
        match np_plus_p:
            case 0:
                assert not self.p
                return 0
            case _ if np_plus_p == self.n + 1:
                assert self.p == 1
                return self.n
            case _ if np_plus_p.is_integer():
                return int(np_plus_p)
            case _ if not np_plus_p.is_integer():
                return floor(np_plus_p)
            case _:
                raise RuntimeError(
                    "{self.n = }, {self.p = } slipped through the match-case."
                )

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        return np.int_(0), np.int_(self.n)

    def pdf(self, arange: NDArray[np.int_]) -> NDArray[np.float64]:  # type: ignore
        return scipy.stats.binom.pmf(k=arange, n=self.n, p=self.p)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact cdf, P(X <= x), at each point of `x`."""
        return np.asarray(
            scipy.stats.binom.cdf(x, n=self.n, p=self.p),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function, P(X > x), at each point of `x`."""
        return np.asarray(
            scipy.stats.binom.sf(x, n=self.n, p=self.p),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return the exact inverse of the survival function at `q`."""
        return float(
            scipy.stats.binom.isf(q, n=self.n, p=self.p)
        )

    def _ppf(self, q: float) -> float:
        # scipy returns -1 at q = 0; `quantile` clips that to the support minimum.
        return float(scipy.stats.binom.ppf(q, n=self.n, p=self.p))

    def __add__(self, other: Any) -> Any:
        match other:
            case Binomial(n=n2, p=p2) if self.p == p2:
                return Binomial(n=self.n + n2, p=self.p)
            case _:
                return super().__add__(other)
