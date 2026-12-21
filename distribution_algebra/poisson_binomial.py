#!/usr/bin/env python3
r"""The Poisson-binomial distribution, the successes among trials with different odds.

Run independent yes-or-no trials where trial $i$ succeeds with its own
probability $p_i$. The number of successes is Poisson-binomial. With a single
shared $p$ it is the Binomial distribution; here the probabilities may differ.

The probability mass function is the convolution of the trials' own mass
functions, which `PoissonBinomial` computes exactly, and the mean and variance are

$$
\mu = \sum_i p_i, \qquad \sigma^2 = \sum_i p_i (1 - p_i).
$$

The variance is never larger than the Binomial variance with the same mean, so
treating differing probabilities as one shared average overstates how
unpredictable the count is.

Exact rules, for independent operands:

* Binomials with different success probabilities add up to a Poisson-binomial,
  as do a Poisson-binomial and a Binomial or another Poisson-binomial. A
  Binomial $\mathrm{Bin}(n, p)$ counts as $n$ trials with probability $p$. Sums
  of more than 10,000 trials in total are sampled instead.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import attr
import numpy as np
from numpy.typing import NDArray

from distribution_algebra.binomial import Binomial
from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution

# The mass function takes one pass over a table as long as the number of trials per
# trial, so a sum of more than this many trials is sampled instead of listed.
MAX_TRIALS = 10_000


def _clean(probabilities: Iterable[float]) -> tuple[float, ...]:
    """Return `probabilities` as a tuple of floats."""
    return tuple(float(p) for p in probabilities)


def _in_unit_interval(_instance: Any, _attribute: Any, value: tuple[float, ...]) -> None:
    """Raise if any probability in `value` is outside [0, 1]."""
    if not all(0.0 <= p <= 1.0 for p in value):
        raise ValueError("every success probability must be between 0 and 1.")


@lru_cache(maxsize=16)
def _mass(probabilities: tuple[float, ...]) -> NDArray[np.float64]:
    r"""Return $P(X = k)$ for $k = 0, \dots, n$, by adding the trials one at a time.

    Adding a trial with probability $p$ moves a share $p$ of every mass up by one.
    Only products and sums of non-negative numbers are involved, so every entry,
    tiny tail masses included, keeps full relative accuracy.
    """
    mass = np.ones(1)
    for p in probabilities:
        mass = np.append(mass * (1 - p), 0.0) + np.insert(mass * p, 0, 0.0)
    mass.setflags(write=False)
    return mass


@attr.frozen
class PoissonBinomial(UnivariateDistribution[np.int_]):
    r"""Number of successes among independent trials with success probabilities $p_i$.

    Params:
       probabilities: the success probability of each trial, every one between 0
          and 1. The order does not matter, and the list may be empty.

    Example:
       ```python
       from distribution_algebra import PoissonBinomial

       # Three loans default with probabilities 2%, 5% and 10%.
       defaults = PoissonBinomial([0.02, 0.05, 0.10])

       # Exact chance that at least two default.
       at_least_two = 1 - defaults.cdf(1)
       ```
    """

    probabilities: tuple[float, ...] = attr.field(converter=_clean, validator=_in_unit_interval)

    def __repr__(self) -> str:
        """Show the success probabilities as a list."""
        return f"PoissonBinomial({list(self.probabilities)})"

    @property
    def _pmf(self) -> NDArray[np.float64]:
        r"""The probability of each count $0, \dots, n$, as a read-only array."""
        return _mass(self.probabilities)

    @property
    def _most(self) -> int:
        """The most successes possible, the number of trials with a positive probability."""
        return sum(p > 0 for p in self.probabilities)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        """Draw `size` independent success counts."""
        return resolve_rng(rng).choice(len(self._pmf), size=size, p=self._pmf)

    @property
    def mean(self) -> float:
        r"""Mean $\sum_i p_i$."""
        return float(sum(self.probabilities))

    @property
    def var(self) -> float:
        r"""Variance $\sum_i p_i (1 - p_i)$."""
        return float(sum(p * (1 - p) for p in self.probabilities))

    @property
    def median(self) -> float:
        """Exact median, the smallest count with `cdf >= 1/2`."""
        return self._ppf(0.5)

    @property
    def mode(self) -> int:
        """The most likely count. The smallest one if several tie."""
        return int(np.argmax(self._pmf))

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        """The whole numbers from 0 to the number of trials that can succeed."""
        return np.int_(0), np.int_(self._most)

    def pdf(self, arange: NDArray[np.int_]) -> NDArray[np.float64]:  # ty: ignore[lost-keyword-for-regular-parameter]
        """Return the probability mass $P(X = k)$ at each whole number $k$ in `arange`."""
        k = np.asarray(arange)
        inside = (k >= 0) & (k < len(self._pmf)) & (k == np.floor(k))
        return np.where(inside, self._pmf[np.where(inside, k, 0).astype(np.intp)], 0.0)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        cumulative = np.append(0.0, np.cumsum(self._pmf))
        cumulative[self._most + 1 :] = 1.0  # Rounding must not leave it below 1.
        return np.asarray(cumulative[self._count_at_most(x)])

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function $P(X > x)$, summing the upper tail directly."""
        upper = np.append(np.cumsum(self._pmf[::-1])[::-1], 0.0)
        return np.asarray(upper[self._count_at_most(x)])

    def _count_at_most(self, x: Any) -> NDArray[np.intp]:
        r"""Return how many of the counts $0, 1, \dots, n$ are at most `x`."""
        return np.clip(np.floor(np.asarray(x, dtype=np.float64)) + 1, 0, len(self._pmf)).astype(
            np.intp
        )

    def _ppf(self, q: float) -> float:
        """Return the smallest count whose cdf is at least `q`."""
        if q >= 1:
            return float(self._most)
        cumulative = np.cumsum(self._pmf)
        # Rounding can leave the last cumulative sum a hair below a q that is below 1.
        return float(min(int(np.searchsorted(cumulative, q, side="left")), len(cumulative) - 1))

    def __add__(self, other: Any) -> Any:
        """Return `self + other`, exact for a Binomial or another Poisson-binomial."""
        match other:
            case PoissonBinomial(probabilities=more):
                pass
            case Binomial(n=n, p=p):
                more = (p,) * n
            case _:
                return super().__add__(other)
        if len(self.probabilities) + len(more) > MAX_TRIALS:
            return super().__add__(other)
        return PoissonBinomial(self.probabilities + more)
