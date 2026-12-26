#!/usr/bin/env python3
r"""The Hypergeometric distribution, the successes among draws without replacement.

An urn holds $N$ balls (the `population`), of which $K$ are marked (the `successes`).
Take out $n$ of them (the `draws`) without putting any back. The number of marked
balls drawn is Hypergeometric, with

$$
P(X = k) = \frac{\binom{K}{k} \binom{N - K}{n - k}}{\binom{N}{n}},
\qquad \max(0, n + K - N) \le k \le \min(n, K).
$$

The mean is $n K / N$, the same as for draws with replacement, and the variance is
$n \frac{K}{N} \bigl(1 - \frac{K}{N}\bigr) \frac{N - n}{N - 1}$, smaller than the Binomial one.

A Hypergeometric takes finitely many whole numbers, so it follows every rule of the
`Categorical` with the same probabilities. Exact rules, for independent operands:

* The sum, difference or product of a Hypergeometric and a Hypergeometric, a
  Categorical or a whole number is a Categorical, found by listing every pair of
  outcomes. So are negation and the minimum or maximum (see
  `distribution_algebra.minimum`).

Every other operation, and a table of more than a million pairs of outcomes, falls
back to Monte Carlo sampling.
"""

from __future__ import annotations

from typing import Any

import attr
import numpy as np
import scipy
from numpy.typing import NDArray

from distribution_algebra.categorical import MAX_PAIRS, Categorical
from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution


@attr.frozen(kw_only=True)
class Hypergeometric(UnivariateDistribution[np.int_]):
    r"""Number of marked items among `draws` taken without replacement.

    Params:
       population: the number of items $N \ge 1$.
       successes: how many of them are marked, $0 \le K \le N$.
       draws: how many are taken, $0 \le n \le N$.

    Raises:
       ValueError: if `population` is not positive, or `successes` or `draws` is
          negative or more than `population`.

    Example:
       ```python
       from distribution_algebra import Hypergeometric

       # A five-card hand from a 52-card deck, which holds 4 aces.
       aces = Hypergeometric(population=52, successes=4, draws=5)

       # Exact chance of at least one ace.
       at_least_one = 1 - aces.cdf(0)
       ```
    """

    population: int = attr.field(validator=attr.validators.gt(0))
    successes: int = attr.field(validator=attr.validators.ge(0))
    draws: int = attr.field(validator=attr.validators.ge(0))

    def __attrs_post_init__(self) -> None:
        """Check that no more items are marked or drawn than there are.

        Raises:
           ValueError: if `successes` or `draws` is more than `population`.
        """
        if max(self.successes, self.draws) > self.population:
            raise ValueError(
                f"successes and draws cannot be more than the population, got {self}."
            )

    _scipy = scipy.stats.hypergeom

    def _scipy_params(self) -> dict[str, int]:
        """Return scipy's `hypergeom` keyword arguments for these parameters."""
        return {"M": self.population, "n": self.successes, "N": self.draws}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        """Draw `size` independent counts."""
        return resolve_rng(rng).hypergeometric(
            ngood=self.successes,
            nbad=self.population - self.successes,
            nsample=self.draws,
            size=size,
        )

    @property
    def mean(self) -> float:
        r"""Mean $n K / N$."""
        return self.draws * self.successes / self.population

    @property
    def var(self) -> float:
        r"""Variance $n \frac{K}{N} (1 - \frac{K}{N}) \frac{N - n}{N - 1}$."""
        if self.population == 1:
            return 0.0
        share = self.successes / self.population
        left = (self.population - self.draws) / (self.population - 1)
        return self.draws * share * (1 - share) * left

    @property
    def median(self) -> float:
        """Exact median, the smallest count with `cdf >= 1/2`."""
        return float(self.quantile(0.5))

    @property
    def mode(self) -> int:
        r"""Mode $\lfloor (n + 1)(K + 1) / (N + 2) \rfloor$.

        When that fraction is a whole number, both it and the count below it are
        modes. The larger one is returned.
        """
        return (self.draws + 1) * (self.successes + 1) // (self.population + 2)

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        r"""The counts from $\max(0, n + K - N)$ to $\min(n, K)$."""
        low = max(0, self.draws + self.successes - self.population)
        return np.int_(low), np.int_(min(self.draws, self.successes))

    def pdf(self, arange: NDArray[np.int_]) -> NDArray[np.float64]:  # ty: ignore[lost-keyword-for-regular-parameter]
        """Return the probability mass $P(X = k)$ at each whole number $k$ in `arange`."""
        return scipy.stats.hypergeom.pmf(arange, **self._scipy_params())

    # scipy's hypergeom returns nan between whole numbers, so round down first.

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return super().cdf(np.floor(x))

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function $P(X > x)$ at each point of `x`."""
        return super()._sf(np.floor(x))

    def _as_categorical(self) -> Categorical | None:
        """Return the same distribution as a `Categorical`, or None if it has too many counts to list."""
        low, high = self.support
        if high - low >= MAX_PAIRS:
            return None
        counts = np.arange(low, high + 1)
        mass = self.pdf(counts)
        return Categorical(dict(zip(counts.tolist(), (mass / mass.sum()).tolist(), strict=True)))

    def __add__(self, other: Any) -> Any:
        """Return `self + other`, exact for a finite table or a whole number."""
        table = self._as_categorical()
        exact = None if table is None else table._combine(other, np.add)
        return super().__add__(other) if exact is None else exact

    def __sub__(self, other: Any) -> Any:
        """Return `self - other`, exact for a finite table or a whole number."""
        table = self._as_categorical()
        exact = None if table is None else table._combine(other, np.subtract)
        return super().__sub__(other) if exact is None else exact

    def __mul__(self, other: Any) -> Any:
        """Return `self * other`, exact for a finite table or a whole number."""
        table = self._as_categorical()
        exact = None if table is None else table._combine(other, np.multiply)
        return super().__mul__(other) if exact is None else exact

    def __neg__(self) -> Any:
        """Return `-self`, with every count negated."""
        table = self._as_categorical()
        return super().__neg__() if table is None else -table
