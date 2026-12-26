#!/usr/bin/env python3
r"""The Categorical distribution, a whole number drawn from a finite list with given odds.

`Categorical({1: 0.5, 2: 0.3, 5: 0.2})` is the number 1 with probability 0.5, 2
with probability 0.3 and 5 with probability 0.2. The keys are whole numbers, the
values are their probabilities, and the probabilities must add up to 1. Zero
probabilities are dropped. `Die(sides)` is the fair die with the faces
$1, \dots, \text{sides}$, such as `Die(6)`. A die with unusual faces, like the
Sicherman and Efron dice, is `Categorical` with repeated faces counted by their
probability: a face that appears twice on six faces has probability $1/3$.

Every quantity is exact: the mass function, the cumulative distribution function,
the quantiles, the mean and the variance.

Exact rules, for independent operands:

* The sum, difference or product of two Categoricals is the Categorical you get
  by listing every pair of outcomes. The sum of two dice is the triangular
  distribution on $2, \dots, 12$.
* The minimum or maximum of two Categoricals, or of a Categorical and a whole
  number, is a Categorical (see `distribution_algebra.minimum`).
* A `Hypergeometric` counts as the Categorical with its probabilities in all of these.
* Adding or subtracting a whole number, multiplying by a whole number, negating
  and `abs` give a Categorical.

Every other operation, including a Categorical with another kind of
distribution and any non-whole number, falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import attr
import numpy as np
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.fitting import (
    Fit,
    prepare,
    require_whole,
    summarize,
)

# Pairing every outcome of two Categoricals needs a table of this many entries. Beyond
# it the operation is sampled instead of listed.
MAX_PAIRS = 1_000_000


def _clean(pmf: Mapping[int, float]) -> tuple[tuple[int, float], ...]:
    """Return `pmf` as `(value, probability)` pairs: sorted, without zeros, adding up to 1.

    Raises:
       ValueError: if the probabilities are negative or do not add up to 1.
    """
    pairs = sorted((int(value), float(p)) for value, p in pmf.items() if p != 0)
    total = sum(p for _, p in pairs)
    if any(p < 0 for _, p in pairs) or not np.isclose(total, 1.0, rtol=0, atol=1e-9):
        raise ValueError(
            f"probabilities must be non-negative and add up to 1, but they add up to {total}."
        )
    if abs(total - 1.0) > 1e-12:
        pairs = [(value, p / total) for value, p in pairs]
    return tuple(pairs)


@attr.frozen
class Categorical(UnivariateDistribution[np.int_]):
    r"""A whole number from a finite list, each with its own probability.

    Params:
       pmf: maps each possible outcome, a whole number, to its probability. The
          probabilities must be non-negative and add up to 1.

    Example:
       ```python
       from distribution_algebra import Categorical

       # A loaded die: 6 comes up half the time, the other faces share the rest.
       loaded = Categorical({1: 0.1, 2: 0.1, 3: 0.1, 4: 0.1, 5: 0.1, 6: 0.5})

       # Two rolls add up exactly, by listing all 36 pairs of faces.
       two_rolls = loaded + Categorical(dict(loaded.pmf))
       ```
    """

    pmf: tuple[tuple[int, float], ...] = attr.field(converter=_clean)

    def __repr__(self) -> str:
        """Show the outcomes and their probabilities as a dict."""
        return f"Categorical({dict(self.pmf)})"

    @property
    def values(self) -> NDArray[np.int_]:
        """The possible outcomes, in increasing order."""
        return np.array([value for value, _ in self.pmf], dtype=np.int_)

    @property
    def probabilities(self) -> NDArray[np.float64]:
        """The probability of each outcome in `values`."""
        return np.array([p for _, p in self.pmf], dtype=np.float64)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        """Draw `size` independent outcomes."""
        return resolve_rng(rng).choice(self.values, size=size, p=self.probabilities)

    @property
    def mean(self) -> float:
        r"""Mean $\sum_k k\, P(X = k)$."""
        return float(self.values @ self.probabilities)

    @property
    def var(self) -> float:
        r"""Variance $\sum_k (k - \mu)^2 P(X = k)$."""
        return float(((self.values - self.mean) ** 2) @ self.probabilities)

    @property
    def median(self) -> float:
        """Exact median, the smallest outcome with `cdf >= 1/2`."""
        return self._ppf(0.5)

    @property
    def mode(self) -> int:
        """The most likely outcome. The smallest one if several tie."""
        return int(self.values[np.argmax(self.probabilities)])

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        """The smallest and largest possible outcome."""
        values = self.values
        return values[0], values[-1]

    def pdf(self, arange: NDArray[np.int_]) -> NDArray[np.float64]:  # ty: ignore[lost-keyword-for-regular-parameter]
        """Return the probability mass $P(X = k)$ at each whole number $k$ in `arange`."""
        values = self.values
        index = np.minimum(np.searchsorted(values, arange), len(values) - 1)
        return np.where(values[index] == arange, self.probabilities[index], 0.0)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        cumulative = np.append(0.0, np.cumsum(self.probabilities))
        cumulative[-1] = 1.0
        return np.asarray(cumulative[np.searchsorted(self.values, x, side="right")])

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function $P(X > x)$, summing the upper tail directly."""
        upper = np.append(np.cumsum(self.probabilities[::-1])[::-1], 0.0)
        return np.asarray(upper[np.searchsorted(self.values, x, side="right")])

    def _ppf(self, q: float) -> float:
        """Return the smallest outcome whose cdf is at least `q`."""
        if q >= 1:
            return float(self.values[-1])
        cumulative = np.cumsum(self.probabilities)
        # Rounding can leave the last cumulative sum a hair below a q that is below 1.
        index = min(int(np.searchsorted(cumulative, q, side="left")), len(cumulative) - 1)
        return float(self.values[index])

    def _isf(self, q: float) -> float:
        """Return the smallest outcome whose survival function is at most `q`."""
        upper = np.cumsum(self.probabilities[::-1])[::-1]
        survival_at_outcome = np.append(upper[1:], 0.0)
        index = np.searchsorted(-survival_at_outcome, -q, side="left")
        return float(self.values[index])

    def _combine(self, other: Any, operation: Callable[[Any, Any], Any]) -> Any:
        """Return `operation(self, other)` for independent `self` and `other`, or None.

        `other` is a Categorical, a Hypergeometric or a whole number. Every pair of outcomes is listed,
        with the product of their probabilities, and equal results are merged. Returns
        None when `other` is anything else, or when the table of pairs would be too
        large to list.
        """
        # Imported here because `hypergeometric` imports this module.
        from distribution_algebra.hypergeometric import Hypergeometric

        if isinstance(other, Hypergeometric):
            other = other._as_categorical()
        match other:
            case Categorical():
                pass
            case int():
                other = Categorical({other: 1.0})
            case _:
                return None
        if len(self.pmf) * len(other.pmf) > MAX_PAIRS:
            return None
        results = operation(
            np.asarray(self.values)[:, None], np.asarray(other.values)[None, :]
        ).ravel()
        weights = np.outer(self.probabilities, other.probabilities).ravel()
        return _merge(results, weights)

    def __add__(self, other: Any) -> Any:
        """Return `self + other`, exact for a Categorical or a whole number."""
        exact = self._combine(other, np.add)
        return super().__add__(other) if exact is None else exact

    def __sub__(self, other: Any) -> Any:
        """Return `self - other`, exact for a Categorical or a whole number."""
        exact = self._combine(other, np.subtract)
        return super().__sub__(other) if exact is None else exact

    def __mul__(self, other: Any) -> Any:
        """Return `self * other`, exact for a Categorical or a whole number."""
        exact = self._combine(other, np.multiply)
        return super().__mul__(other) if exact is None else exact

    def __neg__(self) -> Any:
        """Return `-self`, with every outcome negated."""
        return _merge(-self.values, self.probabilities)

    def __abs__(self) -> Any:
        """Return `abs(self)`, with outcomes of opposite sign merged.

        A variable that is never negative is its own absolute value.
        """
        if self.values[0] >= 0:
            return self
        return _merge(np.abs(self.values), self.probabilities)


    @classmethod
    def fit(cls, data: ArrayLike, *, weights: ArrayLike | None = None) -> Fit[Categorical]:
        """Fit a Categorical to whole-number data: each value gets its weighted frequency.

        This is the maximum likelihood estimate.

        Params:
           data: the observed whole numbers.
           weights: how much each value counts. Defaults to equal weights.

        Raises:
           ValueError: if there is no data, a value is not a whole number, or the
              weights are invalid.
        """
        x, w = prepare(data, weights)
        require_whole(x, low=-np.inf)
        values, inverse = np.unique(x, return_inverse=True)
        frequencies = np.bincount(inverse.ravel(), weights=w)
        pmf = {int(v): float(f) for v, f in zip(values, frequencies, strict=True)}
        return summarize(cls(pmf), x, w, discrete=True)


def _merge(values: NDArray[np.int_], weights: NDArray[np.float64]) -> Categorical:
    """Return the Categorical that gives `values[i]` the total of the `weights` for it."""
    unique, inverse = np.unique(values, return_inverse=True)
    totals = np.bincount(inverse.ravel(), weights=weights)
    return Categorical(dict(zip(unique.tolist(), totals.tolist(), strict=True)))


def Die(sides: int = 6) -> Categorical:  # noqa: N802 (a constructor, named like a class)
    r"""Return a fair die: each of the faces $1, \dots, \text{sides}$ is equally likely.

    This is a `Categorical`, not a class of its own.

    Params:
       sides: the number of faces, at least 1. The default is the usual six.

    Example:
       ```python
       from distribution_algebra import Die, maximum

       # Roll twice and keep the higher result ("advantage"): the mean is 161/36.
       advantage = maximum(Die(20), Die(20))
       ```
    """
    return Categorical({face: 1 / sides for face in range(1, sides + 1)})
