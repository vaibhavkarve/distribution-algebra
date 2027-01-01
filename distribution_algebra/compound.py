#!/usr/bin/env python3
r"""Random sums: the total of a random number of independent terms.

`random_sum(count=N, summand=X)` is $S = X_1 + \dots + X_N$, where $N$ is the `count` and
the $X_i$ are independent copies of `summand`, independent of $N$. This is the aggregate-loss
model: the number of claims in a year times the size of each claim.

```python
from distribution_algebra import Gamma, Poisson, random_sum

# About 12 claims a year, each averaging 5 000 with a standard deviation of 2 500.
claims = Gamma(shape=4.0, scale=1250.0)
yearly_loss = random_sum(count=Poisson(lam=12), summand=claims)
yearly_loss.mean  # 60000.0, exact.
yearly_loss.var   # 375000000.0, exact.
```

The mean and variance are always exact, by the laws of total expectation and total
variance:

$$
E[S] = E[N]\,E[X], \qquad \mathrm{Var}(S) = E[N]\,\mathrm{Var}(X) + \mathrm{Var}(N)\,E[X]^2.
$$

Exact rules, for a `count` and a `summand` that are independent:

* **Thinning.** A count of $\mathrm{Pois}(\lambda)$, $\mathrm{Bin}(n, p)$ or
  $\mathrm{NegBin}(r, p)$ of Bernoulli($q$) terms, which keeps each counted event with
  probability $q$, is
  $\mathrm{Pois}(\lambda q)$, $\mathrm{Bin}(n, pq)$ or $\mathrm{NegBin}\bigl(r, p / (p + q(1 - p))\bigr)$.
* **Finite counts of whole numbers.** When the count has a largest value, such as
  `Binomial`, `PoissonBinomial` or `Categorical`, and the summand is a `Categorical` or `Hypergeometric`,
  the sum is a `Categorical`, found by convolving the summand's mass function with
  itself $k$ times and weighting by $P(N = k)$. This is exact as long as the table of
  possible totals has at most 10 000 entries.

Every other pair is a `RandomSum`, computed without sampling where it can be:

```python
from distribution_algebra import Lognormal, P, Poisson, random_sum

loss = random_sum(count=Poisson(lam=3), summand=Lognormal(mean=20_000, var=15_000**2))
loss.quantile(0.95)  # The same on every run, with no seed.
loss.error_bound     # The cdf is within this of the true cdf, everywhere.
loss.atom_at_zero    # P(N = 0), a year with no claims.
P(loss > 100_000)
```

Its `cdf`, `pdf`, `quantile`, `ci` and `median` come from a series of named n-fold sums or
from an FFT on a grid (see `distribution_algebra.compound_grid`), and its mean and
variance are exact. When a count that can be zero has continuous terms, the sum has an
atom at zero as well as a density, so a `Geometric` number of `Exponential` terms is not
`Exponential`. When neither method meets `Config.numeric_tolerance`, the better of them
is used with its larger `error_bound`. When that is no better than a sample, for example
for a very heavy-tailed summand with no named n-fold sum, `error_bound` is None and these
results come from a sample. Arithmetic on a random sum, such as adding a number, also
uses the sample.

The mathematics is under
[random sums](mathematical-theory.md#random-sums).
"""

from __future__ import annotations

from functools import cached_property
from math import inf
from typing import Any

import attr
import numpy as np
from numpy.typing import NDArray

from distribution_algebra.binomial import Binomial
from distribution_algebra.categorical import Categorical
from distribution_algebra.compound_grid import Lattice, Series, solve
from distribution_algebra.config import Config
from distribution_algebra.distribution import (
    UnivariateDistribution,
    VectorizedDistribution,
    _check_quantile,
    _tail,
)
from distribution_algebra.hypergeometric import Hypergeometric
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.numeric import _sampling_error
from distribution_algebra.poisson import Poisson

# A finite count of Categoricals is listed exactly if the possible totals take at most
# this many entries.
_MAX_TABLE = 10_000
# Sampling a random sum draws this many terms at most, in total.
_MAX_DRAWS = 100_000_000


@attr.frozen(eq=False)
class RandomSum(VectorizedDistribution[Any]):
    """The total of a random number of independent terms, with no named distribution.

    You get one from `random_sum`; you don't need to create it yourself. It is also a
    `VectorizedDistribution`, so arithmetic on it uses its sample.

    Params:
       sample: a sample of the totals, used by operations that have no other rule.
       is_continuous: whether the terms are continuous.
       count: the distribution of the number of terms.
       summand: the distribution of each term.
    """

    count: UnivariateDistribution[Any] = attr.field(kw_only=True)
    summand: UnivariateDistribution[Any] = attr.field(kw_only=True)
    # The `Config` settings in force when the sum was made.
    _tolerance: float = attr.field(factory=lambda: Config.numeric_tolerance, repr=False)
    _grid_points: int = attr.field(factory=lambda: Config.grid_points, repr=False)
    _tail_probability: float = attr.field(factory=lambda: Config.tail_probability, repr=False)

    @cached_property
    def _law(self) -> Series | Lattice | None:
        """The computed distribution, made on first use, or None if only sampled."""
        return solve(
            self.count,
            self.summand,
            tolerance=self._tolerance,
            grid_points=self._grid_points,
            tail=self._tail_probability,
            sampling_error=_sampling_error(len(self.sample)),
        )

    @property
    def error_bound(self) -> float | None:
        """The most by which `cdf` can differ from the true cdf, or None if sampled."""
        return None if self._law is None else self._law.error_bound

    @property
    def atom_at_zero(self) -> float:
        r"""$P(N = 0)$, the chance that there are no terms, so the total is exactly 0.

        A discrete sum can also be 0 through its terms; use `pdf(0)` for all of $P(S = 0)$.
        """
        return float(self.count.pdf(np.array([0]))[0])

    @property
    def mean(self) -> np.float64:
        r"""The exact mean $E[N]\,E[X]$."""
        count_mean: float = self.count.mean  # ty: ignore[missing-attribute]
        term_mean: float = self.summand.mean  # ty: ignore[missing-attribute]
        return np.float64(count_mean * term_mean)

    @property
    def var(self) -> np.float64:
        r"""The exact variance $E[N]\,\mathrm{Var}(X) + \mathrm{Var}(N)\,E[X]^2$."""
        count_mean: float = self.count.mean  # ty: ignore[missing-attribute]
        count_var: float = self.count.var  # ty: ignore[missing-attribute]
        term_mean: float = self.summand.mean  # ty: ignore[missing-attribute]
        term_var: float = self.summand.var  # ty: ignore[missing-attribute]
        return np.float64(count_mean * term_var + count_var * term_mean**2)

    @property
    def std(self) -> np.float64:
        """The square root of `var`."""
        return np.float64(np.sqrt(self.var))

    @property
    def support(self) -> tuple[float, float]:
        """The smallest and largest values the sum can take."""
        fewest, most = (float(end) for end in self.count.support)
        # The largest integer stands for "no upper limit".
        if most >= np.iinfo(np.int_).max:
            most = inf
        smallest, largest = (float(end) for end in self.summand.support)
        low = (fewest if smallest > 0 else most) * smallest if smallest else 0.0
        high = (most if largest > 0 else fewest) * largest if largest else 0.0
        return low, high

    @property
    def median(self) -> np.float64:
        """The median, from `quantile`."""
        return self.quantile(0.5)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(S \le x)$ at each point of `x`, within `error_bound`.

        Params:
           x: a number or an array of points.
        """
        return self._probability(x, upper=False)

    def _sf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(S > x)$ at each point of `x`, keeping small upper tails accurate."""
        return self._probability(x, upper=True)

    def _probability(self, x: Any, *, upper: bool) -> NDArray[np.float64]:
        r"""Return $P(S > x)$ if `upper`, else $P(S \le x)$."""
        law = self._law
        if law is None:
            sampled = super().cdf(x)
            return 1.0 - sampled if upper else sampled
        points = np.asarray(x, dtype=np.float64)
        low, high = self.support
        result = np.minimum(law.probability(points, upper=upper), 1.0)
        result = np.where(points >= high, float(not upper), result)
        return np.where(points < low, float(upper), result)

    def pdf(self, linspace: Any) -> NDArray[np.float64]:
        """Return the density (or, for a discrete sum, the mass) at each point.

        A sum of continuous terms also has `atom_at_zero`, which is not part of the
        density.

        Params:
           linspace: a number or an array of points.

        Raises:
           ValueError: if the sum could not be computed within the tolerance, so only a
              sample of it is known.
        """
        law = self._law
        if law is None:
            raise ValueError(
                "This random sum could not be computed within Config.numeric_tolerance, so "
                "it has no pdf. Raise the tolerance or Config.grid_points with config_context."
            )
        points = np.asarray(linspace, dtype=np.float64)
        low, high = self.support
        return np.where((points < low) | (points > high), 0.0, law.density(points))

    def quantile(self, q: float) -> np.float64:
        """Return the `q`-th quantile: the smallest value with at least `q` below it.

        Its accuracy in probability is `error_bound`, so quantiles of probabilities
        closer than that to 0 or 1 are rough.

        Params:
           q: probability in the closed interval [0, 1].

        Raises:
           ValueError: if `q` is outside [0, 1].
        """
        if self._law is None:
            return super().quantile(q)
        _check_quantile(q)
        low, high = self.support
        if q in (0, 1):
            return np.float64(high if q else low)

        def reached(x: float) -> bool:
            """Return True if at least `q` of the probability is at or below `x`."""
            # The smaller tail is the more accurate one.
            if q > 0.5:
                return bool(self._sf(x) <= 1 - q)
            return bool(self.cdf(x) >= q)

        if self.is_continuous and reached(0.0):
            below = 1 - float(self._sf(0.0)) - self.atom_at_zero
            if below < q:
                return np.float64(0.0)
        # Widen a bracket around the mean until it holds the quantile.
        width = float(self.std) if 0 < self.std < np.inf else 1.0
        middle = float(self.mean) if np.isfinite(self.mean) else 0.0
        left, right = max(middle - width, low - 1), min(middle + width, high)
        while left >= low and reached(left):
            left, width = max(left - width, low - 1), 2 * width
        while right < high and not reached(right):
            right, width = min(right + width, high), 2 * width
        if not self.is_continuous:
            left, right = np.floor(left), np.ceil(right)
        while right - left > (1e-12 * max(1.0, abs(right)) if self.is_continuous else 1):
            half = (left + right) / 2 if self.is_continuous else np.floor((left + right) / 2)
            if reached(half):
                right = half
            else:
                left = half
        return np.float64(right)

    def ci(self, level: float = 0.95) -> tuple[np.float64, np.float64]:
        """Return the central (equal-tailed) interval holding `level` of the probability.

        Params:
           level: coverage probability in the open interval (0, 1).

        Raises:
           ValueError: if `level` is outside (0, 1).
        """
        tail = _tail(level)
        return self.quantile(tail), self.quantile(1.0 - tail)


def _thinned(count: UnivariateDistribution[Any], summand: UnivariateDistribution[Any]) -> Any:
    """Return the sum of `count` Bernoulli `summand`s as a named distribution, or None."""
    if not (isinstance(summand, Binomial) and summand.n == 1):
        return None
    q = summand.p
    match count:
        case Poisson() if q > 0:
            return Poisson(lam=count.lam * q)
        case Binomial():
            return Binomial(n=count.n, p=count.p * q)
        case NegativeBinomial():
            return NegativeBinomial(r=count.r, p=count.p / (count.p + q * (1 - count.p)))
        case _:
            return None


def _convolved(count: UnivariateDistribution[Any], summand: UnivariateDistribution[Any]) -> Any:
    """Return the sum of `count` whole-number `summand`s as a `Categorical`, or None."""
    if isinstance(summand, Hypergeometric):
        summand = summand._as_categorical() or summand
    if not isinstance(summand, Categorical):
        return None
    largest_count = int(count.support[1])  # The largest integer if unbounded.
    smallest, biggest = int(summand.values[0]), int(summand.values[-1])
    span = biggest - smallest
    if largest_count * max(span, 1) >= _MAX_TABLE:
        return None
    count_mass = count.pdf(np.arange(largest_count + 1))
    term_mass = np.zeros(span + 1)
    term_mass[summand.values - smallest] = summand.probabilities
    total: dict[int, float] = {}
    power = np.ones(1)
    for k in range(largest_count + 1):
        for index, mass in enumerate(power):
            value = k * smallest + index
            total[value] = total.get(value, 0.0) + float(count_mass[k]) * float(mass)
        power = np.convolve(power, term_mass)
    return Categorical(total)


def _sampled(count: UnivariateDistribution[Any], summand: UnivariateDistribution[Any]) -> RandomSum:
    """Return the random sum as a `RandomSum`, with a sample of it.

    Raises:
       ValueError: if the sample would need more than 100 million draws of the summand.
    """
    size = Config.sample_size
    numbers = count.draw(size)
    draws = int(numbers.sum())
    if draws > _MAX_DRAWS:
        raise ValueError(
            f"A random sum of {size} samples needs {draws} draws of the summand, more than "
            f"{_MAX_DRAWS}. Lower the sample size with `config_context(sample_size=...)`."
        )
    terms: NDArray[Any] = summand.draw(draws)
    owner = np.repeat(np.arange(size), numbers)
    totals = np.bincount(owner, weights=terms, minlength=size)
    if summand.is_continuous:
        sample = totals.astype(np.float64)
    else:
        sample = np.rint(totals).astype(np.int_)
    return RandomSum(
        sample=sample, is_continuous=summand.is_continuous, count=count, summand=summand
    )


def random_sum(*, count: UnivariateDistribution[Any], summand: UnivariateDistribution[Any]) -> Any:
    r"""Return the distribution of $X_1 + \dots + X_N$ for a random number $N$ of terms.

    Params:
       count: the distribution of $N$, a discrete distribution on the whole numbers
          from 0 up.
       summand: the distribution of each $X_i$. Every summand is an independent copy, and
          all are independent of `count`.

    Raises:
       ValueError: if `count` is continuous or can be negative, or if sampling would
          need more than 100 million draws of `summand`.

    Example:
       ```python
       from distribution_algebra import Binomial, Poisson, random_sum

       # Each of a Poisson number of visitors buys with probability 0.1.
       random_sum(count=Poisson(lam=50), summand=Binomial(n=1, p=0.1))  # Poisson(5), exact.
       ```
    """
    if count.is_continuous or count.support[0] < 0:
        raise ValueError(f"The count must be a distribution on 0, 1, 2, ..., not {count!r}.")
    for exact in (_thinned, _convolved):
        result = exact(count, summand)
        if result is not None:
            return result
    return _sampled(count, summand)
