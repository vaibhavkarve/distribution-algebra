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

Every other pair is sampled: draw $N$, then add up $N$ draws of the summand. The result
is a `VectorizedDistribution` that still reports the exact mean and variance. A count
that can be zero has an atom at zero, so a `Geometric` number of `Exponential` terms is
sampled, not `Exponential`.

The mathematics is under
[random sums](mathematical-theory.md#random-sums).
"""

from __future__ import annotations

from typing import Any

import attr
import numpy as np
from numpy.typing import NDArray

from distribution_algebra.binomial import Binomial
from distribution_algebra.categorical import Categorical
from distribution_algebra.config import Config
from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution
from distribution_algebra.hypergeometric import Hypergeometric
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.poisson import Poisson

# A finite count of Categoricals is listed exactly if the possible totals take at most
# this many entries.
_MAX_TABLE = 10_000
# Sampling a random sum draws this many terms at most, in total.
_MAX_DRAWS = 100_000_000


@attr.frozen(eq=False)
class RandomSum(VectorizedDistribution[Any]):
    """A sampled random sum that reports the exact mean and variance.

    Params:
       sample: the sampled totals.
       is_continuous: whether the terms are continuous.
       exact_mean: the exact mean of the random sum.
       exact_var: the exact variance of the random sum.
    """

    exact_mean: float = attr.field(kw_only=True, eq=False)
    exact_var: float = attr.field(kw_only=True, eq=False)

    @property
    def mean(self) -> np.float64:
        r"""The exact mean $E[N]\,E[X]$."""
        return np.float64(self.exact_mean)

    @property
    def var(self) -> np.float64:
        r"""The exact variance $E[N]\,\mathrm{Var}(X) + \mathrm{Var}(N)\,E[X]^2$."""
        return np.float64(self.exact_var)

    @property
    def std(self) -> np.float64:
        """The square root of `var`."""
        return np.float64(np.sqrt(self.exact_var))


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
    """Return a sample of the random sum, with its exact mean and variance.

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
    count_mean, count_var = float(count.mean), float(count.var)  # ty: ignore[missing-attribute]
    term_mean, term_var = float(summand.mean), float(summand.var)  # ty: ignore[missing-attribute]
    mean = count_mean * term_mean
    var = count_mean * term_var + count_var * term_mean**2
    if summand.is_continuous:
        sample = totals.astype(np.float64)
    else:
        sample = np.rint(totals).astype(np.int_)
    return RandomSum(
        sample=sample, is_continuous=summand.is_continuous, exact_mean=mean, exact_var=var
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
