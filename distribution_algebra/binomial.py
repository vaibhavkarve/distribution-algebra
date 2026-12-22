#!/usr/bin/env python3
r"""The Binomial distribution, the number of successes in $n$ independent trials.

A Binomial variable with $n$ trials and success probability $p$ has
probability mass function

$$
P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \qquad k = 0, 1, \dots, n,
$$

mean $np$ and variance $np(1 - p)$. `Binomial(n=1, p=p)` is the Bernoulli
distribution.

Exact rules, for independent operands:

* $\mathrm{Bin}(n_1, p) + \mathrm{Bin}(n_2, p) = \mathrm{Bin}(n_1 + n_2, p)$ when both
  have the same $p$. With different probabilities the sum is a
  `PoissonBinomial`.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

import warnings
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
    mean_var,
    prepare,
    require_whole,
    summarize,
)


@attr.frozen(kw_only=True)
class Binomial(UnivariateDistribution[np.int_]):
    r"""Binomial distribution with $n$ trials and success probability $p$.

    Params:
       n: number of independent yes-or-no trials, $n \ge 0$.
       p: probability that a single trial succeeds, $0 \le p \le 1$.

    Example:
       ```python
       from distribution_algebra import Binomial

       # Each of 20 emails is opened with probability 0.3.
       opened = Binomial(n=20, p=0.3)

       # Another batch of 30 with the same open rate adds up exactly: Binomial(50, 0.3).
       both = opened + Binomial(n=30, p=0.3)
       ```
    """

    n: int = attr.field(validator=attr.validators.ge(0))
    p: float = attr.field(validator=[attr.validators.ge(0.0), attr.validators.le(1.0)])

    _scipy = scipy.stats.binom

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `binom` keyword arguments for these parameters."""
        return {"n": self.n, "p": self.p}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        """Draw `size` independent success counts."""
        return resolve_rng(rng).binomial(n=self.n, p=self.p, size=size)

    @property
    def mean(self) -> float:
        """Mean $np$."""
        return self.n * self.p

    @property
    def var(self) -> float:
        """Variance $np(1 - p)$."""
        return self.n * self.p * (1 - self.p)

    @property
    def median(self) -> float:
        r"""Exact median: the smallest $k$ with $P(X \le k) \ge 1/2$.

        `round(n * p)` is not always a median, so we use scipy's exact value instead.
        """
        return float(scipy.stats.binom.median(n=self.n, p=self.p))

    @property
    def mode(self) -> int:
        r"""Mode $\lfloor (n + 1) p \rfloor$.

        When $(n + 1) p$ is a whole number between 1 and $n$, both it and the
        value below it are modes; the larger one is returned. The edge cases
        $p = 0$ and $p = 1$ give $0$ and $n$.
        """
        np_plus_p: float = float((self.n + 1) * self.p)
        match np_plus_p:
            case 0:
                assert not self.p
                return 0
            case _ if np_plus_p == self.n + 1:
                assert self.p == 1
                return self.n
            case _:
                return floor(np_plus_p)

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        """The whole numbers that can happen: 0 to `n`, or only `n` if `p = 1`, or only 0 if `p = 0`."""
        return np.int_(self.n if self.p == 1 else 0), np.int_(0 if self.p == 0 else self.n)

    def pdf(self, arange: NDArray[np.int_]) -> NDArray[np.float64]:  # ty: ignore[lost-keyword-for-regular-parameter]
        """Return the probability mass $P(X = k)$ at each whole number $k$ in `arange`."""
        return scipy.stats.binom.pmf(k=arange, n=self.n, p=self.p)

    def _ppf(self, q: float) -> float:
        """Return the exact inverse CDF at `q`: the smallest `k` with `cdf(k) >= q`.

        scipy's `binom.ppf` is usually right and is used as a first guess. Far in a
        tail it can be off by one or more, and near `q = 1` with a tiny `p` it warns
        that it cannot bracket a root. So the guess is checked against the cdf, and
        when it fails the answer is found by bisection on the cdf instead. As for
        every distribution, `q = 1` gives the top of the support: `n`, or 0 if `p = 0`.
        """
        if q >= 1:
            return float(self.support[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            guess = scipy.stats.binom.ppf(q, n=self.n, p=self.p)
        k = int(np.clip(np.nan_to_num(guess), 0, self.n))
        if self.cdf(k) >= q and (k == 0 or self.cdf(k - 1) < q):
            return float(k)
        low, high = 0, self.n  # cdf(n) = 1 >= q, so the answer is in [low, high].
        while low < high:
            middle = (low + high) // 2
            if self.cdf(middle) >= q:
                high = middle
            else:
                low = middle + 1
        return float(low)

    def __add__(self, other: Any) -> Any:
        r"""Return `self + other`.

        Two independent Binomials with the same success probability add exactly,
        $\mathrm{Bin}(n_1, p) + \mathrm{Bin}(n_2, p) = \mathrm{Bin}(n_1 + n_2, p)$. Anything
        else falls back to sampling. With different $p$ the sum is a `PoissonBinomial`.
        """
        from distribution_algebra.poisson_binomial import PoissonBinomial  # noqa: PLC0415

        match other:
            case Binomial(n=n2, p=p2) if self.p == p2:
                return Binomial(n=self.n + n2, p=self.p)
            case Binomial() | PoissonBinomial():
                return PoissonBinomial((self.p,) * self.n) + other
            case _:
                return super().__add__(other)

    @classmethod
    def fit(
        cls,
        data: ArrayLike,
        n: int | None = None,
        *,
        weights: ArrayLike | None = None,
        max_tries: int = 10_000,
    ) -> Fit[Binomial]:
        """Fit a Binomial by maximum likelihood, estimating the number of tries if unknown.

        With `n` given, the estimate of `p` is the mean number of successes divided
        by `n`, which is also the method of moments estimate.

        Without `n`, every whole number of tries from the largest observation upward
        is tried, each with its best `p` (the mean divided by the tries), and the
        number of tries with the highest likelihood wins. This is ill-posed when the
        counts are few or `p` is small: many pairs fit almost equally well, and the
        likelihood can keep rising as the tries grow, which is a Poisson. In that
        case the fit raises an error instead of reporting an arbitrary `n`.

        Params:
           data: the observed numbers of successes, whole numbers from 0 to `n`.
           n: the number of tries behind each observation, at least 1. Leave it out
              to estimate it.
           weights: how much each observation counts. Defaults to equal weights.
           max_tries: the largest number of tries to search when `n` is left out.

        Raises:
           ValueError: if there is no data, a value is not a whole number from 0 to
              `n`, the weights are invalid, or `n` is less than 1. Without `n`, also
              if the counts are not less spread out than a Poisson (their variance is
              at least their mean), or the likelihood is still rising at `max_tries`.
        """
        if n is not None and n < 1:
            raise ValueError(f"The number of tries must be at least 1, got {n}.")
        x, w = prepare(data, weights)
        if n is None:
            n = _estimate_tries(x, w, max_tries)
        require_whole(x, high=n)
        return summarize(cls(n=n, p=float(np.sum(w * x)) / n), x, w, discrete=True)


_DECISIVE = 50.0
"""How far the total log-likelihood must fall below its best so far to stop searching."""


def _estimate_tries(x: NDArray[np.float64], w: NDArray[np.float64], max_tries: int) -> int:
    """Return the number of tries that maximises the likelihood of the counts `x`.

    Params:
       x: the observed counts.
       w: their weights, adding up to 1.
       max_tries: the largest number of tries to search.

    Raises:
       ValueError: if the counts are not less spread out than a Poisson, or the
          likelihood is still rising at `max_tries`.
    """
    require_whole(x)
    mean, var = mean_var(x, w)
    if not var < mean:
        raise ValueError(
            "The number of tries cannot be estimated: the counts are not less spread out "
            "than a Poisson. Give n, or use Poisson.fit."
        )
    lowest = max(int(x.max()), 1)
    values, inverse = np.unique(x, return_inverse=True)
    mass = np.bincount(inverse, weights=w)
    constant = float(np.sum(mass * scipy.special.gammaln(values + 1)))
    count = len(x)
    best_tries, best_value = lowest, -np.inf
    for tries in range(lowest, max_tries + 1):
        p = mean / tries
        value = (
            scipy.special.gammaln(tries + 1)
            - float(np.sum(mass * scipy.special.gammaln(tries - values + 1)))
            - constant
            + float(np.sum(mass * (scipy.special.xlogy(values, p) + scipy.special.xlog1py(tries - values, -p))))
        )
        if value > best_value:
            best_tries, best_value = tries, value
        elif count * (value - best_value) < -_DECISIVE:
            break
    if best_tries == max_tries:
        raise ValueError(
            f"The likelihood is still rising at {max_tries} tries, so the number of tries "
            "cannot be estimated. Give n, or use Poisson.fit."
        )
    return best_tries
