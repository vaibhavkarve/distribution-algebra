#!/usr/bin/env python3
r"""The Negative Binomial distribution, the failures before the $r$-th success.

Repeat independent yes-or-no trials, each a success with probability $p$, until
the $r$-th success. The number of failures before then is Negative Binomial, with
probability mass function

$$
P(X = k) = \binom{k + r - 1}{k} p^r (1 - p)^k, \qquad k = 0, 1, 2, \dots,
$$

mean $r(1 - p) / p$ and variance $r(1 - p) / p^2$. The formula also makes sense
for a shape $r$ that is not a whole number, which gives a count whose variance is
larger than its mean (an overdispersed Poisson), so any $r > 0$ is allowed.

This library counts failures, not trials, as numpy and scipy do. The number of
trials up to and including the $r$-th success is $X + r$.

The Geometric distribution, the failures before the first success, is
$\mathrm{NegBin}(1, p)$, which is what `Geometric` returns. Negative Binomial is
the discrete counterpart of Gamma, as Geometric is of Exponential.

Exact rules, for independent operands:

* $\mathrm{NegBin}(r_1, p) + \mathrm{NegBin}(r_2, p) = \mathrm{NegBin}(r_1 + r_2, p)$
  when both have the same $p$. So the sum of $r$ independent $\mathrm{Geom}(p)$ is
  $\mathrm{NegBin}(r, p)$.
* With `minimum`, $\min\bigl(\mathrm{Geom}(p_1), \mathrm{Geom}(p_2)\bigr) = \mathrm{Geom}\bigl(1 - (1 - p_1)(1 - p_2)\bigr)$.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import exp, floor, log
from typing import Any, Self

import attr
import numpy as np
import scipy
import scipy.special
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.fitting import (
    Fit,
    Method,
    check_moments,
    maximize,
    mean_var,
    prepare,
    require_whole,
    summarize,
)


@attr.frozen(kw_only=True)
class NegativeBinomial(UnivariateDistribution[np.int_]):
    r"""Negative Binomial distribution: failures before the $r$-th success.

    Params:
       r: the number of successes to wait for, $r > 0$. It need not be a whole
          number.
       p: probability that a single trial succeeds, $0 < p \le 1$.

    Example:
       ```python
       from distribution_algebra import NegativeBinomial

       # A sales rep closes each call with probability 0.2 and needs 3 sales.
       # The number of failed calls before the third sale:
       failed = NegativeBinomial(r=3, p=0.2)

       # The next 2 sales at the same close rate add up exactly: NegativeBinomial(5, 0.2).
       total = failed + NegativeBinomial(r=2, p=0.2)
       ```
    """

    r: float = attr.field(validator=attr.validators.gt(0.0))
    p: float = attr.field(validator=[attr.validators.gt(0.0), attr.validators.le(1.0)])

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.int_]:
        """Draw `size` independent failure counts."""
        return resolve_rng(rng).negative_binomial(n=self.r, p=self.p, size=size)

    @property
    def mean(self) -> float:
        """Mean $r(1 - p) / p$."""
        return self.r * (1 - self.p) / self.p

    @property
    def var(self) -> float:
        """Variance $r(1 - p) / p^2$."""
        return self.r * (1 - self.p) / self.p**2

    @property
    def median(self) -> float:
        """Exact median, the smallest `k` with `cdf(k) >= 1/2`."""
        return float(self.quantile(0.5))

    @property
    def mode(self) -> int:
        r"""Mode $\lfloor (r - 1)(1 - p) / p \rfloor$ for $r > 1$, else $0$.

        When $(r - 1)(1 - p) / p$ is a whole number above $0$, both it and the
        value below it are modes; the larger one is returned.
        """
        return floor(max(self.r - 1, 0.0) * (1 - self.p) / self.p)

    @property
    def support(self) -> tuple[np.int_, np.int_]:
        """The whole numbers from 0 up, with the largest integer standing in for infinity."""
        return np.int_(0), np.int_(np.iinfo(np.int_).max)

    def pdf(self, arange: NDArray[np.int_]) -> NDArray[np.float64]:  # type: ignore
        """Return the probability mass $P(X = k)$ at each whole number $k$ in `arange`."""
        return scipy.stats.nbinom.pmf(arange, n=self.r, p=self.p)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return scipy's exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return np.asarray(scipy.stats.nbinom.cdf(x, n=self.r, p=self.p), dtype=np.float64)

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return scipy's exact survival function $P(X > x)$, accurate far into the upper tail."""
        return np.asarray(scipy.stats.nbinom.sf(x, n=self.r, p=self.p), dtype=np.float64)

    def _isf(self, q: float) -> float:
        """Return scipy's exact inverse survival function at `q`."""
        return float(scipy.stats.nbinom.isf(q, n=self.r, p=self.p))

    def _ppf(self, q: float) -> float:
        """Return scipy's exact inverse CDF at `q`."""
        # scipy returns -1 at q = 0 and inf at q = 1; `quantile` clips both to the support.
        return float(scipy.stats.nbinom.ppf(q, n=self.r, p=self.p))

    def __add__(self, other: Any) -> Any:
        r"""Return `self + other`.

        Two independent Negative Binomials with the same success probability add
        exactly, $\mathrm{NegBin}(r_1, p) + \mathrm{NegBin}(r_2, p) = \mathrm{NegBin}(r_1 + r_2, p)$.
        Anything else, including different $p$, falls back to sampling.
        """
        match other:
            case NegativeBinomial(r=r2, p=p2) if self.p == p2:
                return NegativeBinomial(r=self.r + r2, p=self.p)
            case _:
                return super().__add__(other)

    @classmethod
    def fit(
        cls, data: ArrayLike, *, weights: ArrayLike | None = None, method: Method = "mle"
    ) -> Fit[NegativeBinomial]:
        """Fit a Negative Binomial to counts that vary more than a Poisson would allow.

        Maximum likelihood searches for the `r` that maximises the likelihood, with
        `p` set so that the mean matches the data's. The method of moments matches
        the mean and variance.

        Params:
           data: the observed counts, whole numbers from 0 up.
           weights: how much each count matters. Defaults to equal weights.
           method: `"mle"` or `"moments"`.

        Raises:
           ValueError: if there is no data, a value is not a whole number from 0 up,
              the weights are invalid, or the variance of the counts does not exceed
              their mean (use `Poisson.fit` for those).
        """
        x, w = prepare(data, weights)
        require_whole(x)
        mean, var = mean_var(x, w)
        if method == "moments":
            return summarize(cls.from_moments(mean, var), x, w, discrete=True)
        if not var > mean:
            raise ValueError("The counts are not spread out more than a Poisson; use Poisson.fit.")
        constant = float(np.sum(w * (scipy.special.gammaln(x + 1))))

        def neg_log_likelihood(theta: NDArray[np.float64]) -> float:
            """Return minus the average log-likelihood for `r = exp(theta[0])` and the matching `p`."""
            r = np.exp(theta[0])
            p = r / (r + mean)
            value = -np.sum(
                w * (scipy.special.gammaln(x + r) - scipy.special.gammaln(r))
            ) + constant - r * np.log(p) - mean * np.log1p(-p)
            return float(value) if np.isfinite(value) else float("inf")

        # Start where the method of moments puts r.
        (log_r,) = maximize(neg_log_likelihood, [log(mean**2 / (var - mean))])
        r = exp(log_r)
        return summarize(cls(r=r, p=r / (r + mean)), x, w, discrete=True)

    @classmethod
    def from_moments(cls, mean: float, var: float) -> Self:
        """Return the Negative Binomial with the given mean and variance.

        Raises:
           ValueError: if the mean is not positive or the variance does not exceed it.
        """
        check_moments(mean, var)
        if not 0 < mean < var:
            raise ValueError(
                f"A Negative Binomial needs 0 < mean < var, got {mean=}, {var=}."
            )
        return cls(r=mean**2 / (var - mean), p=mean / var)
