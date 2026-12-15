#!/usr/bin/env python3
r"""The Beta distribution, a continuous distribution on $[0, 1]$.

A Beta variable with shape parameters $\alpha, \beta > 0$ has density

$$
f(x) = \frac{x^{\alpha - 1} (1 - x)^{\beta - 1}}{B(\alpha, \beta)}, \qquad 0 \le x \le 1,
$$

It is the usual model for an unknown probability or proportion. After
$s$ successes and $f$ failures, starting from a flat prior, the belief
about the success rate is $\mathrm{Beta}(1 + s, 1 + f)$.

Exact rules:

* $1 - \mathrm{Beta}(\alpha, \beta) = \mathrm{Beta}(\beta, \alpha)$.

Every other operation falls back to Monte Carlo sampling.
"""

from math import exp, log, nan
from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution

# Natural log of 1e-20. Below this, Beta quantiles are given by a closed form.
_LOG_TINY = log(1e-20)

# Natural log of the smallest normal float: the bottom of the bisection in `Beta._ppf`.
_LOG_FLOAT_MIN = log(float(np.finfo(np.float64).tiny))

# A `betaincinv` answer is trusted when its cdf is within this relative error of `q`.
_PPF_TOLERANCE = 1e-9


@frozen(kw_only=True)
class Beta(UnivariateDistribution[np.float64]):
    r"""Beta distribution with shape parameters $\alpha$ and $\beta$.

    Params:
       alpha: the first shape parameter $\alpha > 0$. Larger values push mass
          towards 1.
       beta: the second shape parameter $\beta > 0$. Larger values push mass
          towards 0.

    Example:
       ```python
       from distribution_algebra import Beta

       # 8 of 10 visitors clicked. With a flat prior, the click rate is Beta(9, 3).
       rate = Beta(alpha=9, beta=3)

       # The rate of not clicking swaps the parameters: Beta(3, 9).
       no_click = 1 - rate
       ```
    """

    alpha: float = field(validator=validators.gt(0.0))
    beta: float = field(validator=validators.gt(0.0))

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Beta distribution."""
        return resolve_rng(rng).beta(a=self.alpha, b=self.beta, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density $f(x)$ at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.beta.pdf(
                x=linspace, a=self.alpha, b=self.beta
            ),
        )

    @property
    def mean(self) -> float:
        r"""Mean $\alpha / (\alpha + \beta)$."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def var(self) -> float:
        r"""Variance $\alpha\beta / \bigl((\alpha + \beta)^2 (\alpha + \beta + 1)\bigr)$."""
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
        """The closed interval $[0, 1]$."""
        return np.float64(0.0), np.float64(1.0)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return scipy's exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return np.asarray(
            scipy.stats.beta.cdf(x, a=self.alpha, b=self.beta),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return scipy's exact survival function $P(X > x)$, accurate far into the upper tail."""
        return np.asarray(
            scipy.stats.beta.sf(x, a=self.alpha, b=self.beta),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return scipy's exact inverse survival function at `q`."""
        return float(
            scipy.stats.beta.isf(q, a=self.alpha, b=self.beta)
        )

    def _ppf(self, q: float) -> float:
        r"""Return the exact inverse CDF at `q`.

        Near 0 the cdf is $P(X \le x) = x^\alpha / (\alpha B(\alpha, \beta))$ up to a
        relative error of order $(\beta + 1) x$, so where that gives $x < 10^{-20}$ it is
        inverted directly. Elsewhere this is `scipy.special.betaincinv`.

        Not `scipy.stats.beta.ppf`: its root finder can stop early for a small `q`
        and return a wrong value or nan, with at most a warning (scipy issue 26531).
        For example it gives `2.5e-24` for `q=1e-9` with shapes `(0.5, 2)`, where the
        answer is `4.4e-19`.

        `betaincinv` can be wrong too, for example `2.2e-13` instead of `1.2e-11` for
        `q=1e-280` with shapes `(25.75, 1.5)`. So its answer is checked against the cdf,
        and when it is off by more than a relative `1e-9` the answer is found by
        bisection on the cdf instead.
        """
        if q > 0:
            log_x = log(q) + log(self.alpha) + scipy.special.betaln(self.alpha, self.beta)
            if log_x < self.alpha * _LOG_TINY:
                return exp(log_x / self.alpha)
        x = float(scipy.special.betaincinv(self.alpha, self.beta, q))
        if abs(scipy.special.betainc(self.alpha, self.beta, x) - q) <= _PPF_TOLERANCE * q:
            return x
        # Bisect on log x, between the smallest normal float and 1, where cdf(1) = 1 >= q.
        low, high = _LOG_FLOAT_MIN, 0.0
        while True:
            middle = (low + high) / 2
            if middle in (low, high):
                return exp(high)
            if scipy.special.betainc(self.alpha, self.beta, exp(middle)) >= q:
                high = middle
            else:
                low = middle

    def __rsub__(self, other: Any) -> Any:
        r"""Return `other - self`.

        $1 - \mathrm{Beta}(\alpha, \beta)$ is exactly $\mathrm{Beta}(\beta, \alpha)$.
        Any other `other` falls back to computing `(-self) + other` by sampling.
        """
        match other:
            case int() | float() if other == 1:
                return Beta(alpha=self.beta, beta=self.alpha)
            case _:
                return super().__rsub__(other)
