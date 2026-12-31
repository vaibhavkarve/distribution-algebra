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
* $X / (X + Y) = \mathrm{Beta}(a, b)$ for independent $X = \mathrm{Gamma}(a, \theta)$ and
  $Y = \mathrm{Gamma}(b, \theta)$ with the same scale. $X$ and $Y$ may themselves be sums, as
  in $X_1 / (X_1 + X_2 + X_3)$, and a `ChiSquared` with $\nu$ degrees of freedom counts as
  $\mathrm{Gamma}(\nu / 2, 2)$.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import exp, log, nan
from typing import Any, Self, cast

import numpy as np
import scipy
import scipy.special
from attr import field, frozen, validators
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.fitting import (
    Fit,
    Method,
    bracket_quantiles,
    check_brackets,
    check_moments,
    fit_grouped,
    maximize,
    mean_var,
    prepare,
    require_range,
    summarize,
)

# Where $(\beta + 1) x$ is at most this, the cdf is computed from its power series in $x$.
# Scipy's `betainc` loses accuracy there once the cdf is tiny (a relative error of
# 4e-4 at cdf 1e-294 for shapes (19, 19)), and the series does not.
_SERIES_LIMIT = 0.1

# Terms of the power series. Each is at most `_SERIES_LIMIT` times the one before.
_SERIES_TERMS = 20

# Natural log of the smallest normal float: the bottom of the bisection in `Beta._ppf`.
_LOG_FLOAT_MIN = log(float(np.finfo(np.float64).tiny))

# A `betaincinv` answer is trusted when its cdf is within this relative error of `q`.
_PPF_TOLERANCE = 1e-9


def _series(alpha: float, beta: float, x: Any) -> Any:
    r"""Return $S(x)$, where the Beta cdf is $x^\alpha S(x) / (\alpha B(\alpha, \beta))$.

    $S$ is the hypergeometric series ${}_2F_1(\alpha, 1 - \beta; \alpha + 1; x)$,
    summed over `_SERIES_TERMS` terms. Needs $(\beta + 1) x \le$ `_SERIES_LIMIT`.
    """
    total = term = np.ones_like(x)
    for k in range(_SERIES_TERMS):
        term = term * ((alpha + k) / (alpha + k + 1)) * ((k + 1 - beta) / (k + 1)) * x
        total = total + term
    return total


@frozen(kw_only=True)
class Beta(UnivariateDistribution[np.float64]):
    r"""Beta distribution with shape parameters $\alpha$ and $\beta$.

    Params:
       alpha: the first shape parameter $\alpha > 0$. Larger values push mass
          toward 1.
       beta: the second shape parameter $\beta > 0$. Larger values push mass
          toward 0.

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

    _scipy = scipy.stats.beta

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `beta` keyword arguments for these parameters."""
        return {"a": self.alpha, "b": self.beta}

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
        use the exact inverse CDF at one half instead. Not `scipy.stats.beta.median`, whose root
        finder stops early (the same family as scipy issue 26531) and is off by about
        $4 \times 10^{-9}$ for $\alpha = \beta \approx 1.117$.
        """
        return self._ppf(0.5)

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
            log_c = log(q) + log(self.alpha) + scipy.special.betaln(self.alpha, self.beta)
            x = exp(log_c / self.alpha)
            if x * (self.beta + 1) <= _SERIES_LIMIT:
                # Solve x^alpha S(x) = q alpha B by fixed-point iteration from the leading term.
                for _ in range(_SERIES_TERMS):
                    x = exp((log_c - log(_series(self.alpha, self.beta, x))) / self.alpha)
                return x
        x = float(scipy.special.betaincinv(self.alpha, self.beta, q))
        if abs(float(self.cdf(x)) - q) <= _PPF_TOLERANCE * q:
            return x
        # Bisect on log x, between the smallest normal float and 1, where cdf(1) = 1 >= q.
        low, high = _LOG_FLOAT_MIN, 0.0
        while True:
            middle = (low + high) / 2
            if middle in (low, high):
                return exp(high)
            if self.cdf(exp(middle)) >= q:
                high = middle
            else:
                low = middle

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the cumulative distribution function $P(X \le x)$ at each point of `x`.

        Near 0 this is computed from its power series, $x^\alpha S(x) / (\alpha
        B(\alpha, \beta))$, which stays accurate where scipy's `betainc` does not.
        Elsewhere it is scipy's.

        Params:
           x: a number or an array of points.
        """
        points = np.asarray(x, dtype=np.float64)
        near_zero = (points > 0) & (points * (self.beta + 1) <= _SERIES_LIMIT)
        safe = np.where(near_zero, points, 1.0)
        log_cdf = (
            self.alpha * np.log(safe)
            - log(self.alpha)
            - scipy.special.betaln(self.alpha, self.beta)
        )
        series = np.exp(np.where(near_zero, log_cdf, -np.inf)) * _series(
            self.alpha, self.beta, np.where(near_zero, points, 0.0)
        )
        return np.where(near_zero, series, super().cdf(points))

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

    @classmethod
    def fit(
        cls, data: ArrayLike, *, weights: ArrayLike | None = None, method: Method = "mle"
    ) -> Fit[Beta]:
        """Fit a Beta to `data` strictly between 0 and 1.

        Maximum likelihood searches for the shapes that maximize the likelihood. The
        method of moments matches the mean and variance.

        Params:
           data: the observed values, all strictly between 0 and 1.
           weights: how much each value counts. Defaults to equal weights.
           method: `"mle"` or `"moments"`.

        Raises:
           ValueError: if there is no data, a value is not strictly between 0 and 1,
              the weights are invalid, or the values are all equal or too close together.
              The method of moments also needs a variance below $m(1 - m)$ for mean $m$.

        Example:
           ```python
           from distribution_algebra import Beta, Fit

           # Share of households paying more than 30% of income in rent, by tract.
           shares: list[float] = [0.31, 0.42, 0.38, 0.55, 0.47, 0.36]
           fit: Fit[Beta] = Beta.fit(shares)
           fit.distribution  # Beta(alpha=16.5, beta=23.3)
           ```
        """
        x, w = prepare(data, weights)
        require_range(x, low=0.0, high=1.0)
        alpha, beta = estimate_beta(x, w, method)
        return summarize(cls(alpha=alpha, beta=beta), x, w)

    def _unconstrained(self) -> list[float]:
        """Return the parameters as unbounded numbers, for a likelihood search to move."""
        return [log(self.alpha), log(self.beta)]

    @classmethod
    def _from_unconstrained(cls, theta: NDArray[np.float64]) -> Beta:
        """Return the Beta with the unbounded parameters `theta`."""
        return cls(alpha=exp(float(theta[0])), beta=exp(float(theta[1])))

    @classmethod
    def fit_brackets(cls, edges: ArrayLike, counts: ArrayLike) -> Fit[Beta]:
        """Fit a Beta to counts of observations in value ranges, by maximum likelihood.

        Params:
           edges: the range boundaries in increasing order, one more than `counts`,
              all between 0 and 1. The first is usually 0 and the last 1.
           counts: the number of observations between each pair of edges.

        Raises:
           ValueError: if the edges and counts are invalid, or an edge lies outside
              `[0, 1]`.

        Example:
           ```python
           from distribution_algebra import Beta, Fit

           # Tracts by the share of households that are cost-burdened.
           fit: Fit[Beta] = Beta.fit_brackets(
               edges=[0, 0.2, 0.3, 0.4, 0.5, 1], counts=[10, 30, 40, 25, 15]
           )
           fit.distribution.mean  # About 0.34.
           ```
        """
        e, c = check_brackets(edges, counts)
        require_range(e, low=0.0, high=1.0, closed=True)
        (_, x1), (_, x2) = bracket_quantiles(e, c)
        middle = min(max((x1 + x2) / 2, 1e-3), 1 - 1e-3)
        spread = min(max(((x2 - x1) / 1.35) ** 2, 1e-6), middle * (1 - middle) / 2)
        start = cls.from_moments(middle, spread)

        return fit_grouped(cls._from_unconstrained, start._unconstrained(), e, c)

    @classmethod
    def from_moments(cls, mean: float, var: float) -> Self:
        """Return the Beta with the given mean and variance.

        Raises:
           ValueError: if the mean is not strictly between 0 and 1 or the variance is
              not between 0 and $m(1 - m)$ for mean $m$.
        """
        check_moments(mean, var)
        if not 0 < mean < 1 or not var < mean * (1 - mean):
            raise ValueError(
                f"A Beta needs 0 < mean < 1 and var < mean * (1 - mean), got {mean=}, {var=}."
            )
        total = mean * (1 - mean) / var - 1
        return cls(alpha=mean * total, beta=(1 - mean) * total)


def estimate_beta(
    x: NDArray[np.float64], w: NDArray[np.float64], method: Method
) -> tuple[float, float]:
    r"""Return the shapes $(\alpha, \beta)$ of the Beta fitted to `x` with weights `w`.

    Raises:
       ValueError: if the values are all equal or too close together, or the method
          of moments does not apply.
    """
    mean, var = mean_var(x, w)
    if method == "moments":
        fitted = Beta.from_moments(mean, var)
        return fitted.alpha, fitted.beta
    log_x = float(np.sum(w * np.log(x)))
    log_1mx = float(np.sum(w * np.log1p(-x)))

    def neg_log_likelihood(theta: NDArray[np.float64]) -> float:
        """Return minus the average log-likelihood for shapes `exp(theta)`."""
        with np.errstate(all="ignore"):
            a, b = np.exp(theta)
            value = -((a - 1) * log_x + (b - 1) * log_1mx - scipy.special.betaln(a, b))
        return float(value) if np.isfinite(value) else float("inf")

    a, b = np.exp(maximize(neg_log_likelihood, [0.0, 0.0]))
    if max(a, b) > 1e12:
        raise ValueError("The values are too close together for a Beta fit.")
    return float(a), float(b)
