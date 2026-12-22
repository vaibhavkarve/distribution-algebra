#!/usr/bin/env python3
"""The four-parameter Beta distribution, a Beta stretched onto any interval."""
from __future__ import annotations

from math import log
from typing import Any

import numpy as np
import scipy.special
from attr import Attribute, field, frozen, validators
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.beta import Beta, estimate_beta
from distribution_algebra.config import RngLike
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.fitting import (
    Fit,
    Method,
    maximize,
    mean_var,
    prepare,
    require_range,
    summarize,
)


@frozen(kw_only=True)
class Beta4(UnivariateDistribution[np.float64]):
    """A Beta distribution rescaled from [0, 1] to [`minimum`, `maximum`].

    Useful for bounded quantities with a known range, such as a duration that
    takes at least 5 and at most 8 days. `alpha` and `beta` set the shape as
    they do for `Beta`.

    Example:
        ```python
        from distribution_algebra import Beta4

        x = Beta4(alpha=9, beta=3, minimum=5, maximum=8)
        x.mean  # 7.25
        ```
    """

    alpha: float = field(validator=validators.gt(0.0))
    beta: float = field(validator=validators.gt(0.0))
    minimum: float = field()
    maximum: float = field()

    @maximum.validator
    def maximum_gt_minimum(self, _: Attribute[float], maximum_value: float) -> None:
        """Reject an interval whose `maximum` is not greater than its `minimum`.

        Raises:
           ValueError: if `maximum <= minimum`.
        """
        if not maximum_value > self.minimum:
            raise ValueError(
                f"'maximum' must be greater than 'minimum', got {maximum_value=}, {self.minimum=}"
            )

    def beta_of_alpha_beta(self) -> Beta:
        """Return the standard `Beta(alpha, beta)` on [0, 1] that this distribution stretches.

        Every statistic of `Beta4` is that of this `Beta`, scaled by
        `maximum - minimum` and shifted by `minimum`.
        """
        return Beta(alpha=self.alpha, beta=self.beta)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` values from the standard Beta and stretch them onto [`minimum`, `maximum`]."""
        return (
            self.beta_of_alpha_beta().draw(size=size, rng=rng) * (self.maximum - self.minimum)
            + self.minimum
        )

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`.

        This is the standard Beta density at the rescaled points, divided by the
        interval width so that it still integrates to 1.
        """
        linspace = (linspace - self.minimum) / (self.maximum - self.minimum)
        return self.beta_of_alpha_beta().pdf(linspace) / (self.maximum - self.minimum)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(X \le x)$: the standard Beta's cdf at the points rescaled onto [0, 1]."""
        return np.asarray(
            self.beta_of_alpha_beta().cdf(
                (np.asarray(x, dtype=np.float64) - self.minimum) / (self.maximum - self.minimum)
            ),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return $P(X > x)$: the standard Beta's survival function at the rescaled points."""
        width = self.maximum - self.minimum
        return self.beta_of_alpha_beta()._sf((np.asarray(x, dtype=np.float64) - self.minimum) / width)

    def _isf(self, q: float) -> float:
        """Return the standard Beta's inverse survival function at `q`, stretched onto [`minimum`, `maximum`]."""
        width = self.maximum - self.minimum
        return self.minimum + width * self.beta_of_alpha_beta()._isf(q)

    def _ppf(self, q: float) -> float:
        """Return the stretched inverse CDF of the standard Beta at `q`."""
        width = self.maximum - self.minimum
        return self.minimum + width * self.beta_of_alpha_beta()._ppf(q)

    @property
    def mean(self) -> float:
        """Mean of the standard Beta, stretched onto [`minimum`, `maximum`]."""
        return (
            self.beta_of_alpha_beta().mean * (self.maximum - self.minimum)
            + self.minimum
        )

    @property
    def var(self) -> float:
        """Variance of the standard Beta times the squared interval width."""
        return self.beta_of_alpha_beta().var * (self.maximum - self.minimum) ** 2

    @property
    def median(self) -> float:
        """Exact median of the standard Beta, stretched onto [`minimum`, `maximum`]."""
        return (
            self.beta_of_alpha_beta().median * (self.maximum - self.minimum)
            + self.minimum
        )

    @property
    def mode(self) -> float:
        """Mode of the standard Beta, stretched onto [`minimum`, `maximum`].

        Like `Beta.mode`, this is `nan` when the mode is not unique.
        """
        return (
            self.beta_of_alpha_beta().mode * (self.maximum - self.minimum)
            + self.minimum
        )

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The closed interval [`minimum`, `maximum`]."""
        return np.float64(self.minimum), np.float64(self.maximum)

    @classmethod
    def fit(
        cls,
        data: ArrayLike,
        minimum: float | None = None,
        maximum: float | None = None,
        *,
        weights: ArrayLike | None = None,
        method: Method = "mle",
    ) -> Fit[Beta4]:
        r"""Fit a Beta4 to `data`, estimating any end point that is not given.

        With both end points given, the data are rescaled to $[0, 1]$ and fitted as in
        `Beta.fit`. An end point left out is estimated from the data.

        Maximum likelihood with free end points is unbounded: an end point on a data
        point with a shape below 1 gives an infinite likelihood. So an estimated end
        point is kept outside the data by at least $g = (x_{\max} - x_{\min}) / (n + 1)$,
        the typical gap between neighbouring observations, and the likelihood is
        maximised over the end points and the shapes under that constraint. When the
        likelihood has no maximum there (it keeps rising as an end point moves away),
        or the end points at distance $g$ fit better, the end points are
        $x_{\min} - g$ and $x_{\max} + g$, and the shapes are fitted to the data
        rescaled onto them. The method of moments always uses those end points.

        Params:
           data: the observed values. A value must lie strictly between the end
              points that are given.
           minimum: the known lower end of the range, or `None` to estimate it.
           maximum: the known upper end of the range, or `None` to estimate it.
           weights: how much each value counts. Defaults to equal weights.
           method: `"mle"` or `"moments"`.

        Raises:
           ValueError: as `Beta.fit`, or if a value is not strictly between the end
              points that are given, or the values are all equal.

        Example:
           ```python
           from distribution_algebra import Beta4, Fit

           # Task durations in days, with no known limits.
           days: list[float] = [5.4, 6.1, 6.3, 6.8, 7.0, 7.2, 7.5, 7.7]
           fit: Fit[Beta4] = Beta4.fit(days)
           fit.distribution.support  # A little wider than (5.4, 7.7).
           ```
        """
        x, w = prepare(data, weights)
        require_range(
            x,
            low=-np.inf if minimum is None else minimum,
            high=np.inf if maximum is None else maximum,
        )
        mean_var(x, w)
        gap = (x.max() - x.min()) / (len(x) + 1)
        low_fixed = float(x.min() - gap) if minimum is None else minimum
        high_fixed = float(x.max() + gap) if maximum is None else maximum
        estimate = _fit_with_ends(x, w, low_fixed, high_fixed, method)
        if method == "mle" and (minimum is None or maximum is None):
            estimate = max(
                estimate,
                _fit_free_ends(x, w, gap, minimum, maximum, estimate),
                key=lambda candidate: candidate[0],
            )
        _, alpha, beta, low, high = estimate
        return summarize(cls(alpha=alpha, beta=beta, minimum=low, maximum=high), x, w)


def _fit_with_ends(
    x: NDArray[np.float64], w: NDArray[np.float64], low: float, high: float, method: Method
) -> tuple[float, float, float, float, float]:
    """Return `(log_likelihood, alpha, beta, low, high)` for the shapes fitted with fixed ends."""
    alpha, beta = estimate_beta((x - low) / (high - low), w, method)
    return _log_likelihood(x, w, alpha, beta, low, high), alpha, beta, low, high


def _log_likelihood(
    x: NDArray[np.float64], w: NDArray[np.float64], alpha: float, beta: float, low: float, high: float
) -> float:
    """Return the average log-likelihood of `x` under `Beta4(alpha, beta, low, high)`."""
    t = (x - low) / (high - low)
    with np.errstate(all="ignore"):
        value = float(
            np.sum(w * ((alpha - 1) * np.log(t) + (beta - 1) * np.log1p(-t)))
            - scipy.special.betaln(alpha, beta)
            - np.log(high - low)
        )
    return value if np.isfinite(value) else -np.inf


def _fit_free_ends(
    x: NDArray[np.float64],
    w: NDArray[np.float64],
    gap: float,
    minimum: float | None,
    maximum: float | None,
    start: tuple[float, float, float, float, float],
) -> tuple[float, float, float, float, float]:
    """Return `(log_likelihood, alpha, beta, low, high)` maximised with the free ends kept `gap` outside `x`.

    Params:
       x: the observations.
       w: their weights, adding up to 1.
       gap: the least distance from an estimated end point to the data.
       minimum: the known lower end, or `None` to estimate it.
       maximum: the known upper end, or `None` to estimate it.
       start: the fit with the free ends at distance `gap`, where the search begins.
    """
    _, alpha0, beta0, _, _ = start
    lo, hi = float(x.min()), float(x.max())

    def ends(theta: NDArray[np.float64]) -> tuple[float, float]:
        """Return the end points for the unconstrained parameters `theta[2:]`."""
        spread = np.exp(np.clip(theta[2:], -30, 30)) * gap
        low = lo - gap - spread[0] if minimum is None else minimum
        high = hi + gap + spread[-1] if maximum is None else maximum
        return float(low), float(high)

    def neg_log_likelihood(theta: NDArray[np.float64]) -> float:
        """Return minus the average log-likelihood at shapes `exp(theta[:2])`."""
        low, high = ends(theta)
        a, b = np.exp(np.clip(theta[:2], -30, 30))
        return -_log_likelihood(x, w, float(a), float(b), low, high)

    free = (minimum is None) + (maximum is None)
    theta = maximize(neg_log_likelihood, [log(alpha0), log(beta0), *([-3.0] * free)])
    if np.any(theta[2:] > 10):
        return start
    low, high = ends(theta)
    a, b = np.exp(theta[:2])
    return _log_likelihood(x, w, float(a), float(b), low, high), float(a), float(b), low, high
