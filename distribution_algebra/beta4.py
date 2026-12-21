#!/usr/bin/env python3
"""The four-parameter Beta distribution, a Beta stretched onto any interval."""
from __future__ import annotations

from typing import Any

import numpy as np
from attr import Attribute, field, frozen, validators
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.beta import Beta, estimate_beta
from distribution_algebra.config import RngLike
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.fitting import (
    Fit,
    Method,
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
        minimum: float,
        maximum: float,
        *,
        weights: ArrayLike | None = None,
        method: Method = "mle",
    ) -> Fit[Beta4]:
        """Fit a Beta4 with known end points to `data` strictly between them.

        The data are rescaled to $[0, 1]$ and fitted as in `Beta.fit`. The end points
        stay fixed, because a Beta4 fitted with free end points is not identified.

        Params:
           data: the observed values, all strictly between `minimum` and `maximum`.
           minimum: the known lower end of the range.
           maximum: the known upper end of the range.
           weights: how much each value counts. Defaults to equal weights.
           method: `"mle"` or `"moments"`.

        Raises:
           ValueError: as `Beta.fit`, or if a value is not strictly between `minimum`
              and `maximum`.
        """
        x, w = prepare(data, weights)
        require_range(x, low=minimum, high=maximum)
        alpha, beta = estimate_beta((x - minimum) / (maximum - minimum), w, method)
        return summarize(cls(alpha=alpha, beta=beta, minimum=minimum, maximum=maximum), x, w)
