#!/usr/bin/env python3
"""The four-parameter Beta distribution, a Beta stretched onto any interval."""
from __future__ import annotations

from typing import Any

import numpy as np
from attr import Attribute, field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.beta import Beta
from distribution_algebra.config import RngLike
from distribution_algebra.distribution import UnivariateDistribution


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
        if not maximum_value > self.minimum:
            raise ValueError(
                f"'maximum' must be greater than 'minimum', got {maximum_value=}, {self.minimum=}"
            )

    def beta_of_alpha_beta(self) -> Beta:
        return Beta(alpha=self.alpha, beta=self.beta)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        return (
            self.beta_of_alpha_beta().draw(size=size, rng=rng) * (self.maximum - self.minimum)
            + self.minimum
        )

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        linspace = (linspace - self.minimum) / (self.maximum - self.minimum)
        return self.beta_of_alpha_beta().pdf(linspace) / (self.maximum - self.minimum)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact cdf, P(X <= x), at each point of `x`."""
        return np.asarray(
            self.beta_of_alpha_beta().cdf(
                (np.asarray(x, dtype=np.float64) - self.minimum) / (self.maximum - self.minimum)
            ),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function, P(X > x), at each point of `x`."""
        width = self.maximum - self.minimum
        return self.beta_of_alpha_beta()._sf((np.asarray(x, dtype=np.float64) - self.minimum) / width)

    def _isf(self, q: float) -> float:
        """Return the exact inverse of the survival function at `q`."""
        width = self.maximum - self.minimum
        return self.minimum + width * self.beta_of_alpha_beta()._isf(q)

    def _ppf(self, q: float) -> float:
        width = self.maximum - self.minimum
        return self.minimum + width * self.beta_of_alpha_beta()._ppf(q)

    @property
    def mean(self) -> float:
        return (
            self.beta_of_alpha_beta().mean * (self.maximum - self.minimum)
            + self.minimum
        )

    @property
    def var(self) -> float:
        return self.beta_of_alpha_beta().var * (self.maximum - self.minimum) ** 2

    @property
    def median(self) -> float:
        return (
            self.beta_of_alpha_beta().median * (self.maximum - self.minimum)
            + self.minimum
        )

    @property
    def mode(self) -> float:
        return (
            self.beta_of_alpha_beta().mode * (self.maximum - self.minimum)
            + self.minimum
        )

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        return np.float64(self.minimum), np.float64(self.maximum)
