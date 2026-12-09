#!/usr/bin/env python3

from math import nan
from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution


@frozen(kw_only=True)
class Beta(UnivariateDistribution[np.float64]):
    alpha: float = field(validator=validators.gt(0.0))
    beta: float = field(validator=validators.gt(0.0))

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        return resolve_rng(rng).beta(a=self.alpha, b=self.beta, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:  # type: ignore
        return cast(
            NDArray[np.float64],
            scipy.stats.beta.pdf(  # pyright: ignore[reportUnknownVariableType]
                x=linspace, a=self.alpha, b=self.beta
            ),
        )

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def var(self) -> float:
        α: float = self.alpha
        β: float = self.beta
        return α * β / (α + β) ** 2 / (α + β + 1)

    @property
    def median(self) -> float:
        """Exact median, computed from the inverse CDF.

        The closed-form `(α - 1/3) / (α + β - 2/3)` is only an approximation, so we
        use scipy's exact value instead.
        """
        return float(scipy.stats.beta.median(a=self.alpha, b=self.beta))  # pyright: ignore

    @property
    def mode(self) -> float:
        """Mode of the distribution, or `nan` when it is not unique.

        When α, β ≤ 1 the density is either flat (α = β = 1) or has two peaks at
        0 and 1, so there is no single mode and we return `nan`.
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
        return np.float64(0.0), np.float64(1.0)

    def __rsub__(self, other: Any) -> Any:
        match other:
            case 1:
                return Beta(alpha=self.beta, beta=self.alpha)  # type: ignore
            case _:
                return super().__rsub__(other)  # type: ignore
