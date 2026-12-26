#!/usr/bin/env python3
r"""The Laplace distribution, two exponential tails back to back.

A Laplace variable with location $\mu$ and scale $b > 0$ has density

$$
f(x) = \frac{1}{2b} e^{-|x - \mu| / b},
$$

mean, median and mode $\mu$, and variance $2 b^2$. It has a sharper peak and heavier
tails than a Normal, so it suits errors and changes that are usually tiny and now and
then large. It is also called the double exponential distribution.

Exact rules, for independent operands and numbers $a \ne 0$, $c$:

* $a \cdot \mathrm{Laplace}(\mu, b) + c = \mathrm{Laplace}(a\mu + c,\ |a| b)$, and
  likewise for division by $a$, subtraction of $c$ and negation.
* $\mathrm{Exp}(\lambda) - \mathrm{Exp}(\lambda) = \mathrm{Laplace}(0, 1 / \lambda)$, the
  difference of two waiting times with the same rate. $\chi^2(2)$ is
  $\mathrm{Exp}(1 / 2)$, so it counts as one of them.

Every other operation, including the sum of two Laplace variables, falls back to
Monte Carlo sampling.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass


@frozen(kw_only=True)
class Laplace(UnivariateDistribution[np.float64]):
    r"""Laplace distribution with location $\mu$ and scale $b$.

    Params:
       loc: the location $\mu$, which is the mean, the median and the mode.
       scale: the scale $b$, which must be positive. It is the average distance from
          $\mu$. The standard deviation is $b \sqrt{2}$.

    Example:
       ```python
       from distribution_algebra import Exponential, Laplace

       # Two buses each arrive after an Exponential wait with a mean of 10 minutes.
       # The first wait minus the second is exactly Laplace(0, 10).
       difference = Exponential(rate=0.1) - Exponential(rate=0.1)
       assert difference == Laplace(loc=0, scale=10)

       # Scaling and shifting keep it a Laplace.
       in_seconds = 60 * difference
       ```
    """

    loc: float = 0.0
    scale: float = field(default=1.0, validator=validators.gt(0.0))

    _scipy = scipy.stats.laplace

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `laplace` keyword arguments for these parameters."""
        return {"loc": self.loc, "scale": self.scale}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Laplace distribution."""
        return resolve_rng(rng).laplace(loc=self.loc, scale=self.scale, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.laplace.pdf(linspace, loc=self.loc, scale=self.scale),
        )

    @property
    def mean(self) -> float:
        r"""Mean $\mu$."""
        return self.loc

    @property
    def var(self) -> float:
        r"""Variance $2 b^2$."""
        return 2 * self.scale**2

    @property
    def median(self) -> float:
        r"""Median $\mu$."""
        return self.loc

    @property
    def mode(self) -> float:
        r"""Mode $\mu$."""
        return self.loc

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The whole real line, with the most negative and largest floats standing in for infinity."""
        return np.finfo(np.float64).min, np.finfo(np.float64).max

    def _affine(self, scale: float, shift: float) -> Laplace:
        r"""Return `scale * self + shift` for a nonzero number `scale`: $\mathrm{Laplace}(a\mu + c, |a| b)$."""
        return Laplace(loc=scale * self.loc + shift, scale=abs(scale) * self.scale)

    def __add__(self, other: Any) -> Any:
        """Return `self + other`.

        Adding a number shifts the location. Anything else, including another
        Laplace, falls back to sampling.
        """
        match other:
            case int() | float():
                return self._affine(1.0, other)
            case _:
                return super().__add__(other)

    def __sub__(self, other: Any) -> Any:
        """Return `self - other`.

        Subtracting a number shifts the location. Anything else falls back to sampling.
        """
        match other:
            case int() | float():
                return self._affine(1.0, -other)
            case _:
                return super().__sub__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        Multiplying by a number $a \ne 0$ gives $\mathrm{Laplace}(a\mu, |a| b)$, and
        multiplying by $0$ gives the constant $0$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other == 0:
                return point_mass(0)
            case int() | float():
                return self._affine(other, 0.0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        Dividing by a number $a \ne 0$ gives $\mathrm{Laplace}(\mu / a, b / |a|)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other != 0:
                return Laplace(loc=self.loc / other, scale=self.scale / abs(other))
            case _:
                return super().__truediv__(other)

    def __neg__(self) -> Laplace:
        r"""Return $-\mathrm{Laplace}(\mu, b) = \mathrm{Laplace}(-\mu, b)$."""
        return self._affine(-1.0, 0.0)
