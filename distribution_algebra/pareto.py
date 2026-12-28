#!/usr/bin/env python3
r"""The Pareto distribution, the power-law model for sizes with a very heavy tail.

A Pareto variable with shape $\alpha > 0$, scale $x_m > 0$ and location $\mu$ has
survival function

$$
P(X > x) = \Bigl(\frac{x - \mu}{x_m}\Bigr)^{-\alpha}, \qquad x \ge \mu + x_m.
$$

With $\mu = 0$, the default, this is the classic Pareto, whose smallest value is
$x_m$. It models incomes, city sizes and insurance losses, where a few values are
far larger than the rest. Its mean is infinite for $\alpha \le 1$ and its variance
for $\alpha \le 2$. `Lomax(shape, scale)` returns the Pareto shifted to start at 0,
$\mu = -x_m$.

Exact rules, for independent operands and numbers $c > 0$, $b$:

* $c \cdot \mathrm{Pareto}(\alpha, x_m, \mu) + b = \mathrm{Pareto}(\alpha, c x_m, c\mu + b)$,
  and likewise for division by $c$ and subtraction of $b$.
* $\mathrm{Pareto}(\alpha, x_m)^p = \mathrm{Pareto}(\alpha / p, x_m^p)$ for $p > 0$
  and $\mu = 0$.
* $\min\bigl(\mathrm{Pareto}(\alpha_1, x_m, \mu), \mathrm{Pareto}(\alpha_2, x_m, \mu)\bigr)
  = \mathrm{Pareto}(\alpha_1 + \alpha_2, x_m, \mu)$ with `minimum`, when both have the
  same scale and location.
* $\log \mathrm{Pareto}(\alpha, 1) = \mathrm{Gamma}(1, 1 / \alpha)$, the Exponential
  with rate $\alpha$. In the other direction, $e^{\mathrm{Gamma}(1, \theta)} =
  \mathrm{Pareto}(1 / \theta, 1)$ (see `Gamma._exp`).

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import expm1, inf, log
from typing import Any

import numpy as np
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass


@frozen(kw_only=True)
class Pareto(UnivariateDistribution[np.float64]):
    r"""Pareto distribution with shape $\alpha$, scale $x_m$ and location $\mu$.

    Params:
       shape: the tail exponent $\alpha > 0$. The smaller it is, the heavier the tail.
       scale: the scale $x_m > 0$. With `loc=0` it is the smallest possible value.
       loc: the shift $\mu$. The smallest value is $\mu + x_m$.

    Example:
       ```python
       from distribution_algebra import Exponential, Pareto, exp

       # Losses of at least 1 million, with a tail exponent of 2.
       loss = Pareto(shape=2, scale=1)

       # In thousands: Pareto(2, 1000).
       thousands = 1000 * loss

       # Exponential growth that stops at a random time gives a power law.
       size = exp(Exponential(rate=2))  # Exactly Pareto(shape=2, scale=1).
       ```
    """

    shape: float = field(validator=validators.gt(0.0))
    scale: float = field(default=1.0, validator=validators.gt(0.0))
    loc: float = 0.0

    @property
    def _start(self) -> float:
        r"""The smallest possible value, $\mu + x_m$."""
        return self.loc + self.scale

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Pareto distribution."""
        # numpy's `pareto` starts at 0, that is, it draws a Lomax with scale 1.
        return self._start + self.scale * resolve_rng(rng).pareto(self.shape, size=size)

    def _excess(self, x: Any) -> NDArray[np.float64]:
        """Return how far each point of `x` is above the smallest value, in units of the scale.

        Points below the smallest value give 0.
        """
        above = np.asarray(x, dtype=np.float64) - self._start
        with np.errstate(over="ignore"):
            return np.maximum(above, 0.0) / self.scale

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        excess = self._excess(linspace)
        density = self.shape / self.scale * np.exp(-(self.shape + 1) * np.log1p(excess))
        return np.where(np.asarray(linspace) >= self._start, density, 0.0)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(X \le x)$, accurate near the smallest value too."""
        return np.asarray(-np.expm1(-self.shape * np.log1p(self._excess(x))), dtype=np.float64)

    def _sf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(X > x)$, accurate far in the tail."""
        return np.asarray(np.exp(-self.shape * np.log1p(self._excess(x))), dtype=np.float64)

    def _at_log_survival(self, log_survival: float) -> float:
        r"""Return the point $x$ with $\log P(X > x)$ equal to `log_survival`."""
        with np.errstate(over="ignore"):
            return self._start + self.scale * float(np.expm1(-log_survival / self.shape))

    def _ppf(self, q: float) -> float:
        """Return the inverse of the cumulative distribution function at `q`."""
        return inf if q == 1 else self._at_log_survival(float(np.log1p(-q)))

    def _isf(self, q: float) -> float:
        """Return the inverse of the survival function at `q`, accurate far in the tail."""
        return inf if q == 0 else self._at_log_survival(log(q))

    @property
    def mean(self) -> float:
        r"""Mean $\mu + \alpha x_m / (\alpha - 1)$, infinite for $\alpha \le 1$."""
        if self.shape <= 1:
            return inf
        return self.loc + self.scale * (self.shape / (self.shape - 1))

    @property
    def var(self) -> float:
        r"""Variance $x_m^2 \alpha / ((\alpha - 1)^2 (\alpha - 2))$, infinite for $\alpha \le 2$."""
        if self.shape <= 2:
            return inf
        return self.scale**2 * self.shape / (self.shape - 1) ** 2 / (self.shape - 2)

    @property
    def median(self) -> float:
        r"""Median $\mu + 2^{1/\alpha} x_m$."""
        return self._start + self.scale * expm1(min(log(2) / self.shape, 700.0))

    @property
    def mode(self) -> float:
        r"""Mode $\mu + x_m$, the smallest value."""
        return self._start

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        r"""The half-line $[\mu + x_m, \infty)$, with the largest float standing in for infinity."""
        return np.float64(self._start), np.float64(np.finfo(np.float64).max)

    def _affine(self, scale: float, shift: float) -> Pareto:
        """Return `scale * self + shift` for a positive number `scale`."""
        return Pareto(shape=self.shape, scale=scale * self.scale, loc=scale * self.loc + shift)

    def __add__(self, other: Any) -> Any:
        """Return `self + other`.

        Adding a number shifts the location. Anything else falls back to sampling.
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

        Multiplying by a number $c > 0$ scales the Pareto, and multiplying by $0$
        gives the constant $0$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return self._affine(other, 0.0)
            case int() | float() if other == 0:
                return point_mass(0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        Dividing by a number $c > 0$ scales the Pareto. Anything else falls back to
        sampling.
        """
        match other:
            case int() | float() if other > 0:
                return Pareto(shape=self.shape, scale=self.scale / other, loc=self.loc / other)
            case _:
                return super().__truediv__(other)

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        For `loc=0` and a number $p > 0$, $\mathrm{Pareto}(\alpha, x_m)^p =
        \mathrm{Pareto}(\alpha / p, x_m^p)$. Anything else, or a result outside the
        float range, falls back to sampling.
        """
        match other:
            case int() | float() if self.loc == 0 and other > 0:
                with np.errstate(over="ignore"):
                    shape = float(np.float64(self.shape) / other)
                    scale = float(np.float64(self.scale) ** other)
                if 0 < shape < inf and 0 < scale < inf:
                    return Pareto(shape=shape, scale=scale)
        return super().__pow__(other)

    def _log(self) -> Any:
        r"""Return $\log X$: the Exponential with rate $\alpha$ when `loc=0` and `scale=1`.

        Otherwise it is computed by sampling.

        Raises:
           ValueError: if the variable can be zero or negative.
        """
        # Imported here because `gamma` imports this module.
        from distribution_algebra.gamma import Gamma

        if self.loc == 0 and self.scale == 1:
            return Gamma(shape=1.0, scale=1 / self.shape)
        return super()._log()


def Lomax(shape: float, scale: float = 1.0) -> Pareto:
    r"""Return the Lomax distribution, the Pareto shifted to start at 0.

    Its survival function is $P(X > x) = (1 + x / \lambda)^{-\alpha}$ for $x \ge 0$. It
    is also called the Pareto of the second kind.

    Params:
       shape: the tail exponent $\alpha > 0$.
       scale: the scale $\lambda > 0$.

    Raises:
       ValueError: if `shape` or `scale` is not positive.

    Example:
       ```python
       from distribution_algebra import Lomax, Pareto

       # Extra delay, from 0 upward, with a heavy tail.
       delay = Lomax(shape=3, scale=10)
       assert delay == Pareto(shape=3, scale=10, loc=-10)
       ```
    """
    return Pareto(shape=shape, scale=scale, loc=-scale)
