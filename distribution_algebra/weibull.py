#!/usr/bin/env python3
r"""The Weibull distribution, the usual model for lifetimes and extremes.

A Weibull variable with shape $k > 0$ and scale $\lambda > 0$ has survival function

$$
P(X > x) = e^{-(x / \lambda)^k}, \qquad x \ge 0,
$$

and mean $\lambda\,\Gamma(1 + 1/k)$. The shape sets how the failure rate changes with
age: it falls for $k < 1$, is constant for $k = 1$ (the Exponential with rate
$1 / \lambda$) and rises for $k > 1$. It models times to failure, wind speeds and the
strength of the weakest link in a chain. `Rayleigh(scale)` returns the Weibull with
shape 2.

Exact rules, for independent operands:

* $c / \mathrm{Weibull}(1, \lambda) = \mathrm{InverseGamma}(1, c / \lambda)$ for $c > 0$,
  and likewise for the power $-1$.
* $c \cdot \mathrm{Weibull}(k, \lambda) = \mathrm{Weibull}(k, c\lambda)$ for $c > 0$,
  and likewise for division by $c$.
* $\mathrm{Weibull}(k, \lambda)^p = \mathrm{Weibull}(k / p, \lambda^p)$ for $p > 0$.
* $\min\bigl(\mathrm{Weibull}(k, \lambda_1), \mathrm{Weibull}(k, \lambda_2)\bigr)
  = \mathrm{Weibull}\bigl(k, (\lambda_1^{-k} + \lambda_2^{-k})^{-1/k}\bigr)$ with
  `minimum`, when both have the same shape.
* $e^{\mathrm{Weibull}(1, \lambda)} = \mathrm{Pareto}(1 / \lambda, 1)$.
* $\mathrm{Weibull}(1, \lambda)$ is $\mathrm{Gamma}(1, \lambda)$, so it follows the
  Exponential rules for sums, differences and minimum too.

A power of an Exponential is Weibull, $\mathrm{Gamma}(1, \theta)^p =
\mathrm{Weibull}(1 / p, \theta^p)$ (see `Gamma.__pow__`). Every other operation
falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import log, sqrt
from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.inverse_gamma import InverseGamma
from distribution_algebra.pareto import Pareto


@frozen(kw_only=True)
class Weibull(UnivariateDistribution[np.float64]):
    r"""Weibull distribution with shape $k$ and scale $\lambda$.

    Params:
       shape: the shape $k > 0$. Below 1 the failure rate falls with age, above 1 it
          rises.
       scale: the scale $\lambda > 0$, the age by which a share $1 - 1/e$ (about
          63%) has failed.

    Example:
       ```python
       from distribution_algebra import Weibull, minimum

       # Two bearings that wear out, with the same shape.
       left = Weibull(shape=2, scale=10)
       right = Weibull(shape=2, scale=10)

       # The machine stops at the first failure: exactly Weibull(2, 10 / sqrt(2)).
       machine = minimum(left, right)

       # Converting years to months scales the distribution: Weibull(2, 120).
       months = 12 * left
       ```
    """

    shape: float = field(validator=validators.gt(0.0))
    scale: float = field(validator=validators.gt(0.0))

    _scipy = scipy.stats.weibull_min

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `weibull_min` keyword arguments for these parameters."""
        return {"c": self.shape, "scale": self.scale}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Weibull distribution."""
        return self.scale * resolve_rng(rng).weibull(self.shape, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        with np.errstate(divide="ignore", over="ignore"):
            return cast(
                NDArray[np.float64],
                scipy.stats.weibull_min.pdf(linspace, c=self.shape, scale=self.scale),
            )

    @property
    def mean(self) -> float:
        r"""Mean $\lambda\,\Gamma(1 + 1/k)$."""
        return self.scale * float(scipy.special.gamma(1 + 1 / self.shape))

    @property
    def var(self) -> float:
        r"""Variance $\lambda^2 \bigl(\Gamma(1 + 2/k) - \Gamma(1 + 1/k)^2\bigr)$.

        Computed as the squared mean times $\Gamma(1 + 2/k) / \Gamma(1 + 1/k)^2 - 1$,
        which stays accurate for large $k$, where the two terms nearly cancel.
        """
        lgamma = scipy.special.gammaln
        ratio = np.expm1(lgamma(1 + 2 / self.shape) - 2 * lgamma(1 + 1 / self.shape))
        return self.mean**2 * float(ratio)

    @property
    def median(self) -> float:
        r"""Median $\lambda (\ln 2)^{1/k}$."""
        return self.scale * log(2) ** (1 / self.shape)

    @property
    def mode(self) -> float:
        r"""Mode $\lambda \bigl(\frac{k - 1}{k}\bigr)^{1/k}$ for $k > 1$, else $0$."""
        if self.shape <= 1:
            return 0.0
        return self.scale * (1 - 1 / self.shape) ** (1 / self.shape)

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        r"""The half-line $[0, \infty)$, with the largest float standing in for infinity."""
        return np.float64(0.0), np.float64(np.finfo(np.float64).max)

    def __add__(self, other: Any) -> Any:
        """Return `self + other`.

        A Weibull with shape 1 is an Exponential and adds like one. Anything else
        falls back to sampling.
        """
        if self.shape == 1:
            return _exponential(self.scale) + other
        return super().__add__(other)

    def __sub__(self, other: Any) -> Any:
        """Return `self - other`.

        A Weibull with shape 1 is an Exponential and subtracts like one. Anything
        else falls back to sampling.
        """
        if self.shape == 1:
            return _exponential(self.scale) - other
        return super().__sub__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c > 0$, $c \cdot \mathrm{Weibull}(k, \lambda) = \mathrm{Weibull}(k, c\lambda)$.
        Multiplying by $0$ gives the constant $0$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return Weibull(shape=self.shape, scale=self.scale * other)
            case int() | float() if other == 0:
                return point_mass(0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        For a number $c > 0$, $\mathrm{Weibull}(k, \lambda) / c = \mathrm{Weibull}(k, \lambda / c)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return Weibull(shape=self.shape, scale=self.scale / other)
            case _:
                return super().__truediv__(other)

    def __rtruediv__(self, other: Any) -> Any:
        r"""Return `other / self`.

        For a number $c > 0$ and an Exponential, $k = 1$,
        $c / \mathrm{Weibull}(1, \lambda) = \mathrm{InverseGamma}(1, c / \lambda)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0 and self.shape == 1:
                return InverseGamma(shape=1.0, scale=other / self.scale)
            case _:
                return super().__rtruediv__(other)

    def _exp(self) -> Any:
        r"""Return $e^X$: the Pareto with shape $1 / \lambda$ for an Exponential, $k = 1$.

        Other shapes are sampled.
        """
        if self.shape == 1:
            return Pareto(shape=1 / self.scale)
        return super()._exp()

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        For a number $p > 0$, $\mathrm{Weibull}(k, \lambda)^p = \mathrm{Weibull}(k / p, \lambda^p)$.
        The power $-1$ of an Exponential is $\mathrm{InverseGamma}(1, 1 / \lambda)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other == -1 and self.shape == 1:
                return 1 / self
            case int() | float() if (powered := power_of_weibull(self.shape, self.scale, other)):
                return powered
            case _:
                return super().__pow__(other)


def power_of_weibull(shape: float, scale: float, power: float) -> Weibull | None:
    r"""Return $\mathrm{Weibull}(k, \lambda)^p = \mathrm{Weibull}(k / p, \lambda^p)$, or None.

    None when $p \le 0$, or when $k / p$ or $\lambda^p$ falls outside the float range.
    """
    if not power > 0:
        return None
    with np.errstate(over="ignore"):
        new_shape, new_scale = float(np.float64(shape) / power), float(np.float64(scale) ** power)
    if not (0 < new_shape < np.inf and 0 < new_scale < np.inf):
        return None
    return Weibull(shape=new_shape, scale=new_scale)


def Rayleigh(scale: float) -> Weibull:
    r"""Return the Rayleigh distribution with scale $\sigma$, as $\mathrm{Weibull}(2, \sigma\sqrt 2)$.

    It is the distance from the origin of a point whose two coordinates are
    independent $\mathcal{N}(0, \sigma^2)$.

    Params:
       scale: the scale $\sigma > 0$, which is also the mode.

    Raises:
       ValueError: if `scale` is not positive.

    Example:
       ```python
       from distribution_algebra import Normal, Rayleigh

       # A dart misses the center by a Normal amount in each direction.
       across = Normal(mean=0, var=4)
       up = Normal(mean=0, var=4)

       # Its distance from the center is exactly Rayleigh with scale 2.
       distance = (across**2 + up**2) ** 0.5
       same = Rayleigh(scale=2)
       ```
    """
    return Weibull(shape=2.0, scale=scale * sqrt(2))


def _exponential(scale: float) -> Any:
    """Return `Gamma(1, scale)`, the same distribution as `Weibull(1, scale)`."""
    # Imported here because `gamma` imports this module.
    from distribution_algebra.gamma import Gamma

    return Gamma(shape=1.0, scale=scale)
