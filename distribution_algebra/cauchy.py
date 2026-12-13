#!/usr/bin/env python3
r"""The Cauchy distribution, a bell-shaped curve with tails so heavy it has no mean.

A Cauchy variable with location $x_0$ and scale $\gamma > 0$ has density

$$
f(x) = \frac{1}{\pi\gamma} \cdot \frac{\gamma^2}{(x - x_0)^2 + \gamma^2}.
$$

It looks like a Normal curve, but its tails fall off so slowly that the integral
for its mean does not converge, so it has no mean and no variance: `mean` and
`var` are `nan`. Its median and mode are $x_0$, and half of its probability lies
within $\gamma$ of $x_0$. The ratio of two independent centred Normals is Cauchy.

Exact rules, for independent operands and numbers $a \ne 0$, $b$, $c \ne 0$:

* $a \cdot \mathrm{Cauchy}(x_0, \gamma) + b = \mathrm{Cauchy}(a x_0 + b,\ |a| \gamma)$, and
  likewise for division by $a$ and subtraction of $b$.
* $\mathrm{Cauchy}(x_1, \gamma_1) \pm \mathrm{Cauchy}(x_2, \gamma_2)
  = \mathrm{Cauchy}(x_1 \pm x_2,\ \gamma_1 + \gamma_2)$. So the average of $n$
  independent $\mathrm{Cauchy}(x_0, \gamma)$ is $\mathrm{Cauchy}(x_0, \gamma)$ again:
  averaging does not narrow it at all.
* $c / \mathrm{Cauchy}(x_0, \gamma) = \mathrm{Cauchy}\bigl(c x_0 / d,\ |c| \gamma / d\bigr)$
  with $d = x_0^2 + \gamma^2$. In particular $1 / \mathrm{Cauchy}(0, \gamma) =
  \mathrm{Cauchy}(0, 1 / \gamma)$.
* $\mathcal{N}(0, \sigma_1^2) / \mathcal{N}(0, \sigma_2^2) = \mathrm{Cauchy}(0, \sigma_1 / \sigma_2)$.

Every other operation falls back to Monte Carlo sampling. Sampled means and
variances of a Cauchy never settle down, however large the sample, so use
quantiles, `ci` and `P` to describe it.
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
class Cauchy(UnivariateDistribution[np.float64]):
    r"""Cauchy distribution with location $x_0$ and scale $\gamma$.

    Params:
       loc: the location $x_0$, which is the median and the mode.
       scale: the scale $\gamma$, which must be positive. It is half the width of
          the interval around $x_0$ that holds half the probability.

    Example:
       ```python
       from distribution_algebra import Cauchy

       # Where a beam from a lamp spinning at random, 1 m from a wall, hits the wall.
       spot = Cauchy(loc=0.0, scale=1.0)

       # The average of 100 independent spots is just as spread out: Cauchy(0, 1).
       average = sum(Cauchy(loc=0.0, scale=1.0) for _ in range(100)) / 100

       # The middle 50% of spots lies between -1 and 1.
       low, high = spot.ci(0.5)
       ```
    """

    loc: float
    scale: float = field(validator=validators.gt(0.0))

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Cauchy distribution."""
        return self.loc + self.scale * resolve_rng(rng).standard_cauchy(size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.cauchy.pdf(linspace, loc=self.loc, scale=self.scale),
        )

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return scipy's exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return np.asarray(
            scipy.stats.cauchy.cdf(x, loc=self.loc, scale=self.scale), dtype=np.float64
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return scipy's exact survival function $P(X > x)$, accurate far into the upper tail."""
        return np.asarray(
            scipy.stats.cauchy.sf(x, loc=self.loc, scale=self.scale), dtype=np.float64
        )

    def _ppf(self, q: float) -> float:
        """Return scipy's exact inverse CDF at `q`.

        Far enough in a tail (`q` below about `1e-308`) it overflows to an infinity,
        which `quantile` clips to the support.
        """
        with np.errstate(over="ignore"):
            return float(scipy.stats.cauchy.ppf(q, loc=self.loc, scale=self.scale))

    def _isf(self, q: float) -> float:
        """Return scipy's exact inverse survival function at `q`, accurate for tiny `q`.

        Like `_ppf`, it overflows to infinity for `q` below about `1e-308`.
        """
        with np.errstate(over="ignore"):
            return float(scipy.stats.cauchy.isf(q, loc=self.loc, scale=self.scale))

    @property
    def mean(self) -> float:
        """Not defined, so `nan`: the tails are too heavy for the mean to exist."""
        return float("nan")

    @property
    def var(self) -> float:
        """Not defined, so `nan`: without a mean there is no variance."""
        return float("nan")

    @property
    def median(self) -> float:
        r"""Median $x_0$."""
        return self.loc

    @property
    def mode(self) -> float:
        r"""Mode $x_0$."""
        return self.loc

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The whole real line, with the most negative and largest floats standing in for infinity."""
        return np.finfo(np.float64).min, np.finfo(np.float64).max

    def _affine(self, scale: float, shift: float) -> Cauchy:
        r"""Return `scale * self + shift` for a nonzero number `scale`: $\mathrm{Cauchy}(a x_0 + b, |a| \gamma)$."""
        return Cauchy(loc=scale * self.loc + shift, scale=abs(scale) * self.scale)

    def __add__(self, other: Any) -> Any:
        r"""Return `self + other`.

        Two independent Cauchys add exactly, with locations and scales adding up.
        Adding a number shifts the location. Anything else falls back to sampling.
        """
        match other:
            case Cauchy():
                return Cauchy(loc=self.loc + other.loc, scale=self.scale + other.scale)
            case int() | float():
                return self._affine(1.0, other)
            case _:
                return super().__add__(other)

    def __sub__(self, other: Any) -> Any:
        r"""Return `self - other`.

        The difference of two independent Cauchys is Cauchy, with the locations
        subtracted and the scales added. Subtracting a number shifts the location.
        Anything else falls back to sampling.
        """
        match other:
            case Cauchy():
                return Cauchy(loc=self.loc - other.loc, scale=self.scale + other.scale)
            case int() | float():
                return self._affine(1.0, -other)
            case _:
                return super().__sub__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        Multiplying by a number $c \ne 0$ gives $\mathrm{Cauchy}(c x_0, |c| \gamma)$,
        and multiplying by $0$ gives the constant $0$. Anything else falls back to
        sampling.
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

        Dividing by a number $c \ne 0$ gives $\mathrm{Cauchy}(x_0 / c, \gamma / |c|)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other != 0:
                return Cauchy(loc=self.loc / other, scale=self.scale / abs(other))
            case _:
                return super().__truediv__(other)

    def __rtruediv__(self, other: Any) -> Any:
        r"""Return `other / self`.

        For a number $c \ne 0$, $c / \mathrm{Cauchy}(x_0, \gamma)$ is
        $\mathrm{Cauchy}(c x_0 / d,\ |c| \gamma / d)$ with $d = x_0^2 + \gamma^2$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other != 0:
                d = self.loc**2 + self.scale**2
                return Cauchy(loc=other * self.loc / d, scale=abs(other) * self.scale / d)
            case _:
                return super().__rtruediv__(other)

    def __neg__(self) -> Cauchy:
        r"""Return $-\mathrm{Cauchy}(x_0, \gamma) = \mathrm{Cauchy}(-x_0, \gamma)$."""
        return self._affine(-1.0, 0.0)
