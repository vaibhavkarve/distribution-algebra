#!/usr/bin/env python3
r"""The Cauchy distribution, a bell-shaped curve with tails so heavy it has no mean.

A Cauchy variable with location $x_0$ and scale $\gamma > 0$ has density

$$
f(x) = \frac{1}{\pi\gamma} \cdot \frac{\gamma^2}{(x - x_0)^2 + \gamma^2}.
$$

It looks like a Normal curve, but its tails fall off so slowly that the integral
for its mean does not converge, so it has no mean and no variance: `mean` and
`var` are `nan`. Its median and mode are $x_0$, and half of its probability lies
within $\gamma$ of $x_0$. The ratio of two independent centered Normals is Cauchy.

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

from math import exp, log
from typing import Any, Self, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.fitting import (
    Fit,
    Quantile,
    bracket_quantiles,
    check_brackets,
    check_quantiles,
    fit_grouped,
    maximize,
    prepare,
    summarize,
    weighted_quantile,
)

_POLISH_STEPS = 500
"""Number of EM steps that finish a Cauchy fit."""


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

    _scipy = scipy.stats.cauchy

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `cauchy` keyword arguments for these parameters."""
        return {"loc": self.loc, "scale": self.scale}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Cauchy distribution."""
        return self.loc + self.scale * resolve_rng(rng).standard_cauchy(size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.cauchy.pdf(linspace, loc=self.loc, scale=self.scale),
        )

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

    @classmethod
    def fit(cls, data: ArrayLike, *, weights: ArrayLike | None = None) -> Fit[Cauchy]:
        """Fit a Cauchy to `data` by maximum likelihood.

        A Cauchy has no mean or variance to match, so there is no method of moments.
        The search starts from the quartiles of the data.

        Params:
           data: the observed values.
           weights: how much each value counts. Defaults to equal weights.

        Raises:
           ValueError: if there is no data, a value is not finite, the weights are
              invalid, or half or more of the weight sits on one value.
        """
        x, w = prepare(data, weights)
        start = cls.from_quantiles(
            (0.25, weighted_quantile(x, w, 0.25)), (0.75, weighted_quantile(x, w, 0.75))
        )

        def neg_log_likelihood(theta: NDArray[np.float64]) -> float:
            """Return minus the log-likelihood for location `start.loc + start.scale * theta[0]` and scale `exp(theta[1])`."""
            with np.errstate(all="ignore"):
                loc = start.loc + start.scale * theta[0]
                scale = np.exp(theta[1])
                value = -np.sum(w * (-np.log(scale) - np.log1p(((x - loc) / scale) ** 2)))
            return float(value) if np.isfinite(value) else float("inf")

        # The location is searched in units of the starting scale, so the optimizer's
        # tolerance means the same thing for data of any size.
        shift, log_scale = maximize(neg_log_likelihood, [0.0, float(np.log(start.scale))])
        loc, scale = float(start.loc + start.scale * shift), float(np.exp(log_scale))
        # The search stops a little short of the peak on a flat likelihood, so polish it.
        loc, scale = cls._polish(x, w, loc, scale)
        return summarize(cls(loc=loc, scale=scale), x, w)

    @staticmethod
    def _polish(
        x: NDArray[np.float64], w: NDArray[np.float64], loc: float, scale: float
    ) -> tuple[float, float]:
        """Return `loc` and `scale` after a few expectation-maximization steps for a Cauchy.

        The steps never lower the likelihood and depend on the data only through the
        weights, so weighted and repeated values end at one answer.
        """
        for _ in range(_POLISH_STEPS):
            with np.errstate(all="ignore"):
                pull = w / (1.0 + ((x - loc) / scale) ** 2)
                next_loc = float(np.sum(pull * x) / np.sum(pull))
                next_scale = float(np.sqrt(2.0 * np.sum(pull * (x - next_loc) ** 2) / np.sum(w)))
            if not (np.isfinite(next_loc) and np.isfinite(next_scale) and next_scale > 0):
                break  # The data are too small or too spread for the steps to be computed.
            loc, scale = next_loc, next_scale
        return loc, scale

    def _unconstrained(self) -> list[float]:
        """Return the parameters as unbounded numbers, for a likelihood search to move."""
        return [self.loc, log(self.scale)]

    @classmethod
    def _from_unconstrained(cls, theta: NDArray[np.float64]) -> Cauchy:
        """Return the Cauchy with the unbounded parameters `theta`."""
        return cls(loc=float(theta[0]), scale=exp(float(theta[1])))

    @classmethod
    def fit_brackets(cls, edges: ArrayLike, counts: ArrayLike) -> Fit[Cauchy]:
        """Fit a Cauchy to counts of observations in value ranges, by maximum likelihood.

        Params:
           edges: the range boundaries in increasing order, one more than `counts`.
              The first may be `-inf` and the last `inf`.
           counts: the number of observations between each pair of edges.

        Raises:
           ValueError: if the edges and counts are invalid, or the quartiles of the
              counts coincide.
        """
        e, c = check_brackets(edges, counts)
        start = cls.from_quantiles(*bracket_quantiles(e, c))

        return fit_grouped(cls._from_unconstrained, start._unconstrained(), e, c)

    @classmethod
    def from_quantiles(cls, low: Quantile, high: Quantile) -> Self:
        """Return the Cauchy with the given two quantiles.

        Params:
           low: a probability and the value below which that share lies.
           high: the same for a larger probability and value.

        Raises:
           ValueError: if the probabilities are not increasing inside (0, 1) or the
              values are not increasing.
        """
        check_quantiles(low, high)
        (p1, x1), (p2, x2) = low, high
        t1, t2 = np.tan(np.pi * (np.array([p1, p2]) - 0.5))
        scale = (x2 - x1) / (t2 - t1)
        return cls(loc=float(x1 - scale * t1), scale=float(scale))
