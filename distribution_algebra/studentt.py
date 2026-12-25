#!/usr/bin/env python3
r"""Student's t distribution, a bell-shaped curve with heavier tails than the Normal.

A Student's t variable with $\nu > 0$ degrees of freedom, location $\mu$ and scale
$\sigma > 0$ has density

$$
f(x) = \frac{\Gamma\bigl(\frac{\nu + 1}{2}\bigr)}{\sigma \sqrt{\nu\pi}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}
\left(1 + \frac{1}{\nu}\Bigl(\frac{x - \mu}{\sigma}\Bigr)^2\right)^{-\frac{\nu + 1}{2}}.
$$

It looks like a Normal curve, and for large $\nu$ it is one, but the smaller $\nu$
is, the heavier its tails. Its mean is $\mu$ when $\nu > 1$, and it has none
otherwise (`nan`). Its variance is $\sigma^2 \nu / (\nu - 2)$ when $\nu > 2$,
infinite when $1 < \nu \le 2$, and undefined (`nan`) when $\nu \le 1$. Its median
and mode are $\mu$.

It arises when a Normal measurement is divided by an independent estimate of its
own spread: $\mathcal{N}(0, 1) / \sqrt{\chi^2(\nu) / \nu}$ has $\nu$ degrees of
freedom. With $\nu = 1$ it is the Cauchy distribution, so `StudentT(df=1, ...)`
returns a `Cauchy`.

Exact rules, for independent operands and numbers $a \ne 0$, $b$:

* $a \cdot \mathrm{t}_\nu(\mu, \sigma) + b = \mathrm{t}_\nu(a\mu + b,\ |a|\sigma)$,
  and likewise for division by $a$, subtraction of $b$ and negation.
* $\mathcal{N}(0, s^2) / \sqrt{\mathrm{Gamma}(k/2, \theta)}
  = \mathrm{t}_k\bigl(0,\ s \sqrt{2 / (k\theta)}\bigr)$. With $\theta = 2 / k$ the
  divisor is $\sqrt{\chi^2(k) / k}$, so the result is $\mathrm{t}_k(0, s)$.
  The divisor is written `gamma ** 0.5` or `chi_squared ** 0.5`, after dividing a
  `ChiSquared` by its degrees of freedom if you like.

!!! note "Quantiles and tails"

    `quantile`, `cdf` and `P` do not use `scipy.stats.t` in the far tails: its `ppf`
    stops near $7 \times 10^{153}$ and its `cdf` underflows beyond that for small
    $\nu$. They invert the incomplete Beta function directly, so they stay accurate
    down to the smallest probabilities a float can hold.

Every other operation, including the sum of two Student's t variables, falls back to
Monte Carlo sampling.
"""

from __future__ import annotations

from math import exp, inf, log, sqrt
from typing import Any, cast

import numpy as np
import scipy
import scipy.special
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.cauchy import Cauchy
from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass


@frozen(kw_only=True)
class StudentT(UnivariateDistribution[np.float64]):
    r"""Student's t distribution with $\nu$ degrees of freedom, location $\mu$ and scale $\sigma$.

    With `df=1` this is a Cauchy distribution, so constructing one returns a `Cauchy`.

    Params:
       df: the degrees of freedom $\nu > 0$. The smaller it is, the heavier the tails.
          For large $\nu$ the curve is nearly a Normal.
       loc: the location $\mu$, which is the median and the mode.
       scale: the scale $\sigma$, which must be positive. It is not the standard
          deviation: that is $\sigma \sqrt{\nu / (\nu - 2)}$ for $\nu > 2$.

    Example:
       ```python
       from distribution_algebra import ChiSquared, Normal, StudentT

       # The mean of 5 measurements, in cm, with the true spread unknown. A standard
       # Normal error over the square root of (a ChiSquared(4) estimate of the
       # spread, divided by its 4 degrees of freedom) is exactly StudentT with 4
       # degrees of freedom.
       error = Normal(mean=0, var=1) / (ChiSquared(df=4) / 4) ** 0.5
       assert error == StudentT(df=4)

       # Scaling and shifting keep it a StudentT: the same shape around 170 cm.
       height = 170 + 3 * error

       # The middle 95% of heights, wider than a Normal with the same scale.
       low, high = height.ci(0.95)
       ```
    """

    df: float = field(validator=validators.gt(0.0))
    loc: float = 0.0
    scale: float = field(default=1.0, validator=validators.gt(0.0))

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        """Return a `Cauchy` for `df=1`, else a new `StudentT`."""
        if kwargs.get("df") == 1:
            return Cauchy(loc=kwargs.get("loc", 0.0), scale=kwargs.get("scale", 1.0))
        return super().__new__(cls)

    def _lower_quantile(self, q: float) -> float:
        r"""Return the `q`-quantile of the standard $\mathrm{t}_\nu$ for `q` in $[0, 1/2]$.

        scipy's `t.ppf` is wrong far in the tail (it stops near $\pm 7 \times 10^{153}$
        for $\nu$ close to 1, and returns infinity for small `q` and moderate $\nu$), so this
        inverts the regularized incomplete Beta function directly. In the tail
        $P(T \le t) = \frac12 I_z(\nu/2, 1/2)$ with $z = \nu / (\nu + t^2)$, and nearer the
        middle the complement $w = 1 - z$ keeps more digits.
        """
        if q == 0:
            return -inf
        half_df = self.df / 2
        with np.errstate(divide="ignore", over="ignore"):
            if q < 0.25:
                # For z below 1e-20, I_z(a, 1/2) = z**a / (a B(a, 1/2)) up to a relative
                # error of order z, which solves for log z without the underflow that
                # makes `betaincinv` clamp z at the smallest float.
                log_z = (log(2 * q) + log(half_df) + scipy.special.betaln(half_df, 0.5)) / half_df
                if log_z < -46:
                    return -sqrt(self.df) * exp(-log_z / 2)
                z = float(scipy.special.betaincinv(half_df, 0.5, 2 * q))
                return -sqrt(self.df * (1 - z) / z)
            w = float(scipy.special.betaincinv(0.5, half_df, 1 - 2 * q))
            return -sqrt(self.df * w / (1 - w))

    def _lower_tail(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(X \le \mu - |x - \mu|)$ at each point of `x`: the tail on the far side of the centre.

        scipy's `t.cdf` underflows to 0 once $\nu / (\nu + t^2)$ does, which is for
        $|t|$ beyond about $10^{154}$, long before the probability itself does when $\nu$ is
        small. There the incomplete Beta function reduces to its leading term, with
        a relative error of order $\nu / t^2$.
        """
        t = np.abs((np.asarray(x, dtype=np.float64) - self.loc) / self.scale)
        half_df = self.df / 2
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            log_z = log(self.df) - 2 * np.log(np.maximum(t, 1.0))
            far = 0.5 * np.exp(half_df * log_z - log(half_df) - scipy.special.betaln(half_df, 0.5))
            near = scipy.stats.t.cdf(-t, df=self.df)
        return np.asarray(np.where(t > 1e100, far, near), dtype=np.float64)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the cumulative distribution function $P(X \le x)$ at each point of `x`, exactly."""
        lower = self._lower_tail(x)
        return np.where(np.asarray(x) < self.loc, lower, 1 - lower)

    def _sf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the survival function $P(X > x)$ at each point of `x`, exactly in the upper tail."""
        lower = self._lower_tail(x)
        return np.where(np.asarray(x) > self.loc, lower, 1 - lower)

    def _ppf(self, q: float) -> float:
        """Return the inverse of the cumulative distribution function at `q`, accurate in the tails."""
        if q > 0.5:
            return self.loc - self.scale * self._lower_quantile(1 - q)
        return self.loc + self.scale * self._lower_quantile(q)

    def _isf(self, q: float) -> float:
        """Return the inverse of the survival function at `q`, accurate in the upper tail."""
        return 2 * self.loc - self._ppf(q)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Student's t distribution."""
        return self.loc + self.scale * resolve_rng(rng).standard_t(self.df, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.t.pdf(linspace, df=self.df, loc=self.loc, scale=self.scale),
        )

    @property
    def mean(self) -> float:
        r"""Mean $\mu$ when $\nu > 1$, else `nan`: the tails are too heavy for it to exist."""
        return self.loc if self.df > 1 else float("nan")

    @property
    def var(self) -> float:
        r"""Variance $\sigma^2 \nu / (\nu - 2)$ for $\nu > 2$, infinite for $1 < \nu \le 2$, else `nan`."""
        if self.df > 2:
            return self.scale**2 * self.df / (self.df - 2)
        return float("inf") if self.df > 1 else float("nan")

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

    def _affine(self, scale: float, shift: float) -> StudentT:
        r"""Return `scale * self + shift` for a nonzero number `scale`: $\mathrm{t}_\nu(a\mu + b, |a|\sigma)$."""
        return StudentT(df=self.df, loc=scale * self.loc + shift, scale=abs(scale) * self.scale)

    def __add__(self, other: Any) -> Any:
        """Return `self + other`.

        Adding a number shifts the location. Anything else, including another
        Student's t, falls back to sampling.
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

        Multiplying by a number $c \ne 0$ gives $\mathrm{t}_\nu(c\mu, |c|\sigma)$, and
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

        Dividing by a number $c \ne 0$ gives $\mathrm{t}_\nu(\mu / c, \sigma / |c|)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other != 0:
                return self._affine(1 / other, 0.0)
            case _:
                return super().__truediv__(other)

    def __neg__(self) -> StudentT:
        r"""Return $-\mathrm{t}_\nu(\mu, \sigma) = \mathrm{t}_\nu(-\mu, \sigma)$."""
        return self._affine(-1.0, 0.0)
