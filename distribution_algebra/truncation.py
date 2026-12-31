#!/usr/bin/env python3
r"""Truncation: a random variable given that it lies in a range.

`truncate(X, low, high)` is $X$ *given* $low \le X \le high$. Values outside the
range are thrown away and the rest is rescaled so that it still adds up to 1:

$$f_{T}(x) = \frac{f_X(x)}{P(low \le X \le high)} \text{ for } low \le x \le high.$$

For a named distribution the result is an exact `Truncated` distribution with its
own `pdf`, `cdf`, `quantile`, `mean` and `var`. A truncated Normal has closed-form
moments. Truncating a `Mixture` gives a `Mixture` of the truncated components, each
weighted by its old weight times the probability it keeps, then rescaled to add up to 1.

```python
from distribution_algebra import Normal, truncate

height = Normal(mean=170, var=100)
tall = truncate(height, low=185)   # Height of someone known to be over 185.
tall.mean                          # About 189.4, exact.
```
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from math import asinh, ceil, cosh, floor, inf, isfinite, nan, prod, sinh, sqrt
from typing import Any, cast

import attr
import numpy as np
import scipy
import scipy.special
from numpy.typing import NDArray

from distribution_algebra.cauchy import Cauchy
from distribution_algebra.config import Config, RngLike, resolve_rng
from distribution_algebra.distribution import (
    T_in,
    UnivariateDistribution,
    VectorizedDistribution,
)
from distribution_algebra.inverse_gamma import InverseGamma
from distribution_algebra.mixture import Mixture
from distribution_algebra.normal import Normal
from distribution_algebra.pareto import Pareto
from distribution_algebra.studentt import StudentT
from distribution_algebra.weibull import Weibull

# Rejection sampling keeps one draw in every 1 / mass. Below this mass it is too
# wasteful, so `Truncated.draw` samples the inverse cdf instead.
_MIN_REJECTION_MASS = 1e-3
# Discrete truncations with at most this many values are sampled and summarized
# exactly from their probability mass function.
_MAX_DISCRETE_VALUES = 1_000_000
# Discrete upper tails beyond this probability are ignored when summing.
_DISCRETE_TAIL = 1e-15
# Below this many degrees of freedom, a Student's t truncated to an unbounded interval
# takes its moments from a closed form. Above it, numerical integration is accurate, and
# the closed form would lose digits subtracting two nearly equal numbers.
_CLOSED_FORM_T_DF = 10


def _weibull_tail_moments(base: Weibull, low: float) -> tuple[float, float]:
    r"""Return the `(mean, variance)` of a Weibull conditioned to be above `low`.

    With a shape below 1 the tail is too long for numerical integration. With
    $z = (a / \lambda)^k$ at the cut $a$, the moments are $E[X^n \mid X > a] =
    \lambda^n e^{z}\, \Gamma(1 + n / k, z)$, where $\Gamma(s, z)$ is the upper
    incomplete gamma function. Moments beyond the float range are infinite.
    """
    z = (low / base.scale) ** base.shape

    def moment(n: int) -> float:
        """Return the `n`-th moment in units of the scale, computed through logarithms."""
        order = 1 + n / base.shape
        log_upper = scipy.special.gammaln(order) + np.log(scipy.special.gammaincc(order, z))
        with np.errstate(over="ignore"):
            return float(np.exp(log_upper + z))

    first, second = moment(1), moment(2)
    var = inf if second == inf else second - first * first
    return base.scale * first, base.scale * base.scale * var


def _t_tail_moments(base: StudentT, low: float, high: float) -> tuple[float, float]:
    r"""Return the `(mean, variance)` of a Student's t truncated to an interval with an unbounded side.

    With few degrees of freedom the tail is too heavy for numerical integration. The
    mean is infinite when $\nu \le 1$, and otherwise $\mu + \sigma m$ with
    $m = (\nu + a^2) f_\nu(a) / ((\nu - 1)\, S_\nu(a))$, for the standard density
    $f_\nu$ and survival function $S_\nu$ at the finite end $a$, reflected for an
    interval that is unbounded on the left. The variance is infinite when
    $\nu \le 2$, and otherwise $\sigma^2 (s - m^2)$ with
    $s = (\nu + a (\nu - 1) m) / (\nu - 2)$. With both sides unbounded this is the
    untruncated distribution.
    """
    if not (isfinite(low) or isfinite(high)):
        return base.mean, base.var
    sign = 1.0 if isfinite(low) else -1.0
    nu = base.df
    if nu <= 1:
        return sign * inf, inf
    a = (low - base.loc) / base.scale if isfinite(low) else (base.loc - high) / base.scale
    standard = scipy.stats.t(nu)
    edge = float((nu + a * a) * standard.pdf(a) / standard.sf(a))
    m = edge / (nu - 1)
    mean = base.loc + sign * base.scale * m
    if nu <= 2:
        return mean, inf
    second = (nu + a * edge) / (nu - 2)
    return mean, base.scale**2 * (second - m * m)


def _inverse_gamma_tail_moments(base: InverseGamma, low: float) -> tuple[float, float]:
    r"""Return the `(mean, variance)` of an inverse gamma conditioned to be above `low`.

    The tail is too heavy for numerical integration when the shape $\alpha$ is small.
    With $z = \beta / a$ at the cut $a$ and $P$ the regularized lower incomplete gamma
    function, $E[X^n \mid X > a]$ is infinite for $\alpha \le n$, and otherwise
    $\beta^n \frac{\Gamma(\alpha - n)}{\Gamma(\alpha)} \frac{P(\alpha - n, z)}{P(\alpha, z)}$.
    For small $z$ both values of $P$ underflow, so there it is computed as
    $a^n \frac{\alpha}{\alpha - n} \frac{M(1, \alpha - n + 1, z)}{M(1, \alpha + 1, z)}$,
    with Kummer's function $M$.
    """
    alpha, z = base.shape, base.scale / low if low > 0 else inf

    def moment(n: int) -> float:
        r"""Return $E[X^n \mid X > a]$."""
        if alpha <= n:
            return inf
        if z < alpha:
            kummer = scipy.special.hyp1f1(1, alpha - n + 1, z) / scipy.special.hyp1f1(1, alpha + 1, z)
            return float(low**n * (alpha / (alpha - n)) * kummer)
        ratio = scipy.special.gammainc(alpha - n, z) / scipy.special.gammainc(alpha, z)
        poles = prod(alpha - i for i in range(1, n + 1))
        return float(base.scale**n / poles * ratio)

    first, second = moment(1), moment(2)
    var = inf if second == inf else second - first * first
    return first, var


def _as_infinite(value: float) -> float:
    """Map the float64 extremes that stand in for infinite support ends to infinity."""
    finfo = np.finfo(np.float64)
    if value >= finfo.max:
        return inf
    if value <= finfo.min:
        return -inf
    return float(value)


@attr.frozen(kw_only=True)
class Truncated(UnivariateDistribution[T_in]):
    r"""A distribution conditioned to lie in the closed interval [`low`, `high`].

    `Truncated(base=X, low=a, high=b)` is $X$ given $a \le X \le b$. Build one with
    `truncate`. Either end may be infinite, so `truncate(X, low=0)` is $X$ given
    $X \ge 0$.

    `pdf`, `cdf`, `quantile`, `mean`, `var`, `median` and `mode` are exact (no
    sampling) for every named base distribution. A truncated Normal uses its closed
    form. For other continuous bases, `mean` and `var` are computed by numerical
    integration; for discrete bases, by summing the probability mass function.

    Adding, subtracting, multiplying or dividing by a number stays exact whenever the
    base distribution has an exact rule for it, so `2 * truncate(Normal(...), low=0)`
    is a truncated Normal. Everything else falls back to sampling.

    Attributes:
       base: the distribution being truncated.
       low: lower end of the interval, included. Defaults to minus infinity.
       high: upper end of the interval, included. Defaults to plus infinity.

    Raises:
       ValueError: if `low > high`, if `low == high` for a continuous base, or if
          the base has no probability in [`low`, `high`].
    """

    base: UnivariateDistribution[T_in]
    low: float = attr.field(default=-inf, converter=float)
    high: float = attr.field(default=inf, converter=float)

    @high.validator
    def _check_interval(self, _: attr.Attribute[float], high: float) -> None:
        """Reject an empty interval, or one the base distribution puts no probability in.

        Raises:
           ValueError: if `low > high`, if `low == high` for a continuous base, or if
              the base has no probability in [`low`, `high`] (except for a Normal base,
              whose closed form copes with an underflowed mass).
        """
        if not self.low <= high:
            raise ValueError(f"Truncation needs low <= high, got [{self.low}, {high}].")
        if self.base.is_continuous and self.low == high:
            raise ValueError(
                f"Truncating a continuous distribution to the single point {high}"
                " leaves no probability."
            )
        # A truncated Normal stays exact even where its mass underflows to 0.
        if not self.mass > 0 and not isinstance(self.base, Normal):
            raise ValueError(
                f"{self.base} has no probability in [{self.low}, {self.high}],"
                " so it cannot be truncated there."
            )

    @property
    def is_continuous(self) -> bool:
        """Same as the base distribution's."""
        return self.base.is_continuous

    # ---- Normalization -------------------------------------------------------

    @property
    def _cdf_below(self) -> float:
        r"""$P(X < low)$ for the base distribution $X$."""
        if self.low == -inf:
            return 0.0
        if self.is_continuous:
            return float(self.base.cdf(self.low))
        return float(self.base.cdf(ceil(self.low) - 1))

    @property
    def _cdf_up_to(self) -> float:
        r"""$P(X \le high)$ for the base distribution $X$."""
        if self.high == inf:
            return 1.0
        return float(self.base.cdf(self.high))

    @property
    def _sf_from(self) -> float:
        r"""$P(X \ge low)$ for the base distribution $X$.

        Only used in the upper tail, where `low` is always finite.
        """
        if self.is_continuous:
            return float(self.base._sf(self.low))
        return float(self.base._sf(ceil(self.low) - 1))

    @property
    def _sf_above(self) -> float:
        r"""$P(X > high)$ for the base distribution $X$."""
        if self.high == inf:
            return 0.0
        return float(self.base._sf(self.high))

    @property
    def _in_upper_tail(self) -> bool:
        """True when the interval starts above the base's median.

        There, probabilities are computed from the survival function, which keeps
        its precision far into the upper tail where the cdf is indistinguishable
        from 1.
        """
        return self._cdf_below > 0.5

    @property
    def mass(self) -> float:
        r"""Probability $P(low \le X \le high)$ that the base distribution keeps."""
        if self._in_upper_tail:
            return self._sf_from - self._sf_above
        return self._cdf_up_to - self._cdf_below

    # ---- Closed form for the truncated Normal ---------------------------------

    def _truncnorm(self) -> Any:
        """Return scipy's frozen truncated Normal, or None for other bases."""
        if not isinstance(self.base, Normal):
            return None
        mean, std = self.base.mean, sqrt(self.base.var)
        return scipy.stats.truncnorm(
            (self.low - mean) / std, (self.high - mean) / std, loc=mean, scale=std
        )

    # ---- Discrete helpers ------------------------------------------------------

    def _discrete_table(self) -> tuple[NDArray[np.int_], NDArray[np.float64]] | None:
        """Return the values of a discrete truncation and their probabilities.

        The upper end is extended until the probabilities become negligible, so an
        unbounded truncation such as `truncate(Poisson(lam=3), low=1)` is covered.
        Returns None for continuous bases, or if there are too many values to list.
        """
        if self.is_continuous:
            return None
        support_low, support_high = self.support
        low, high = int(support_low), int(support_high)
        if not self._in_upper_tail:
            # Skip a lower tail of negligible probability, such as the first few
            # million values of Binomial(n=10**7, p=0.5).
            start = self.base._ppf(self._cdf_below + _DISCRETE_TAIL * self.mass)
            # scipy's inverse cdf can return nan for very large Poisson rates.
            if isfinite(start):
                low = max(low, int(start) - 1)
        width = 1024
        while True:
            top = min(high, low + width)
            values = np.arange(low, top + 1, dtype=np.int_)
            masses = np.asarray(self.base.pdf(cast(NDArray[T_in], values)), dtype=np.float64)
            negligible = 0 < masses.max() and masses[-1] <= _DISCRETE_TAIL * masses.max()
            if top == high or (negligible and masses[-1] <= masses[-2]):
                return values, masses / masses.sum()
            if width >= _MAX_DISCRETE_VALUES:
                return None
            width *= 2

    # ---- Distribution interface ------------------------------------------------

    def pdf(self, linspace: NDArray[T_in]) -> NDArray[np.float64]:
        """Return the truncated density (or mass) at each point of `linspace`.

        This is the base's density divided by `mass` inside [`low`, `high`], and 0 outside.
        """
        truncnorm = self._truncnorm()
        if truncnorm is not None:
            return np.asarray(truncnorm.pdf(linspace), dtype=np.float64)
        x = np.asarray(linspace)
        inside = (x >= self.low) & (x <= self.high)
        density = np.asarray(self.base.pdf(linspace), dtype=np.float64) / self.mass
        return np.where(inside, density, 0.0)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(T \le x)$ at each point of `x`, exactly.

        Outside the interval it is 0 below `low` and 1 from `high` on. In the upper tail
        it is computed from the base's survival function, so it keeps its precision
        where the base's cdf rounds to 1.
        """
        truncnorm = self._truncnorm()
        if truncnorm is not None:
            return np.asarray(truncnorm.cdf(x), dtype=np.float64)
        points = np.asarray(x, dtype=np.float64)
        clipped = np.clip(points, self.low, self.high)
        if self._in_upper_tail:
            kept = self._sf_from - np.asarray(self.base._sf(clipped), dtype=np.float64)
        else:
            kept = np.asarray(self.base.cdf(clipped), dtype=np.float64) - self._cdf_below
        result = kept / self.mass
        result = np.where(points < self.low, 0.0, np.clip(result, 0.0, 1.0))
        return np.asarray(np.where(points >= self.high, 1.0, result), dtype=np.float64)

    def _ppf(self, q: float) -> float:
        """Return the exact inverse cdf at `q`.

        It maps `q` to the matching probability of the base distribution and inverts
        the base there, using the survival function in the upper tail.
        """
        truncnorm = self._truncnorm()
        if truncnorm is not None:
            return float(truncnorm.ppf(q))
        table = self._discrete_table()
        if table is not None:
            values, probabilities = table
            index = np.searchsorted(np.cumsum(probabilities), q - 1e-12, side="left")
            return float(values[min(int(index), len(values) - 1)])
        return self._inverse_cdf_from_base()(q)

    def _inverse_cdf_from_base(self) -> Callable[[float], float]:
        """Return the inverse cdf as a function that inverts the base distribution directly.

        This skips the probability table that `_ppf` uses for discrete bases, and it
        is exact up to rounding to whole numbers. The base probabilities it needs are
        computed once, here, so the function is cheap to call many times.
        """
        low, high, mass = self.low, self.high, self.mass
        base = self.base
        if self._in_upper_tail:
            above = self._sf_above

            def inverse(q: float) -> float:
                """Invert the base's survival function, which keeps its precision here."""
                return min(max(base._isf(above + (1.0 - q) * mass), low), high)

        else:
            below = self._cdf_below

            def inverse(q: float) -> float:
                """Invert the base's cdf."""
                return min(max(base._ppf(below + q * mass), low), high)

        return inverse

    def draw(self, size: int, rng: RngLike = None) -> NDArray[T_in]:
        """Draw `size` values from the truncated distribution.

        Truncated Normals and discrete truncations are sampled exactly. Other
        bases use rejection sampling: draw from the base and keep the values that
        fall inside [`low`, `high`]. When the base keeps less than 0.1% of its
        probability there, an inverse-cdf sample on a fine grid is used instead.
        """
        generator = resolve_rng(rng)
        truncnorm = self._truncnorm()
        if truncnorm is not None:
            return cast(NDArray[T_in], truncnorm.rvs(size=size, random_state=generator))
        if not self.is_continuous:
            table = self._discrete_table()
            if table is not None:
                values, probabilities = table
                return cast(NDArray[T_in], generator.choice(values, size=size, p=probabilities))
        if self.mass >= _MIN_REJECTION_MASS:
            return self._rejection_sample(size, generator)
        return self._grid_inverse_cdf_sample(size, generator)

    def _rejection_sample(self, size: int, rng: np.random.Generator) -> NDArray[T_in]:
        """Draw from the base and keep values inside [`low`, `high`] until `size` are kept."""
        kept: list[NDArray[T_in]] = []
        remaining = size
        while remaining > 0:
            batch = self.base.draw(size=ceil(1.2 * remaining / self.mass) + 16, rng=rng)
            batch = batch[(batch >= self.low) & (batch <= self.high)][:remaining]
            kept.append(batch)
            remaining -= len(batch)
        return np.concatenate(kept)

    def _grid_inverse_cdf_sample(self, size: int, rng: np.random.Generator) -> NDArray[T_in]:
        """Draw `size` values by inverting the cdf, interpolated between 4096 quantiles.

        A discrete variable picks one of the quantiles instead. Used when the interval holds too little of the base's probability for rejection
        sampling to be practical.
        """
        # Midpoints of 4096 equal-probability bins, to stay off the infinite ends.
        grid = (np.arange(4096) + 0.5) / 4096
        low, high = self.support
        inverse = self._inverse_cdf_from_base()
        quantiles = np.clip([inverse(q) for q in grid], low, high)
        uniform = rng.uniform(size=size)
        if self.is_continuous:
            return cast(NDArray[T_in], np.interp(uniform, grid, quantiles))
        # A discrete variable takes only its own values, so pick a quantile instead of
        # interpolating between two of them, which would land between outcomes.
        picked = np.asarray(quantiles)[np.minimum((uniform * 4096).astype(np.int_), 4095)]
        return cast(NDArray[T_in], picked.astype(np.int_))

    @property
    def mean(self) -> float:
        """Mean of the truncated distribution, computed exactly."""
        return self._moments()[0]

    @property
    def var(self) -> float:
        """Variance of the truncated distribution, computed exactly."""
        return self._moments()[1]

    def _moments(self) -> tuple[float, float]:
        """Return the exact `(mean, variance)` of the truncated distribution.

        Truncated Normals use scipy's closed form. A Cauchy truncated to an unbounded
        interval has an infinite or undefined mean. A Student's t with few degrees of
        freedom has a closed form there (see `_t_tail_moments`). Discrete bases sum over their
        probability mass table. Other continuous bases integrate the density
        numerically between quantiles.
        """
        truncnorm = self._truncnorm()
        if truncnorm is not None:
            mean, var = truncnorm.stats(moments="mv")
            return float(mean), float(var)
        low, high = (_as_infinite(float(end)) for end in self.support)
        if isinstance(self.base, Cauchy) and not (isfinite(low) and isfinite(high)):
            # A Cauchy keeps its heavy tail on every unbounded side. With one such side
            # the mean runs off to that side and the variance is infinite. With both,
            # the truncation is the Cauchy itself, which has neither.
            if isfinite(low):
                return inf, inf
            if isfinite(high):
                return -inf, inf
            return nan, nan
        if isinstance(self.base, Weibull) and self.base.shape < 1 and not isfinite(high):
            return _weibull_tail_moments(self.base, low)
        if isinstance(self.base, InverseGamma) and not isfinite(high):
            return _inverse_gamma_tail_moments(self.base, low)
        if isinstance(self.base, Pareto) and not isfinite(high):
            # Above any point a Pareto is a Pareto again, starting there.
            tail = Pareto(shape=self.base.shape, scale=low - self.base.loc, loc=self.base.loc)
            return tail.mean, tail.var
        if (
            isinstance(self.base, StudentT)
            and self.base.df < _CLOSED_FORM_T_DF
            and not (isfinite(low) and isfinite(high))
        ):
            return _t_tail_moments(self.base, low, high)
        if not self.is_continuous:
            table = self._discrete_table()
            if table is not None:
                values, probabilities = table
                mean = float(np.dot(values, probabilities))
                return mean, float(np.dot((values - mean) ** 2, probabilities))
            sample = self.to_vectorized()
            return float(sample.mean), float(sample.var)
        # Integrate piece by piece between quantiles, so that every piece holds a
        # known share of the probability and narrow peaks are not missed. Where the
        # base has an exact inverse cdf, a piece with finite ends is integrated
        # over probability, as the integral of the inverse cdf, which is bounded there.
        # The density need not be: Beta, Gamma and Chi-squared densities with a shape
        # below 1 are infinite at 0 or 1, and integrating them over x silently loses
        # accuracy. If the piece reaches infinity or far out into an unbounded tail,
        # or the base's inverse cdf is itself sampled, the piece is integrated over x
        # instead. A heavy tail can stretch such a piece over many orders of
        # magnitude, so a finite piece is stepped through on a sinh scale: linear near
        # the median, logarithmic far out.
        low, high = self.support
        probabilities = (0.0, 0.001, 0.1, 0.5, 0.9, 0.999, 1.0)
        cuts = [
            _as_infinite(float(low)),
            *(float(self.quantile(q)) for q in probabilities[1:-1]),
            _as_infinite(float(high)),
        ]
        exact_ppf = type(self.base)._has_exact_ppf()
        inverse = self._inverse_cdf_from_base()
        mass = self.mass
        base_low, base_high = (_as_infinite(float(end)) for end in self.base.support)
        # `quad` stops at an absolute error `epsabs`, so integrate x measured from the
        # median in units of the 10%-90% spread, whatever the scale of x. Its default
        # of 1.5e-8 left variances off by up to 1e-6; 1e-13 is near double precision.
        center = cuts[3]
        scale = (cuts[4] - cuts[2]) or 1.0

        def density(x: float) -> float:
            """Return the truncated density at a single point `x` inside the interval."""
            return float(self.base.pdf(np.asarray(x))) / mass

        def integrate_piece(
            function: Callable[[float], float],
            q_low: float,
            q_high: float,
            x_low: float,
            x_high: float,
        ) -> float:
            """Return the integral of `function` against the distribution over one piece."""
            # The inverse cdf is too steep to integrate on a piece that reaches far
            # out into an unbounded tail, and `quad` does not always notice.
            far_out = (x_high > center + 10 * scale and base_high == inf) or (
                x_low < center - 10 * scale and base_low == -inf
            )
            if exact_ppf and not far_out and isfinite(x_low) and isfinite(x_high):
                # The inverse cdf is bounded and monotone here, so a warning that `quad`
                # cannot reach its tolerance is about rounding, not a wrong answer.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", scipy.integrate.IntegrationWarning)
                    return float(
                        scipy.integrate.quad(
                            lambda q: function(inverse(q)), q_low, q_high, epsabs=1e-13, limit=200
                        )[0]
                    )

            def integrand(x: float) -> float:
                """Return `function` weighted by the density at `x`."""
                return function(x) * density(x)

            if not (isfinite(x_low) and isfinite(x_high)):
                # `quad` looks for the mass of an infinite piece about one unit from its
                # end, so step through it in units of the spread.
                end, sign = (x_low, 1.0) if isfinite(x_low) else (x_high, -1.0)

                def tail(t: float) -> float:
                    """Return `integrand` after substituting `x = end + sign * scale * t`."""
                    return integrand(end + sign * scale * t) * scale

                return float(scipy.integrate.quad(tail, 0.0, inf, epsabs=1e-13, limit=200)[0])

            def stretched(u: float) -> float:
                """Return `integrand` after substituting `x = center + scale * sinh(u)`."""
                return integrand(center + scale * sinh(u)) * scale * cosh(u)

            u_low, u_high = (asinh((x - center) / scale) for x in (x_low, x_high))
            return float(scipy.integrate.quad(stretched, u_low, u_high, epsabs=1e-13, limit=200)[0])

        def integrate(function: Callable[[float], float]) -> float:
            """Return the expectation of `function` of the truncated variable, piece by piece."""
            pieces = zip(probabilities, probabilities[1:], cuts, cuts[1:], strict=False)
            return sum(integrate_piece(function, *piece) for piece in pieces)

        mean = center + scale * integrate(lambda x: (x - center) / scale)
        var = scale**2 * integrate(lambda x: ((x - mean) / scale) ** 2)
        return float(mean), float(var)

    @property
    def median(self) -> float:
        """Exact median, the 0.5 quantile of the truncated distribution."""
        return float(self.quantile(0.5))

    @property
    def mode(self) -> float:
        """Mode of the truncated distribution, assuming the base has a single peak.

        It is the base distribution's mode, moved onto the nearest end of the
        interval if it lies outside.
        """
        low, high = self.support
        return float(np.clip(self.base.mode, low, high))

    @property
    def support(self) -> tuple[T_in, T_in]:
        """The base's support, narrowed to [`low`, `high`].

        For a discrete base the ends are rounded inwards to whole numbers.
        """
        base_low, base_high = self.base.support
        if self.is_continuous:
            low = max(float(base_low), self.low)
            high = min(float(base_high), self.high)
            return cast(tuple[T_in, T_in], (np.float64(low), np.float64(high)))
        # Compare as Python ints: float(base_high) may round past the int64 range.
        int_low, int_high = int(base_low), int(base_high)
        if isfinite(self.low):
            int_low = max(int_low, ceil(self.low))
        if isfinite(self.high):
            int_high = min(int_high, floor(self.high))
        return cast(tuple[T_in, T_in], (np.int_(int_low), np.int_(int_high)))

    # ---- Exact affine rules ------------------------------------------------------

    def _affine(self, scale: float, shift: float) -> Any:
        """Return `scale * self + shift` exactly, or None if the base has no exact rule."""
        new_base: Any = self.base
        if scale != 1:
            new_base = new_base * scale
        if shift != 0 and isinstance(new_base, UnivariateDistribution):
            new_base = new_base + shift
        if not isinstance(new_base, UnivariateDistribution):
            return None
        ends = sorted((self.low * scale + shift, self.high * scale + shift))
        return Truncated(base=new_base, low=ends[0], high=ends[1])

    def __add__(self, other: Any) -> Any:
        """Return `self + other`; adding a finite number shifts both the base and the interval."""
        match other:
            case int() | float() if isfinite(other):
                result = self._affine(1, other)
                return super().__add__(other) if result is None else result
            case _:
                return super().__add__(other)

    def __sub__(self, other: Any) -> Any:
        """Return `self - other`; subtracting a finite number shifts both the base and the interval."""
        match other:
            case int() | float() if isfinite(other):
                result = self._affine(1, -other)
                return super().__sub__(other) if result is None else result
            case _:
                return super().__sub__(other)

    def __mul__(self, other: Any) -> Any:
        """Return `self * other`.

        Multiplying by a finite nonzero number scales the base and the interval (the ends
        swap for a negative number), whenever the base has an exact rule for scaling.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if isfinite(other) and other != 0:
                result = self._affine(other, 0)
                return super().__mul__(other) if result is None else result
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        """Return `self / other`, which is `self * (1 / other)` for a finite nonzero number."""
        match other:
            case int() | float() if isfinite(other) and other != 0:
                result = self._affine(1 / other, 0)
                return super().__truediv__(other) if result is None else result
            case _:
                return super().__truediv__(other)

    def __neg__(self) -> Any:
        """Return `-self`, the negated base truncated to [`-high`, `-low`], when the base can be negated exactly."""
        result = self._affine(-1, 0)
        return super().__neg__() if result is None else result


def _truncated_mixture(mixture: Mixture[Any], low: float, high: float) -> Mixture[Any]:
    """Return `mixture` given that it lies in [`low`, `high`], as a mixture of truncated components.

    Each component is truncated, and its weight is multiplied by the probability
    it keeps, then all weights are rescaled to add up to 1. Components with no
    probability in the interval drop out.

    Raises:
       ValueError: if no component has probability in the interval.
    """
    parts, weights = [], []
    for weight, component in zip(mixture.weights, mixture.components, strict=True):
        try:
            kept = Truncated(base=component, low=low, high=high).mass
        except ValueError:
            continue
        parts.append(truncate(component, low, high))
        weights.append(weight * kept)
    total = sum(weights)
    if not total > 0:
        raise ValueError(f"{mixture} has no probability in [{low}, {high}], so it cannot be truncated there.")
    return Mixture(parts, [w / total for w in weights])


def truncate(
    distribution: UnivariateDistribution[Any] | VectorizedDistribution[Any],
    low: float = -inf,
    high: float = inf,
) -> Any:
    r"""Return `distribution` given that it lies in [`low`, `high`].

    Params:
       distribution: a named or sampled distribution.
       low: lower end, included. Defaults to minus infinity (no lower end).
       high: upper end, included. Defaults to plus infinity (no upper end).

    Returns:
       For a named distribution, an exact `Truncated` distribution. Truncating a
       `Truncated` distribution again narrows its interval. For a
       `VectorizedDistribution`, the sample values inside the interval, resampled
       with replacement back to the original sample size so that the result
       combines with other samples.

    Raises:
       ValueError: if no probability (or no sample value) lies in [`low`, `high`].
    """
    match distribution:
        case Mixture():
            return _truncated_mixture(distribution, low, high)
        case Truncated():
            return Truncated(
                base=distribution.base,
                low=max(distribution.low, low),
                high=min(distribution.high, high),
            )
        case UnivariateDistribution():
            return Truncated(base=distribution, low=low, high=high)
        case _:
            sample = distribution.sample
            kept = sample[(sample >= low) & (sample <= high)]
            if len(kept) == 0:
                raise ValueError(f"No sample values lie in [{low}, {high}].")
            return VectorizedDistribution(
                sample=Config.rng.choice(kept, size=len(sample), replace=True),
                is_continuous=distribution.is_continuous,
            )
