#!/usr/bin/env python3
r"""Functions of random variables: `exp`, `log`, `sin`, `cos`, `minimum` and `maximum`.

Each one takes distributions and returns the distribution of the function
applied to them, just as the operators do.

```python
from distribution_algebra import Exponential, Lognormal, Normal, exp, log, minimum, sin

exp(Normal(mean=0, var=1))           # Lognormal, exact.
log(Lognormal(mean=1.0, var=0.5))    # Normal, exact.
sin(Normal(mean=0, var=1))           # Sampled.
minimum(Exponential(rate=2.0), Exponential(rate=3.0))  # Exponential(rate=5), exact.
```

Exact rules:

* $\exp\bigl(\mathcal{N}(\mu, \sigma^2)\bigr)$ is the Lognormal whose logarithm
  is $\mathcal{N}(\mu, \sigma^2)$.
* $\log X$ of a Lognormal $X$ is that Normal.
* The minimum of independent Exponentials is Exponential, with the rates added:
  $\min\bigl(\mathrm{Exp}(\lambda_1), \mathrm{Exp}(\lambda_2)\bigr) = \mathrm{Exp}(\lambda_1 + \lambda_2)$.
  The first of several independent waits ends at the combined rate.
* The minimum of independent Weibulls with the same shape $k$ is Weibull:
  $\min\bigl(\mathrm{Weibull}(k, \lambda_1), \mathrm{Weibull}(k, \lambda_2)\bigr) =
  \mathrm{Weibull}\bigl(k, (\lambda_1^{-k} + \lambda_2^{-k})^{-1/k}\bigr)$. A Weibull with
  shape 1 is an Exponential.
* $e^{\mathrm{Exp}(\lambda)} = \mathrm{Pareto}(\lambda, 1)$, and $\log$ of that Pareto is
  the Exponential again.
* The minimum of independent Paretos with the same scale and location is Pareto, with
  the shapes added: $\min\bigl(\mathrm{Pareto}(\alpha_1, x_m), \mathrm{Pareto}(\alpha_2, x_m)\bigr)
  = \mathrm{Pareto}(\alpha_1 + \alpha_2, x_m)$.
* The minimum of independent Geometrics, `NegativeBinomial(1, p)`, is Geometric:
  $\min\bigl(\mathrm{Geom}(p_1), \mathrm{Geom}(p_2)\bigr) = \mathrm{Geom}\bigl(1 - (1 - p_1)(1 - p_2)\bigr)$.
  Running both trials each round, the first success of either comes when
  either succeeds.
* The minimum and maximum of independent Bernoullis, `Binomial(1, p)`, are
  Bernoullis: $\mathrm{Bernoulli}(p_1 p_2)$ (both happen) and
  $\mathrm{Bernoulli}\bigl(1 - (1 - p_1)(1 - p_2)\bigr)$ (either happens).
* The minimum of $n$ independent $\mathrm{Uniform}(a, b)$ is
  $\mathrm{Beta4}(1, n, a, b)$, and the maximum is $\mathrm{Beta4}(n, 1, a, b)$.
  On $[0, 1]$ these are $\mathrm{Beta}(1, n)$ and $\mathrm{Beta}(n, 1)$. More
  generally, on a shared interval, $\min$ adds the $\beta$ of Betas with
  $\alpha = 1$, and $\max$ adds the $\alpha$ of Betas with $\beta = 1$.

* The minimum or maximum of independent Categoricals (dice), or of a Categorical
  and a whole number, is a Categorical.
* A `Hypergeometric` counts as a Categorical in that rule.
* The minimum or maximum of a `PoissonBinomial` and another `PoissonBinomial` or
  a `Binomial` is a Categorical. For independent $X$ and $Y$,
  $P(\max = k) = P(X = k) P(Y \le k) + P(X < k) P(Y = k)$ and
  $P(\min = k) = P(X = k) P(Y \ge k) + P(X > k) P(Y = k)$.

* The minimum or maximum of a `Mixture` and an independent variable, number or
  `Mixture` is the `Mixture` of the minimum or maximum of each pair of components, with
  the weights multiplied, whenever each of those is exact. This holds because
  $P(\max \le t) = F_{M}(t) F_Y(t) = \sum_i w_i F_i(t) F_Y(t)$, and the same for the
  survival function of the minimum.

Everything else, including every `sin` and `cos`, the minimum or maximum with a
number, and the maximum of Exponentials, falls back to Monte Carlo sampling.
`log` needs a variable that is never zero or negative, and raises `ValueError`
otherwise.

A variable used more than once is one random variable, so `exp(X) - X` draws
`X` once for both terms, and `maximum(X, Y) - minimum(X, Y)` draws `X` and `Y`
once each.
"""

from typing import Any, Literal

import numpy as np

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.categorical import Categorical
from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution
from distribution_algebra.gamma import Gamma
from distribution_algebra.hypergeometric import Hypergeometric
from distribution_algebra.mixture import Mixture
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.pareto import Pareto
from distribution_algebra.poisson_binomial import PoissonBinomial
from distribution_algebra.uniform import Uniform
from distribution_algebra.weibull import Weibull

Variable = UnivariateDistribution[Any] | VectorizedDistribution[Any]
Extremum = Literal["minimum", "maximum"]


def exp(x: Variable) -> Any:
    r"""Return the distribution of $e^X$.

    Exact for a Normal, whose exponential is Lognormal. Sampled otherwise.

    Params:
       x: the random variable $X$.
    """
    return x._exp()


def log(x: Variable) -> Any:
    r"""Return the distribution of the natural logarithm $\log X$.

    Exact for a Lognormal, whose logarithm is Normal. Sampled otherwise.

    Params:
       x: the random variable $X$. It must be positive.

    Raises:
       ValueError: if $X$ can be zero or negative: $P(X \le 0) > 0$ for a named
          distribution, or a sampled one has a value $\le 0$.
    """
    return x._log()


def sin(x: Variable) -> Any:
    r"""Return the distribution of $\sin X$, with $X$ in radians. Always sampled.

    Params:
       x: the random variable $X$.
    """
    return x._sin()


def cos(x: Variable) -> Any:
    r"""Return the distribution of $\cos X$, with $X$ in radians. Always sampled.

    Params:
       x: the random variable $X$.
    """
    return x._cos()


def minimum(x: Variable | float, y: Variable | float, *more: Variable | float) -> Any:
    r"""Return the distribution of the smallest of the arguments, $\min(X, Y, \ldots)$.

    This is the time of the first of several events, or the weakest of several
    parts. The arguments are taken in order, two at a time, so every exact rule
    (see the module docs) applies to each step. Numbers are allowed too:
    `minimum(X, 10)` caps `X` at 10.

    Python's own `min` does not work on distributions, because comparing two of
    them gives an `Event`, not a `bool`.

    Params:
       x: a random variable or a number.
       y: a random variable or a number.
       more: any further random variables or numbers.

    Example:
       ```python
       from distribution_algebra import Exponential, minimum

       # Three parts fail independently, on average after 10, 20 and 20 years.
       # A machine that needs all three fails at the first failure,
       # Exponential(rate=1/10 + 1/20 + 1/20), after 5 years on average.
       parts = [Exponential(rate=1 / 10), Exponential(rate=1 / 20), Exponential(rate=1 / 20)]
       lifetime = minimum(*parts)
       ```
    """
    result = _extremum("minimum", x, y)
    for z in more:
        result = _extremum("minimum", result, z)
    return result


def maximum(x: Variable | float, y: Variable | float, *more: Variable | float) -> Any:
    r"""Return the distribution of the largest of the arguments, $\max(X, Y, \ldots)$.

    This is the time until the last of several tasks is done, or the worst of
    several outcomes. The arguments are taken in order, two at a time, so every
    exact rule (see the module docs) applies to each step. Numbers are allowed
    too: `maximum(X, 0)` is the positive part of `X`.

    Python's own `max` does not work on distributions, because comparing two of
    them gives an `Event`, not a `bool`.

    Params:
       x: a random variable or a number.
       y: a random variable or a number.
       more: any further random variables or numbers.

    Example:
       ```python
       from distribution_algebra import Uniform, maximum

       # The best of three independent bids, each anywhere from 0 to 100,
       # is Beta4(3, 1, 0, 100), with mean 75.
       bids = [Uniform(low=0, high=100) for _ in range(3)]
       best = maximum(*bids)
       ```
    """
    result = _extremum("maximum", x, y)
    for z in more:
        result = _extremum("maximum", result, z)
    return result


def _extremum(kind: Extremum, x: Variable | float, y: Variable | float) -> Any:
    """Return the `kind` (minimum or maximum) of two random variables or numbers.

    A variable compared with itself is itself. Otherwise a named distribution, if
    there is one, goes first, so that its exact rules and sampling apply.
    """
    if x is y:
        return x
    if isinstance(y, UnivariateDistribution) or not isinstance(
        x, UnivariateDistribution | VectorizedDistribution
    ):
        x, y = y, x
    if not isinstance(x, UnivariateDistribution | VectorizedDistribution):
        return min(x, y) if kind == "minimum" else max(x, y)
    return x._minimum(y) if kind == "minimum" else x._maximum(y)


def _power_law(kind: Extremum, x: Any) -> tuple[float, float, float] | None:
    r"""Return `(k, a, b)` if `x` is a Beta with one shape parameter 1 that suits `kind`.

    For a minimum this matches $P(X > t) = ((b - t) / (b - a))^k$ on $[a, b]$,
    which is $\mathrm{Beta4}(1, k, a, b)$. For a maximum it matches
    $P(X \le t) = ((t - a) / (b - a))^k$, which is $\mathrm{Beta4}(k, 1, a, b)$.
    A `Uniform` has $k = 1$ for both, and a `Beta` has $[a, b] = [0, 1]$. Returns
    None for anything else.
    """
    match x:
        case Uniform():
            return 1.0, x.low, x.high
        case Beta():
            shapes, low, high = (x.alpha, x.beta), 0.0, 1.0
        case Beta4():
            shapes, low, high = (x.alpha, x.beta), x.minimum, x.maximum
        case _:
            return None
    fixed, k = shapes if kind == "minimum" else shapes[::-1]
    return (k, low, high) if fixed == 1 else None


def _extremum_of_counts(
    kind: Extremum,
    x: UnivariateDistribution[Any],
    y: UnivariateDistribution[Any],
) -> Categorical:
    r"""Return the exact `kind` of independent whole-number `x` and `y` that start at 0.

    The mass at each $k$ adds products of non-negative masses and tail
    probabilities, so even tiny masses keep their relative accuracy:
    $P(\max = k) = P(X = k) P(Y \le k) + P(X < k) P(Y = k)$, and the same with
    the tails reversed for the minimum.
    """
    top = int(max(x.support[1], y.support[1]))
    k = np.arange(top + 1)
    below_x, below_y = x.cdf(k - 1), y.cdf(k - 1)
    above_x, above_y = x._sf(k), y._sf(k)
    if kind == "maximum":
        mass = x.pdf(k) * (below_y + y.pdf(k)) + below_x * y.pdf(k)
    else:
        mass = x.pdf(k) * (above_y + y.pdf(k)) + above_x * y.pdf(k)
    return Categorical({int(i): float(m) for i, m in zip(k, mass, strict=True)})


def _extremum_of_mixture(kind: Extremum, x: Any, y: Any) -> Any:
    """Return the `kind` of `x` and `y` as a `Mixture`, where one is a mixture, or None.

    The other may be a number or an independent distribution. The result is the
    mixture of the `kind` of every pair of components, so it is None if any pair
    is not exact.
    """
    if not isinstance(x, Mixture):
        x, y = y, x
    if isinstance(y, VectorizedDistribution):
        return None
    if isinstance(y, Mixture):
        others, weights = y.components, [u * v for u in x.weights for v in y.weights]
    else:
        others, weights = (y,), x.weights
    results = [_extremum(kind, a, b) for a in x.components for b in others]
    if any(isinstance(r, VectorizedDistribution) for r in results):
        return None
    return Mixture(results, weights)


def _exact_extremum(kind: Extremum, x: UnivariateDistribution[Any], y: Any) -> Any:
    """Return the exact `kind` (minimum or maximum) of independent `x` and `y`, or None.

    `y` may be any distribution or a number. The rules are listed in the module docs.
    """
    if isinstance(x, Mixture) or isinstance(y, Mixture):
        return _extremum_of_mixture(kind, x, y)
    if isinstance(x, Hypergeometric) and isinstance(y, Categorical | Hypergeometric | int):
        x = x._as_categorical() or x
    match kind, x, y:
        case _, Categorical(), Categorical() | Hypergeometric() | int():
            # Every pair of outcomes is listed (a whole number is a one-outcome Categorical).
            exact = x._combine(y, np.minimum if kind == "minimum" else np.maximum)
            if exact is not None:
                return exact
        case "minimum", Gamma(shape=1), Gamma(shape=1):
            # Exponentials: the rates 1 / scale add up.
            return Gamma(shape=1.0, scale=1 / (1 / x.scale + 1 / y.scale))
        case ("minimum", Weibull(shape=1), Gamma(shape=1)) | ("minimum", Gamma(shape=1), Weibull(shape=1)):
            return Gamma(shape=1.0, scale=1 / (1 / x.scale + 1 / y.scale))
        case "minimum", Weibull(), Weibull() if x.shape == y.shape:
            # P(min > t) multiplies, so the powers scale ** -shape add up. Written
            # relative to the smaller scale, which cannot overflow.
            small, large = sorted((x.scale, y.scale))
            scale = small * (1 + (small / large) ** x.shape) ** (-1 / x.shape)
            if scale > 0:
                return Weibull(shape=x.shape, scale=scale)
        case "minimum", Pareto(), Pareto() if (x.scale, x.loc) == (y.scale, y.loc):
            # P(min > t) multiplies, so the exponents of the same power law add.
            return Pareto(shape=x.shape + y.shape, scale=x.scale, loc=x.loc)
        case "minimum", NegativeBinomial(r=1), NegativeBinomial(r=1):
            # Geometrics: a round fails only when both trials fail.
            return NegativeBinomial(r=1.0, p=1 - (1 - x.p) * (1 - y.p))
        case _, Binomial(n=1), Binomial(n=1):
            p = x.p * y.p if kind == "minimum" else 1 - (1 - x.p) * (1 - y.p)
            return Binomial(n=1, p=p)
    match x, y:
        case (PoissonBinomial(), PoissonBinomial() | Binomial()) | (
            Binomial(),
            PoissonBinomial(),
        ):
            return _extremum_of_counts(kind, x, y)
    match _power_law(kind, x), _power_law(kind, y):
        case (k1, a, b), (k2, a2, b2) if (a, b) == (a2, b2):
            k = k1 + k2
            alpha, beta = (1.0, k) if kind == "minimum" else (k, 1.0)
            if (a, b) == (0.0, 1.0):
                return Beta(alpha=alpha, beta=beta)
            return Beta4(alpha=alpha, beta=beta, minimum=a, maximum=b)
    return None
