#!/usr/bin/env python3
r"""Mixtures: a random variable that is one of several, picked at random.

`Mixture([X, Y], [0.3, 0.7])` is $X$ with probability 0.3 and $Y$ otherwise. Use it
to model scenarios: a project that finishes on time or runs late, a measurement
that is usually fine but sometimes an outlier, a population made of two groups.
Any number of components works, with any weights that add up to 1:

```python
from distribution_algebra import Mixture, Normal

# Usually 10 days, but 20% of the time a delay makes it 25 days.
duration = Mixture([Normal(mean=10, var=4), Normal(mean=25, var=9)], [0.8, 0.2])
duration.mean  # 13.0, exact.
```

Everything is exact, with no sampling. With weights $w_i$, the pdf (or mass
function) and the cdf are the weighted sums of the components'. The mean is
$\sum_i w_i \mu_i$ and, by the law of total variance, the variance is
$\sum_i w_i \left(\sigma_i^2 + (\mu_i - \mu)^2\right)$. The quantiles invert the
cdf exactly. All components are continuous or all are discrete.

Arithmetic stays exact where each component's does. Adding, subtracting, multiplying,
dividing or raising to a power, with a number or an independent distribution (or mixture),
and negation, `abs`, `exp` and `log`, apply the operation to every component and keep the
weights. The minimum or maximum with an independent variable (or a number), `truncate`
and `given` are exact too, as described in `functions` and `truncation`. When a
component has no exact rule, the result is sampled, as are `sin` and `cos`.

To fit a mixture to data with two clusters, use `Mixture.fit` for raw observations,
continuous or counts, or `Mixture.fit_brackets` for counts in value ranges:

```python
from distribution_algebra import Lognormal, Mixture

rents = [900, 1_000, 1_100, 2_400, 2_600, 2_800, 3_000]
fit = Mixture.fit(rents, Lognormal, components=2)
fit.distribution.components  # Two Lognormals, one per cluster.
```

Pass `components=range(1, 4)` to let the data choose the number of components by the
Bayesian information criterion.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import permutations
from math import ceil, floor, inf, isinf, log
from typing import Any, TypeVar, cast

import attr
import attrs
import numpy as np
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.beta import Beta
from distribution_algebra.binomial import Binomial
from distribution_algebra.categorical import Categorical
from distribution_algebra.cauchy import Cauchy
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import (
    T_in,
    UnivariateDistribution,
    VectorizedDistribution,
)
from distribution_algebra.fitting import (
    Fit,
    bracket_probabilities,
    bracket_summary,
    check_brackets,
    prepare,
    require_whole,
    summarize,
)
from distribution_algebra.gamma import Gamma
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson

Family = type[Normal] | type[Lognormal] | type[Gamma] | type[Beta] | type[ChiSquared] | type[Cauchy]
"""The continuous distributions a mixture can be fitted with."""
CountFamily = type[Poisson] | type[Binomial] | type[NegativeBinomial] | type[Categorical]
"""The distributions of whole numbers that `Mixture.fit` can fit a mixture with."""

# The smallest rate a Poisson component takes, for a cluster made only of zeros.
_MIN_RATE = 1e-12
# A Negative Binomial component whose counts vary no more than a Poisson's gets this
# `r`, at which it matches the Poisson to about a millionth.
_POISSON_LIMIT = 1e6

F = TypeVar("F")

_MAX_ITERATIONS = 200
# Expectation-maximization stops when the log-likelihood per observation gains less.
_TOLERANCE = 1e-6

_FLOAT_MAX = float(np.finfo(np.float64).max)
# The mode is looked for on this many points between the lowest and highest
# component modes.
_MODE_GRID = 10_001


def _is_probability_vector(weights: Sequence[float]) -> bool:
    """Return whether `weights` are non-negative and add up to 1, up to rounding."""
    return all(w >= 0 for w in weights) and bool(
        np.isclose(sum(weights), 1.0, rtol=0, atol=1e-9)
    )


@attr.frozen
class Mixture(UnivariateDistribution[T_in]):
    r"""A random variable that is one of several components, chosen with given odds.

    Params:
       components: the distributions to choose from. All continuous or all discrete.
       weights: the probability of choosing each component, in the same order. They
          must be non-negative and add up to 1.

    Raises:
       ValueError: if there are no components, the weights and components differ in
          number, the weights are negative or do not add up to 1, or the components
          mix continuous and discrete distributions.

    Example:
       ```python
       from distribution_algebra import Mixture, Normal, P

       # A coin flip decides between two bells.
       bimodal = Mixture([Normal(mean=-2, var=1), Normal(mean=2, var=1)], [0.5, 0.5])
       P(bimodal > 0)  # 0.5 up to the tiny tail of each bell, exact.
       ```
    """

    components: tuple[UnivariateDistribution[T_in], ...] = attr.field(converter=tuple)
    weights: tuple[float, ...] = attr.field(converter=lambda w: tuple(float(x) for x in w))

    @weights.validator
    def _check(self, _: attr.Attribute[tuple[float, ...]], weights: tuple[float, ...]) -> None:
        """Reject inconsistent components and weights.

        Raises:
           ValueError: as described on the class.
        """
        if not self.components:
            raise ValueError("A mixture needs at least one component.")
        if len(weights) != len(self.components):
            raise ValueError(
                f"{len(self.components)} components need as many weights, got {len(weights)}."
            )
        if not _is_probability_vector(weights):
            raise ValueError(
                f"weights must be non-negative and add up to 1, but they are {weights}."
            )
        if len({c.is_continuous for c in self.components}) != 1:
            raise ValueError("A mixture needs components that are all continuous or all discrete.")

    def _live(self) -> list[tuple[float, UnivariateDistribution[T_in]]]:
        """Return `(weight, component)` for every component that can occur."""
        return [(w, c) for w, c in zip(self.weights, self.components, strict=True) if w > 0]

    @property
    def is_continuous(self) -> bool:
        """Same as the components'."""
        return self.components[0].is_continuous

    def draw(self, size: int, rng: RngLike = None) -> NDArray[T_in]:
        """Draw `size` values: pick a component for each draw, then sample from it."""
        generator = resolve_rng(rng)
        live = self._live()
        choice = generator.choice(len(live), size=size, p=[w for w, _ in live])
        sample = np.empty(size, dtype=np.float64 if self.is_continuous else np.int_)
        for index, (_, component) in enumerate(live):
            chosen = choice == index
            sample[chosen] = component.draw(int(chosen.sum()), generator)
        return cast(NDArray[T_in], sample)

    @property
    def mean(self) -> float:
        r"""Mean $\sum_i w_i \mu_i$."""
        return float(sum(w * c.mean for w, c in self._live()))  # ty: ignore[missing-attribute]

    @property
    def var(self) -> float:
        r"""Variance $\sum_i w_i (\sigma_i^2 + (\mu_i - \mu)^2)$, by the law of total variance.

        A mixture whose mean is infinite has an infinite variance.
        """
        mean = self.mean
        if isinf(mean):
            # (inf - inf) ** 2 is nan, so a component with an infinite mean would
            # make the sum nan. The mixture is at least as spread out as that
            # component, so its variance is infinite.
            return inf
        return float(
            sum(w * (c.var + (c.mean - mean) ** 2) for w, c in self._live())  # ty: ignore[missing-attribute]
        )

    @property
    def median(self) -> float:
        """Exact median."""
        return self._ppf(0.5)

    @property
    def mode(self) -> float:
        """The most likely value, searched between the components' modes.

        This is the component mode with the highest density, unless a point on a
        grid of 10,001 values between the lowest and highest component modes beats
        it, as happens when overlapping components merge into one peak.
        """
        modes = np.array([c.mode for _, c in self._live()], dtype=np.float64)
        grid = np.concatenate([modes, np.linspace(modes.min(), modes.max(), _MODE_GRID)])
        if not self.is_continuous:
            grid = np.unique(np.round(grid)).astype(np.int_)
        return float(grid[np.argmax(self.pdf(cast(NDArray[T_in], grid)))])

    @property
    def support(self) -> tuple[T_in, T_in]:
        """The smallest and largest value any component can take."""
        live = [c for _, c in self._live()]
        return min(c.support[0] for c in live), max(c.support[1] for c in live)

    def pdf(self, linspace: NDArray[T_in]) -> NDArray[np.float64]:
        """Return the weighted sum of the components' densities (or masses)."""
        with np.errstate(over="ignore"):
            return np.asarray(
                sum(w * np.asarray(c.pdf(linspace), dtype=np.float64) for w, c in self._live()),
                dtype=np.float64,
            )

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the exact cumulative distribution $\sum_i w_i P(X_i \le x)$."""
        # Far in a tail, a component may overflow before it reports 0 or 1.
        with np.errstate(over="ignore"):
            return np.asarray(
                sum(w * np.asarray(c.cdf(x), dtype=np.float64) for w, c in self._live()),
                dtype=np.float64,
            )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the exact survival function $\sum_i w_i P(X_i > x)$, tail by tail."""
        with np.errstate(over="ignore"):
            return np.asarray(
                sum(w * np.asarray(c._sf(x), dtype=np.float64) for w, c in self._live()),
                dtype=np.float64,
            )

    def _search(self, reached: Callable[[float], bool], low: float, high: float) -> float:
        """Return the smallest `x` in the bracket where the increasing test `reached` holds.

        The test is false just below `low` and true at `high`. Continuous mixtures are
        halved down to float precision; discrete ones are searched over whole numbers.
        """
        if self.is_continuous:
            # A quantile beyond the float range comes back infinite.
            low, high = max(low, -_FLOAT_MAX), min(high, _FLOAT_MAX)
            while True:
                middle = low / 2 + high / 2
                if middle in (low, high):
                    break
                if reached(middle):
                    high = middle
                else:
                    low = middle
            return high
        below, above = floor(low) - 1, ceil(high)
        while above - below > 1:
            middle = (below + above) // 2
            if reached(middle):
                above = middle
            else:
                below = middle
        return float(above)

    def _ppf(self, q: float) -> float:
        """Return the smallest `x` with `cdf(x) >= q`, between the components' quantiles."""
        quantiles = [c._ppf(q) for _, c in self._live()]
        if q <= 0:
            return min(quantiles)
        if q >= 1:
            return max(quantiles)
        return self._search(
            lambda x: float(self.cdf(x)) >= q, min(quantiles), max(quantiles)
        )

    def _isf(self, q: float) -> float:
        """Return the smallest `x` with `_sf(x) <= q`, between the components' quantiles."""
        quantiles = [c._isf(q) for _, c in self._live()]
        if q <= 0:
            return max(quantiles)
        return self._search(
            lambda x: float(self._sf(x)) <= q, min(quantiles), max(quantiles)
        )

    def _map(self, apply: Callable[[UnivariateDistribution[Any]], Any]) -> Any:
        """Return the mixture of `apply(component)`, or `None` if any of them is sampled.

        Params:
           apply: the operation to carry out on each component.
        """
        results = [apply(c) for c in self.components]
        if any(isinstance(r, VectorizedDistribution) for r in results):
            return None
        return Mixture(results, self.weights)

    def _exact_with(self, other: Any, op_name: str) -> Any:
        """Return `self op other` as a mixture when every component stays exact, else `None`.

        Params:
           other: a number, an independent distribution, or an independent mixture.
           op_name: the name of the operator method, such as `"__add__"`.
        """
        if isinstance(other, Mixture):
            pairs = [
                getattr(a, op_name)(b) for a in self.components for b in other.components
            ]
            if any(isinstance(r, VectorizedDistribution) for r in pairs):
                return None
            weights = [u * v for u in self.weights for v in other.weights]
            return Mixture(pairs, weights)
        return self._map(lambda c: getattr(c, op_name)(other))

    def __add__(self, other: Any) -> Any:
        """Return `self + other`, exact when `other` is a number or independent and the components stay exact."""
        exact = self._exact_with(other, "__add__")
        return super().__add__(other) if exact is None else exact

    def __sub__(self, other: Any) -> Any:
        """Return `self - other`, exact when `other` is a number or independent and the components stay exact."""
        exact = self._exact_with(other, "__sub__")
        return super().__sub__(other) if exact is None else exact

    def __mul__(self, other: Any) -> Any:
        """Return `self * other`, exact when `other` is a number or independent and the components stay exact."""
        exact = self._exact_with(other, "__mul__")
        return super().__mul__(other) if exact is None else exact

    def __truediv__(self, other: Any) -> Any:
        """Return `self / other`, exact when `other` is a number or independent and the components stay exact."""
        exact = self._exact_with(other, "__truediv__")
        return super().__truediv__(other) if exact is None else exact

    def __pow__(self, other: Any) -> Any:
        """Return `self ** other`, exact when `other` is a number or independent and the components stay exact."""
        exact = self._exact_with(other, "__pow__")
        return super().__pow__(other) if exact is None else exact

    def __rtruediv__(self, other: Any) -> Any:
        """Return `other / self` for a number, exact when the components stay exact."""
        exact = self._map(lambda c: other / c) if isinstance(other, int | float) else None
        return super().__rtruediv__(other) if exact is None else exact

    def __rpow__(self, other: Any) -> Any:
        """Return `other ** self` for a number, exact when the components stay exact."""
        exact = self._map(lambda c: other**c) if isinstance(other, int | float) else None
        return super().__rpow__(other) if exact is None else exact

    def __neg__(self) -> Any:
        """Return `-self`, exact when the components stay exact."""
        exact = self._map(lambda c: -c)
        return super().__neg__() if exact is None else exact

    def __abs__(self) -> Any:
        """Return `abs(self)`, exact when the components stay exact."""
        exact = self._map(abs)
        return super().__abs__() if exact is None else exact

    def _exp(self) -> Any:
        """Return `exp(self)`, exact when the components stay exact."""
        exact = self._map(lambda c: c._exp())
        return super()._exp() if exact is None else exact

    def _log(self) -> Any:
        """Return `log(self)`, exact when the components stay exact."""
        exact = self._map(lambda c: c._log())
        return super()._log() if exact is None else exact

    @classmethod
    def fit(
        cls,
        data: ArrayLike,
        family: Family | CountFamily | Sequence[Family | CountFamily],
        *,
        components: int | range | None = None,
        weights: ArrayLike | None = None,
        n: int | None = None,
    ) -> Fit[Mixture[Any]]:
        r"""Fit a mixture of `family` distributions to `data`, by expectation-maximization.

        Each round gives every observation a share in each component according to how
        likely that component made it, then refits every component to its shares. The
        rounds repeat until the log-likelihood stops improving. The search starts from
        a split of the sorted data into equal parts, so the result is deterministic.

        Params:
           data: the observed values, in the range `family` accepts.
           family: `Normal`, `Lognormal`, `Gamma`, `Beta`, `ChiSquared` or `Cauchy`
              for continuous data, or `Poisson`, `NegativeBinomial`, `Binomial` or
              `Categorical` for counts. Give one for every component, or a list with
              one family per component, such as `[Normal, Cauchy]`. A list sets the
              number of components, so leave `components` out. Every assignment of the families to the
              clusters is tried and the one with the highest log-likelihood is kept.
           components: how many components to fit, 2 by default. A `range` tries each
              count and keeps the one with the lowest Bayesian information criterion
              $k \ln n - 2 \ln L$, where $k = c - 1 + \sum_i p_i$ counts the weights
              and the $p_i$ parameters of each of the $c$ components. A `Binomial` has
              one parameter, `p`, and a `Categorical` one fewer than its outcomes.
           weights: how much each value counts. Defaults to equal weights.
           n: the number of tries behind each observation, shared by every `Binomial`
              component. Needed for `Binomial` and only used by it.

        Raises:
           ValueError: if the data is invalid for a family, a component has too
              little data to fit, `family` is a list that is empty or comes with
              `components`, continuous and count families are mixed, or `n` is
              missing for `Binomial`, given without it, or less than 1.

        A mixture of `Categorical`s is itself one `Categorical`, so its components are
        not determined by the data: the fit matches the observed frequencies exactly,
        and the split is the one the search starts from.

        Example:
           ```python
           from distribution_algebra import Gamma, Lognormal, Mixture, Poisson

           # Months from permit to completion: small jobs and large developments.
           lags = [3, 4, 4, 5, 5, 6, 6, 7, 19, 22, 23, 25, 26, 28]
           Mixture.fit(lags, Poisson).distribution  # Poisson(5) and Poisson(23.8).

           rents = [900, 1_000, 1_100, 2_400, 2_600, 2_800, 3_000]
           fit = Mixture.fit(rents, Lognormal, components=2)
           fit.ks  # The gap between the data and the fitted mixture.

           mixed = Mixture.fit(rents, [Lognormal, Gamma])  # One family per cluster.
           ```
        """
        x, w = prepare(data, weights)
        order = np.argsort(x, kind="stable")
        x, w = x[order], w[order]
        after = np.cumsum(w)
        layouts = _layouts(family, components)
        _check_counts({f for group in layouts for layout in group for f in layout}, x, n)

        def one(layout: tuple[Family | CountFamily, ...]) -> Fit[Mixture[Any]]:
            """Return the fit whose component `k` is of family `layout[k]`."""
            mixture = _expectation_maximization(
                len(layout),
                w,
                _initial_shares(after - w, after, len(layout)),
                lambda dist: np.asarray(dist.pdf(x), dtype=np.float64),
                lambda k, shares: _refit(layout[k], x, shares, n),
            )
            return summarize(mixture, x, w, discrete=not mixture.is_continuous)

        return _best(one, layouts, len(x))

    @classmethod
    def fit_brackets(
        cls,
        edges: ArrayLike,
        counts: ArrayLike,
        family: Family | Sequence[Family],
        *,
        components: int | range | None = None,
    ) -> Fit[Mixture[np.float64]]:
        """Fit a mixture of continuous distributions to counts of observations in value ranges.

        This is expectation-maximization as in `fit`, with each bracket standing for
        all the observations inside it.

        Params:
           edges: the range boundaries in increasing order, one more than `counts`.
              The last may be `inf`, for an open-ended top range.
           counts: the number of observations between each pair of edges.
           family: one family for every component, or a list with one family per
              component, as in `fit`.
           components: how many components to fit, 2 by default, or a `range` of
              counts to choose from by the Bayesian information criterion, as in `fit`.

        Raises:
           ValueError: if the edges and counts are invalid, a component has too
              little data to fit, or `family` is a list that is empty or comes with
              `components`.

        Example:
           ```python
           from math import inf

           from distribution_algebra import Lognormal, Mixture

           fit = Mixture.fit_brackets(
               edges=[0, 1_000, 1_500, 2_000, 3_000, 4_000, inf],
               counts=[80, 60, 120, 400, 250, 90],
               family=Lognormal,
               components=2,
           )
           fit.distribution.median
           ```
        """
        e, c = check_brackets(edges, counts)
        mass = c / c.sum()
        after = np.cumsum(mass)

        def one(layout: tuple[Family, ...]) -> Fit[Mixture[np.float64]]:
            """Return the fit whose component `k` is of family `layout[k]`."""
            mixture = _expectation_maximization(
                len(layout),
                mass,
                _initial_shares(after - mass, after, len(layout)),
                lambda dist: bracket_probabilities(dist, e),
                lambda k, shares: layout[k].fit_brackets(e, c * shares).distribution,
            )
            return bracket_summary(mixture, e, c)

        return _best(one, _layouts(family, components), int(round(float(c.sum()))))


def _initial_shares(before: NDArray[np.float64], after: NDArray[np.float64], count: int) -> NDArray[np.float64]:
    """Return each observation's starting share in each of `count` components.

    Observations occupy consecutive stretches `[before, after]` of the cumulative
    weight, in order. Component `k` starts with whatever part of its own stretch
    `[k / count, (k + 1) / count]` they overlap.

    Returns:
       An array with one row per observation and one column per component. Each row
       adds up to 1.
    """
    edges = np.linspace(0.0, 1.0, count + 1)
    overlap = np.clip(
        np.minimum(after[:, None], edges[None, 1:]) - np.maximum(before[:, None], edges[None, :-1]),
        0.0,
        None,
    )
    return overlap / overlap.sum(axis=1, keepdims=True)


def _expectation_maximization(
    count: int,
    mass: NDArray[np.float64],
    shares: NDArray[np.float64],
    likelihood: Callable[[UnivariateDistribution[Any]], NDArray[np.float64]],
    refit: Callable[[int, NDArray[np.float64]], UnivariateDistribution[Any]],
) -> Mixture[Any]:
    """Return the mixture that expectation-maximization converges to.

    Params:
       count: the number of components.
       mass: how much each observation counts, adding up to 1.
       shares: each observation's starting share in each component.
       likelihood: the probability (or density) a component gives each observation.
       refit: the component `k` fitted to observations weighted by the given shares.
    """
    gain, rounds = np.inf, 0
    previous = -np.inf
    while gain >= _TOLERANCE and rounds < _MAX_ITERATIONS:
        parts = [refit(k, shares[:, k]) for k in range(count)]
        odds = mass @ shares
        joint = odds * np.stack([likelihood(part) for part in parts], axis=1)
        total = np.maximum(joint.sum(axis=1), 1e-300)
        shares = joint / total[:, None]
        score = float(np.sum(mass * np.log(total)))
        gain, previous, rounds = score - previous, score, rounds + 1
    return Mixture(parts, odds)


def _check_counts(
    families: set[Family | CountFamily], x: NDArray[np.float64], n: int | None
) -> None:
    """Check the data and the number of tries against the count families among `families`.

    Raises:
       ValueError: if `n` is missing for `Binomial`, given without it or less than 1, or
          a value is not a whole number in the range a count family takes.
    """
    if Binomial not in families:
        if n is not None:
            raise ValueError("`n` is the number of tries of a `Binomial`; leave it out.")
    elif n is None or n < 1:
        raise ValueError(f"A `Binomial` component needs a number of tries `n` of at least 1, got {n}.")
    else:
        require_whole(x, high=n)
    if families & {Poisson, NegativeBinomial}:
        require_whole(x)
    if Categorical in families:
        require_whole(x, low=-inf)


def _refit(
    family: Family | CountFamily,
    x: NDArray[np.float64],
    shares: NDArray[np.float64],
    n: int | None,
) -> UnivariateDistribution[Any]:
    """Return the `family` distribution fitted to `x` weighted by `shares`.

    A cluster of counts can be one that the family's own `fit` rejects: all zeros for a
    `Poisson`, or counts no more spread out than a Poisson's for a `NegativeBinomial`.
    Both get the closest distribution the family has.

    Params:
       family: the component's family.
       x: the observations.
       shares: how much of each observation belongs to the component.
       n: the number of tries of a `Binomial`.
    """
    if family is Categorical:
        return Categorical.fit(x, weights=shares).distribution
    if family in (Poisson, Binomial, NegativeBinomial):
        w = shares / shares.sum()
        mean = float(np.sum(w * x))
        if family is Poisson:
            return Poisson(lam=max(mean, _MIN_RATE))
        if family is Binomial:
            tries = cast(int, n)
            return Binomial(n=tries, p=min(mean / tries, 1.0))
        if float(np.sum(w * (x - mean) ** 2)) <= mean:
            return NegativeBinomial(r=_POISSON_LIMIT, p=_POISSON_LIMIT / (_POISSON_LIMIT + mean))
    return cast(Family, family).fit(x, weights=shares).distribution


def _parameters(component: UnivariateDistribution[Any]) -> int:
    """Return how many parameters were fitted for `component`."""
    match component:
        case Binomial():
            return 1
        case Categorical():
            return len(component.pmf) - 1
        case _:
            return len(attrs.fields(type(component)))


def _layouts(
    family: F | Sequence[F], components: int | range | None
) -> list[list[tuple[F, ...]]]:
    """Return, for each number of components to try, the assignments of families to try.

    A single family fills every component. A list of families fixes the number of
    components, and every distinct order of the list is an assignment.

    Raises:
       ValueError: if `family` is an empty list, or a list that comes with `components`.
    """
    if isinstance(family, Sequence):
        if not family:
            raise ValueError("Give at least one family.")
        if components is not None:
            raise ValueError("A list of families sets the number of components; leave `components` out.")
        return [[*dict.fromkeys(permutations(family))]]
    counts = [2] if components is None else [components] if isinstance(components, int) else list(components)
    return [[(family,) * count] for count in counts]


def _best(
    one: Callable[[tuple[F, ...]], Fit[Mixture[Any]]],
    candidates: list[list[tuple[F, ...]]],
    n: int,
) -> Fit[Mixture[Any]]:
    """Return the fit with the lowest Bayesian information criterion among `candidates`.

    For each number of components, the assignment with the highest log-likelihood
    stands for it.

    Params:
       one: the fit for an assignment of a family to each component.
       candidates: for each number of components, the assignments to try.
       n: the number of observations.
    """
    fits = [max((one(layout) for layout in layouts), key=lambda fit: fit.log_likelihood) for layouts in candidates]
    scores = [
        (len(fit.distribution.components) - 1 + sum(_parameters(c) for c in fit.distribution.components))
        * log(n)
        - 2 * fit.log_likelihood
        for fit in fits
    ]
    return fits[int(np.argmin(scores))]
