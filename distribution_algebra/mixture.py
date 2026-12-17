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

Arithmetic with a mixture, such as `duration + 1`, is sampled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import ceil, floor
from typing import Any, cast

import attr
import numpy as np
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import T_in, UnivariateDistribution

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
        r"""Variance $\sum_i w_i (\sigma_i^2 + (\mu_i - \mu)^2)$, by the law of total variance."""
        mean = self.mean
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
