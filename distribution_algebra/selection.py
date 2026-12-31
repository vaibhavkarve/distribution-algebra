#!/usr/bin/env python3
r"""Choose the family that best fits data.

`best_fit` fits several candidate families to the same data and returns the fits
ranked from best to worst:

```python
from distribution_algebra import Gamma, Lognormal, best_fit

# Months from permit to completion.
months: list[int] = [14, 18, 22, 25, 31, 40, 52, 75]
fits = best_fit(months, families=[Lognormal, Gamma])
fits[0].distribution  # The better of the two.
fits[0].ks            # Its Kolmogorov-Smirnov statistic, as for any `Fit`.
```

Ranking is by the Akaike information criterion, $\mathrm{AIC} = 2k - 2\ln L$, where $k$
is the number of parameters of the family and $L$ the likelihood of the data. Lower is
better. The $2k$ penalizes a family with more parameters, which can always match
the data at least as well. Pass `by="ks"` to rank by the Kolmogorov-Smirnov statistic
(lower is better), or `by="log_likelihood"` to rank by the log-likelihood (higher is
better).

Without `families`, the candidates depend on the data:

| Data | Candidates |
| --- | --- |
| whole numbers from 0 up | `Poisson`, `NegativeBinomial` |
| all strictly between 0 and 1 | `Beta` |
| all positive | `Lognormal`, `Gamma` |
| anything else | `Normal`, `Cauchy` |

Values that happen to be whole numbers, such as incomes in whole dollars, count as
whole numbers here, so pass `families` explicitly for them. A family that cannot be
fitted to the data, such as `Lognormal` with a negative value, is left out of the
ranking. `best_fit_brackets` does the same for counts of observations in value
ranges.
"""

from collections.abc import Sequence
from typing import Any, Literal

import attrs
import numpy as np
from numpy.typing import ArrayLike

from distribution_algebra.beta import Beta
from distribution_algebra.cauchy import Cauchy
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.fitting import Fit, check_brackets, prepare
from distribution_algebra.gamma import Gamma
from distribution_algebra.inverse_gamma import InverseGamma
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from distribution_algebra.uniform import Uniform

Family = (
    type[Normal]
    | type[Lognormal]
    | type[Gamma]
    | type[InverseGamma]
    | type[Beta]
    | type[ChiSquared]
    | type[Uniform]
    | type[Cauchy]
    | type[Poisson]
    | type[NegativeBinomial]
)
"""A class that `best_fit` can fit to data without further arguments."""

BracketFamily = (
    type[Normal]
    | type[Lognormal]
    | type[Gamma]
    | type[InverseGamma]
    | type[Beta]
    | type[ChiSquared]
    | type[Uniform]
    | type[Cauchy]
)
"""A class that `best_fit_brackets` can fit to counts per bracket."""

Criterion = Literal["aic", "ks", "log_likelihood"]
"""What ranks the fits: the AIC (lower is better), the KS statistic (lower is
better) or the log-likelihood (higher is better)."""

_DISCRETE: tuple[Family, ...] = (Poisson, NegativeBinomial)


def _score(fit: Fit[Any], by: Criterion) -> float:
    """Return the number that ranks `fit` under `by`, where lower is better."""
    if by == "ks":
        return fit.ks
    if by == "log_likelihood":
        return -fit.log_likelihood
    return 2 * len(attrs.fields(type(fit.distribution))) - 2 * fit.log_likelihood


def _rank(fits: list[Fit[Any]], by: Criterion, errors: list[str]) -> list[Fit[Any]]:
    """Return `fits` ordered from best to worst under `by`.

    Raises:
       ValueError: if `fits` is empty, with the reason each family failed.
    """
    if not fits:
        raise ValueError("No family could be fitted to this data: " + "; ".join(errors))
    return sorted(fits, key=lambda fit: _score(fit, by))


def best_fit(
    data: ArrayLike,
    families: Sequence[Family] | None = None,
    *,
    weights: ArrayLike | None = None,
    by: Criterion = "aic",
) -> list[Fit[Any]]:
    """Fit each family to `data` and return the fits ranked from best to worst.

    Params:
       data: the observed values.
       families: the candidate classes. Defaults to the families that suit the data,
          listed in the module documentation. A family that cannot be fitted to the
          data is left out of the result.
       weights: how much each observation counts. Defaults to equal weights.
       by: what ranks the fits: `"aic"` (lower is better), `"ks"` (lower is better) or
          `"log_likelihood"` (higher is better).

    Raises:
       ValueError: if there is no data, the weights are invalid, `families` mixes
          whole-number families (`Poisson`, `NegativeBinomial`) with continuous ones,
          or no family can be fitted.

    Example:
       ```python
       from distribution_algebra import Gamma, Lognormal, best_fit

       # Months from permit to completion.
       months = [14, 18, 22, 25, 31, 40, 52, 75]
       best, *rest = best_fit(months, [Lognormal, Gamma])
       best.distribution  # The better fit, as for any `Fit`.
       ```
    """
    x, _ = prepare(data, weights)
    candidates = _default_families(x) if families is None else families
    if len({family in _DISCRETE for family in candidates}) > 1:
        raise ValueError(
            "Cannot compare whole-number families with continuous ones on the same data."
        )
    fits: list[Fit[Any]] = []
    errors: list[str] = []
    for family in candidates:
        try:
            fits.append(family.fit(data, weights=weights))
        except ValueError as error:
            errors.append(f"{family.__name__}: {error}")
    return _rank(fits, by, errors)


def best_fit_brackets(
    edges: ArrayLike,
    counts: ArrayLike,
    families: Sequence[BracketFamily] | None = None,
    *,
    by: Criterion = "aic",
) -> list[Fit[Any]]:
    """Fit each family to counts of observations in value ranges, ranked best to worst.

    Without `families`, the candidates are `Beta` if every edge lies in `[0, 1]`,
    `Lognormal` and `Gamma` if the first edge is not negative, and `Normal` and
    `Cauchy` otherwise.

    Params:
       edges: the range boundaries in increasing order, one more than `counts`. The
          last may be `inf`.
       counts: the number of observations between each pair of edges.
       families: the candidate classes. A family that cannot be fitted to the
          counts is left out of the result.
       by: what ranks the fits: `"aic"` (lower is better), `"ks"` (lower is better) or
          `"log_likelihood"` (higher is better).

    Raises:
       ValueError: if the edges and counts are invalid, or no family can be fitted.

    Example:
       ```python
       from math import inf

       from distribution_algebra import best_fit_brackets

       fits = best_fit_brackets(
           edges=[0, 25_000, 50_000, 100_000, 200_000, inf],
           counts=[120, 180, 300, 280, 120],
       )
       fits[0].distribution  # The better of Lognormal and Gamma.
       ```
    """
    e, c = check_brackets(edges, counts)
    candidates: Sequence[BracketFamily]
    if families is not None:
        candidates = families
    elif e[0] >= 0 and e[-1] <= 1:
        candidates = [Beta]
    elif e[0] >= 0:
        candidates = [Lognormal, Gamma]
    else:
        candidates = [Normal, Cauchy]
    fits: list[Fit[Any]] = []
    errors: list[str] = []
    for family in candidates:
        try:
            fits.append(family.fit_brackets(e, c))
        except ValueError as error:
            errors.append(f"{family.__name__}: {error}")
    return _rank(fits, by, errors)


def _default_families(x: np.ndarray) -> Sequence[Family]:
    """Return the families that suit the observations `x`, by their support."""
    if np.all(x == np.floor(x)) and np.all(x >= 0):
        return [Poisson, NegativeBinomial]
    if np.all((x > 0) & (x < 1)):
        return [Beta]
    if np.all(x > 0):
        return [Lognormal, Gamma]
    return [Normal, Cauchy]
