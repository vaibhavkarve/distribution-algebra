# Fitting distributions to data

Every distribution in the library can be built from known parameters. When you
have observations instead, `fit` estimates the parameters:

```python
from distribution_algebra import Fit, Lognormal

# Household incomes from a survey.
incomes: list[int] = [41_000, 56_000, 72_000, 95_000, 130_000, 210_000]
fit: Fit[Lognormal] = Lognormal.fit(incomes)

income: Lognormal = fit.distribution  # Lognormal(mean=100397.6, var=3394327624.5)
print(fit.n, fit.ks, fit.log_likelihood)  # 6 0.136 -73.03
```

`fit` returns a `Fit`. Its `distribution` is an ordinary distribution that you
can add, multiply and query like any other. The rest of the `Fit` says how well
that distribution matches the data:

| Field | Meaning |
| --- | --- |
| `n` | the number of observations used |
| `log_likelihood` | $\sum_i \log f(x_i)$, the log-likelihood of the data under the fit |
| `ks` | the Kolmogorov-Smirnov statistic $\sup_x \lvert \hat F(x) - F(x) \rvert$, the largest gap between the data's cumulative distribution $\hat F$ and the fitted one $F$ |

A `ks` near 0 means the fit follows the data closely. For $n$ observations
that really come from the fitted family, `ks` is typically about $1 / \sqrt{n}$;
a much larger value says another family may suit the data better.

## Which distributions can be fitted

| Distribution | Call | Methods |
| --- | --- | --- |
| `Normal` | `Normal.fit(data)` | maximum likelihood (the same as moments) |
| `Lognormal` | `Lognormal.fit(data)` | `"mle"`, `"moments"` |
| `Gamma` | `Gamma.fit(data)` | `"mle"`, `"moments"` |
| `Beta` | `Beta.fit(data)` | `"mle"`, `"moments"` |
| `Beta4` | `Beta4.fit(data, minimum, maximum)` | `"mle"`, `"moments"`, with known end points |
| `ChiSquared` | `ChiSquared.fit(data)` | `"mle"`, `"moments"` |
| `Uniform` | `Uniform.fit(data)` | `"mle"` (the smallest and largest value), `"moments"` |
| `Cauchy` | `Cauchy.fit(data)` | maximum likelihood |
| `Poisson` | `Poisson.fit(data)` | maximum likelihood (the same as moments) |
| `Binomial` | `Binomial.fit(data, n)` | maximum likelihood, for a known number of tries `n` |
| `NegativeBinomial` | `NegativeBinomial.fit(data)` | `"mle"`, `"moments"` |
| `Categorical` | `Categorical.fit(data)` | the weighted frequency of each value |

`Exponential`, `Geometric` and `Die` are constructors of other classes, so fit
`Gamma`, `NegativeBinomial` or `Categorical` instead.

Maximum likelihood is the default, `method="mle"`. Pass `method="moments"` to
match the sample's mean and variance instead:

```python
from distribution_algebra import Gamma

# Months from permit to completion.
months: list[int] = [14, 18, 22, 25, 31, 40]
by_likelihood: Gamma = Gamma.fit(months).distribution  # shape 8.71, scale 2.87
by_moments: Gamma = Gamma.fit(months, method="moments").distribution
# by_moments has shape 8.52 and scale 2.93.
```

## Weights

Pass `weights` to count some observations more than others, such as survey
responses that stand for different numbers of households. Observations with
weight 0 are ignored.

```python
from distribution_algebra import Fit, Normal

# The 4.0 counts twice as much as the other values.
fit: Fit[Normal] = Normal.fit([3.0, 4.0, 5.0], weights=[1, 2, 1])
fit.distribution  # Normal(mean=4.0, var=0.5)
```

## Summary information instead of data

Reports often give a mean and a spread, or a few percentiles, and no raw data.

`from_moments(mean, var)` builds the distribution with that mean and variance.
It exists for `Gamma`, `Beta`, `Uniform` and `NegativeBinomial`; for `Normal`,
`Lognormal` and `Poisson` the constructor already takes the mean and variance
or the rate.

`from_quantiles` builds the distribution that passes through two quantiles, each
given as a probability and the value below which that share of the
distribution lies. It exists for `Normal`, `Lognormal`, `Gamma` and `Cauchy`:

```python
from distribution_algebra import Lognormal

# A report says a tenth of households earn under $40,000 and a tenth over $200,000.
income: Lognormal = Lognormal.from_quantiles(low=(0.1, 40_000), high=(0.9, 200_000))
income.median  # About 89,443.
```

## Counts per bracket

Published tables often give the number of observations in each range, not the
observations themselves, such as households per income bracket. `fit_brackets`
fits `Normal`, `Lognormal` and `Gamma` to such counts by maximum likelihood.
`edges` has one more entry than `counts`, and the last edge can be `inf` for an
open-ended bracket like "$200,000 or more":

```python
from math import inf

from distribution_algebra import Fit, Lognormal

fit: Fit[Lognormal] = Lognormal.fit_brackets(
    edges=[0, 25_000, 50_000, 100_000, 200_000, inf],
    counts=[120, 180, 300, 280, 120],
)
fit.n  # 1000
fit.ks  # About 0.022: the largest gap at a bracket edge.
share_above_150k: float = 1 - float(fit.distribution.cdf(150_000))  # About 0.22.
```

For bracketed data, `n` is the total count, `log_likelihood` is the
log-likelihood of the counts per bracket, and `ks` is the largest gap between the
cumulative share and the fitted cumulative distribution at a bracket edge.

## Looking at a fit

Pass a `Fit` to `plot` to see the data with the fitted density on top, with
[matplotlib](plotting.md) or [Altair](altair_plotting.md).

## When the data are not usable

`fit` raises a `ValueError` with the reason when the data are empty, contain
infinite or missing values, lie outside what the distribution allows (for example
a negative value for a `Lognormal`), are all equal, or when the weights are
invalid.
