# Fitting distributions to data

Every distribution in the library can be built from known parameters. When you
have observations instead, most of the named distributions have a `fit` that
estimates the parameters. [Which ones, and which have no fit method at all](#which-distributions-can-be-fitted),
is listed below, so check before looking for a method that does not exist.
Here is one that does:

```python
from distribution_algebra import Fit, Lognormal

# Household incomes from a survey.
incomes: list[int] = [41_000, 56_000, 72_000, 95_000, 130_000, 210_000]
fit: Fit[Lognormal] = Lognormal.fit(incomes)

income: Lognormal = fit.distribution  # Lognormal(mean=100397.6, var=3394327624.5)
print(fit.n, fit.ks, fit.log_likelihood)  # 6 0.136 -73.03
```

![A histogram of household incomes with the density of the fitted Lognormal following its shape](assets/fitting/fit.png)

`fit` returns a `Fit`. Its `distribution` is an ordinary distribution that you
can add, multiply and query like any other. The rest of the `Fit` says how well
that distribution matches the data:

| Field | Meaning | What counts as good |
| --- | --- | --- |
| `n` | the number of observations used | more is better; with only a handful of observations (under about 20) even a wrong family can match them well, so read `ks` with care |
| `log_likelihood` | $\sum_i \log f(x_i)$, the log-likelihood of the data under the fit | no value is good on its own: it grows with `n` and depends on the units of the data. Use it to compare families fitted to the same data, where the higher value fits better |
| `ks` | the Kolmogorov-Smirnov statistic $\sup_x \lvert \hat F(x) - F(x) \rvert$, the largest gap between the data's cumulative distribution $\hat F$ and the fitted one $F$ | close to 0, and no larger than about $1 / \sqrt{n}$ (0.1 for 100 observations, 0.03 for 1,000); a value several times that suggests another family may suit the data better |

![The cumulative distribution of the data as a staircase and of a fitted Lognormal as a smooth curve, with the largest gap between them marked: the ks statistic](assets/theory/ks-statistic.png)

## Which distributions can be fitted

These classes have a `fit` classmethod:

| Distribution | Call | Methods |
| --- | --- | --- |
| `Normal` | `Normal.fit(data)` | maximum likelihood (the same as moments) |
| `Lognormal` | `Lognormal.fit(data)` | `"mle"`, `"moments"` |
| `Gamma` | `Gamma.fit(data)` | `"mle"`, `"moments"` |
| `InverseGamma` | `InverseGamma.fit(data)` | `"mle"`, `"moments"` |
| `Beta` | `Beta.fit(data)` | `"mle"`, `"moments"` |
| `Beta4` | `Beta4.fit(data)` | `"mle"`, `"moments"`; pass `minimum` and `maximum` when the end points are known |
| `ChiSquared` | `ChiSquared.fit(data)` | `"mle"`, `"moments"` |
| `Uniform` | `Uniform.fit(data)` | `"mle"` (the smallest and largest value), `"moments"` |
| `Cauchy` | `Cauchy.fit(data)` | maximum likelihood |
| `Poisson` | `Poisson.fit(data)` | maximum likelihood (the same as moments) |
| `Binomial` | `Binomial.fit(data, n)` or `Binomial.fit(data)` | maximum likelihood; leave `n` out to estimate the number of tries too, see below |
| `NegativeBinomial` | `NegativeBinomial.fit(data)` | `"mle"`, `"moments"` |
| `Categorical` | `Categorical.fit(data)` | the weighted frequency of each value |
| `Mixture` | `Mixture.fit(data, family, components=2)`, or `Mixture.fit(data, [family1, family2])` | expectation-maximization, for `Normal`, `Lognormal`, `Gamma`, `Beta`, `ChiSquared`, `Cauchy`, `Poisson`, `NegativeBinomial`, `Binomial` or `Categorical` components; see below |

## Fitting a Binomial

Each observation is the number of successes in some number of tries. When you know
the number of tries, pass it as `n`. The estimate of `p` is the mean count divided
by `n`.

When you do not know it, leave `n` out and `fit` estimates it as well. It tries
every whole number of tries from the largest observed count upward. For each, the
best success probability is the mean count divided by that number of tries, and the
number of tries with the highest likelihood wins.

```python
from distribution_algebra import Binomial

# Defective parts found in each of 12 batches, from batches of unknown size.
defects: list[int] = [12, 14, 15, 13, 16, 11, 14, 15, 12, 13, 14, 16]
Binomial.fit(defects).distribution  # Binomial(n=16, p=0.859375)
Binomial.fit(defects, 20).distribution  # Binomial(n=20, p=0.6875)
```

Estimating the number of tries is often poorly determined. With few observations,
or a small success probability, many pairs of `n` and `p` fit almost equally well,
so expect an estimate that is off by several tries, and give `n` whenever you know
it. The estimate needs counts that vary *less* than a Poisson would, with a variance
below their mean. Otherwise the likelihood keeps rising as the number of tries
grows, and the fit raises a `ValueError` that suggests `Poisson.fit`. It raises the
same error if the likelihood is still rising at `max_tries`, the largest number of
tries searched, which defaults to 10,000. Raise `max_tries` to search further.

![The likelihood of each number of tries, relative to the best: a sharp peak at 16 for counts near the number of tries, and an almost flat curve past a peak at 11 for rare successes](assets/fitting/tries.png)

## What cannot be fitted

None of the following has a `fit` method of its own, so `Exponential.fit(data)`
raises an `AttributeError`. Use the alternative in the right-hand column.

| What | Why there is no `fit` | What to do instead |
| --- | --- | --- |
| `Exponential` | a constructor that returns a `Gamma`, not a class | `Exponential(rate=1 / mean)` with the sample mean, or `Gamma.fit` and check that the shape is near 1 |
| `Rayleigh` | a constructor that returns a `Weibull`, not a class | `Rayleigh(scale=sqrt(mean_of_squares / 2))` |
| `Weibull` | no estimator yet | choose the shape and scale yourself |
| `Lomax` | a constructor that returns a `Pareto`, not a class | choose the shape and scale yourself |
| `Pareto` | no estimator yet | choose the shape and scale yourself |
| `Geometric` | a constructor that returns a `NegativeBinomial`, not a class | `Geometric(p=1 / (1 + mean))` with the sample mean, or `NegativeBinomial.fit` |
| `Die` | a constructor that returns a `Categorical`, not a class | `Categorical.fit(data)` |
| `truncate(...)` results | a truncated distribution is its base distribution restricted to a range | fit the base distribution to data that has not been cut, then truncate it |
| Numeric and sampled results of combining distributions, such as `Gamma + Lognormal`, `Normal * Gamma`, `given`, `minimum`, `maximum`, `exp` and `log` | the result is derived from its inputs, with no parameters of its own | fit each input, then combine the fits |

A combination that comes out as a named distribution, such as the sum of two
`Normal`s, is an ordinary instance of that class. Its `fit` is the class's, so
it fits new data to that family and does not re-estimate the combination.

Some fits that look possible are not supported either:

* **Data that was cut off before you saw it**, such as incomes recorded only above a
  threshold, or values capped at a maximum. `fit` treats every value as a complete
  observation. The one exception is an open-ended last bracket in `fit_brackets`.
* **Uncertainty in the fitted parameters.** A `Fit` holds one best estimate per
  parameter ([#148](https://github.com/vaibhavkarve/distribution-algebra/issues/148)).
Which of the other ways to build a distribution each class has:

| Distribution | `from_moments` | `from_quantiles` | `fit_brackets` |
| --- | --- | --- | --- |
| `Normal` | no, use the constructor | yes | yes |
| `Lognormal` | no, use the constructor | yes | yes |
| `Gamma` | yes | yes | yes |
| `InverseGamma` | yes | yes | yes |
| `Beta` | yes | no | yes |
| `ChiSquared` | no, use the constructor | no | yes |
| `Uniform` | yes | no | yes |
| `NegativeBinomial` | yes | no | no |
| `Cauchy` | no, it has no moments | yes | yes |
| `Mixture` | no | no | yes, `Mixture.fit_brackets(edges, counts, family)` |
| every other class | no | no | no |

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

![Maximum likelihood and moments fits over the same data: two Gamma densities that nearly coincide on mildly skewed data, and two Lognormal densities that differ in the height and place of their peaks on data with a long tail](assets/fitting/methods.png)

## Choosing the family

`best_fit` fits several candidate families to the same data and returns the fits
ranked from best to worst:

```python
from distribution_algebra import Gamma, Lognormal, best_fit

# Months from permit to completion.
months: list[int] = [14, 18, 22, 25, 31, 40, 52, 75]
best, *others = best_fit(months, [Lognormal, Gamma])
best.distribution  # The better fit, an ordinary distribution.
best.ks            # Its `ks`, as for any `Fit`.
```

![Fitted Gamma, Lognormal and Normal densities over the same data, ranked by AIC: Gamma first, then Lognormal, then Normal](assets/fitting/families.png)

The ranking uses the [Akaike information criterion](mathematical-theory.md#comparing-models-aic), $2k - 2\ln L$, where $k$ is the
number of parameters and $L$ the likelihood. Lower is better, and the $2k$ stops a family
with more parameters from winning only because it has more freedom. Pass `by="ks"` ([goodness of fit](mathematical-theory.md#goodness-of-fit)) or
`by="log_likelihood"` ([likelihood](mathematical-theory.md#likelihood-and-maximum-likelihood)) to rank by those instead. `weights` works as for `fit`.

Without `families`, the candidates depend on the data: `Poisson` and `NegativeBinomial`
for whole numbers from 0 up, `Beta` for values strictly between 0 and 1, `Lognormal` and
`Gamma` for positive values, and `Normal` and `Cauchy` otherwise. Values that
happen to be whole numbers, such as incomes in whole dollars, count as whole numbers, so
pass `families` for them. Whole-number and continuous families cannot be compared
with each other, so a list that mixes them raises a `ValueError`.

A family that cannot be fitted to the data, such as `Lognormal` with a negative
value, is left out of the ranking. If no family can be fitted, `best_fit` raises a
`ValueError` that gives the reason for each.

`best_fit_brackets(edges, counts)` does the same for counts per bracket, with
`Beta` as the default when every edge lies in $[0, 1]$, `Lognormal` and `Gamma` when the first
edge is not negative, and `Normal` and `Cauchy` otherwise.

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

![Weighted and unweighted Normal fits to the values 3, 4 and 5: counting 4 twice narrows the density, and counting 5 twice moves it to the right](assets/fitting/weights.png)

## Summary information instead of data

Reports often give a mean and a spread, or a few percentiles, and no raw data.

`from_moments(mean, var)` builds the distribution with that mean and variance,
for the classes marked in the table above. For `Normal` and `Lognormal` the
constructor already takes the mean and variance, and for `Poisson` it takes the
rate, which is the mean.

`from_quantiles` builds the distribution that passes through two quantiles, each
given as a probability and the value below which that share of the
distribution lies, for the classes marked in the table above:

```python
from distribution_algebra import Lognormal

# A report says a tenth of households earn under $40,000 and a tenth over $200,000.
income: Lognormal = Lognormal.from_quantiles(low=(0.1, 40_000), high=(0.9, 200_000))
income.median  # About 89,443.
```

![A Lognormal density of household income with a tenth of its area shaded below 40,000 dollars and a tenth above 200,000 dollars](assets/fitting/quantiles.png)

## Counts per bracket

Published tables often give the number of observations in each range, not the
observations themselves, such as households per income bracket. `fit_brackets`
fits `Normal`, `Lognormal`, `Gamma`, `Beta`, `ChiSquared`, `Cauchy` and `Uniform`
to such counts by maximum likelihood; no other class has it.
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

![Bars of household counts per income bracket, the last one open-ended from 200,000 dollars, with the fitted Lognormal density over them](assets/fitting/brackets.png)

For bracketed data, `n` is the total count, `log_likelihood` is the
log-likelihood of the counts per bracket, and `ks` is the largest gap between the
cumulative share and the fitted cumulative distribution at a bracket edge.

## Data with two clusters

When a quantity has two humps, such as rents that mix subsidized and market-rate
units, no single named distribution fits it. `Mixture.fit` fits a mixture to raw
values by expectation-maximization, with `Normal`, `Lognormal`, `Gamma`, `Beta`,
`ChiSquared` or `Cauchy` components, or with `Poisson`, `NegativeBinomial`,
`Binomial` or `Categorical` components for [counts](#clusters-of-counts).
`Mixture.fit_brackets` fits the continuous ones to counts per bracket. The
result is an ordinary `Fit`, so `ks` and `log_likelihood` read as for any other
family:

```python
from math import inf

from distribution_algebra import Fit, Lognormal, Mixture

edges = [0, 1_000, 1_500, 2_000, 3_000, 4_000, inf]
counts = [80, 60, 120, 400, 250, 90]
one: Fit[Mixture] = Mixture.fit_brackets(edges, counts, Lognormal, components=1)
two: Fit[Mixture] = Mixture.fit_brackets(edges, counts, Lognormal, components=2)
one.ks  # About 0.087.
two.ks  # About 0.004: a low cluster near 1,000 and a main one near 2,800.
two.distribution.weights  # About (0.17, 0.83).
```

![Monthly rent counts per bracket fitted with one Lognormal, which misses the low rents, and with a mixture of two, which has a second hump for them](assets/fitting/clusters.png)

Pass a range, such as `components=range(1, 4)`, to let the data choose the
number of components. The choice minimizes the Bayesian information criterion
$k \ln n - 2 \ln L$, where $k = c - 1 + \sum_i p_i$ counts the weights and the $p_i$
parameters of each of the $c$ components, so an extra component has to improve the
likelihood enough to pay for its parameters.

The clusters need not be of one kind. Pass one family per component, such as a
`Lognormal` bulk and a `Gamma` tail:

```python
from math import inf

from distribution_algebra import Gamma, Lognormal, Mixture

edges = [0, 1_000, 1_500, 2_000, 3_000, 4_000, inf]
counts = [80, 60, 120, 400, 250, 90]
mixed = Mixture.fit_brackets(edges, counts, [Lognormal, Gamma])
mixed.distribution.components  # A Lognormal and a Gamma.
```

The list sets the number of components, so leave `components` out. The library tries
every assignment of the listed families to the clusters and keeps the one with the
highest log-likelihood, so the order of the list does not matter. To compare
combinations of families, fit each and compare `log_likelihood`.

The fitted mixture keeps exact arithmetic where its components do: shifting or
scaling it, or adding an independent distribution, gives another mixture.

### The search and its failures

Expectation-maximization can settle on a fit that is only the best among its
neighbors. To guard against this, the search starts from several splits of the
sorted data, some with clusters of equal size and some with uneven ones, and keeps
the most likely result. The same data always gives the same fit.

`converged` is `False` when the search stopped at its limit of 200 rounds while the
likelihood was still improving. Raise the limit with `max_iterations`:

```python
from distribution_algebra import Mixture, Normal

values: list[float] = [8.1, 9.4, 9.9, 10.3, 11.2, 11.8, 12.1, 12.9, 13.6, 15.0]
Mixture.fit(values, Normal, max_iterations=2).converged  # False
Mixture.fit(values, Normal).converged  # True
```

A fit raises a `ValueError` when, from every start, a component is left with almost
no observations, or a continuous one collapses onto a single value (or a single
bracket), where its likelihood has no limit. Fit fewer components then. With a
range of `components`, the numbers that fail this way are left out of the
comparison.

### Clusters of counts

Counts can have two humps too, such as the months from a building permit to
completion when small jobs and large developments are filed together:

```python
from distribution_algebra import Mixture, Poisson

lags: list[int] = [3, 4, 4, 5, 5, 6, 6, 7, 19, 22, 23, 25, 26, 28]
fit = Mixture.fit(lags, Poisson)
fit.distribution.components  # Rates of about 5 and 23.8.
fit.distribution.weights     # About (0.57, 0.43).
```

![Months from permit to completion fitted with one Poisson, which puts its peak in the gap between the data, and with a mixture of two, which has a peak on each group](assets/fitting/count-clusters.png)

`ks` and `log_likelihood` use the probability of each whole number. The families
differ in what they need:

* `Binomial` components share a number of tries, which you pass as `n`, as in
  `Mixture.fit(data, Binomial, n=20)`.
* A `NegativeBinomial` component whose counts vary no more than a Poisson's gets a
  very large `r`, which makes it practically a Poisson.
* A mixture of `Categorical`s is itself one `Categorical`, so the data cannot tell
  its components apart. The fit matches the observed frequencies exactly.

## Looking at a fit

Pass a `Fit` to `plot` to see the data with the fitted density on top, with
[matplotlib](plotting.md) or [Altair](altair_plotting.md).

## Fitting versus approximating

`normal_approx(X)` also returns a Normal, but it starts from a distribution rather
than from data: it is the Normal with the mean and variance of `X`.

| | Fit: `Normal.fit(data)` | Approximation: `normal_approx(X)` |
|---|---|---|
| Input | observed data | a distribution in the library |
| Output | a `Fit`: the distribution, `n`, `log_likelihood` and `ks` | a plain distribution |
| Sampling noise | yes, from the finite sample | none, computed from `X.mean` and `X.var` |
| Criterion | maximum likelihood or moments, chosen by `method` | matching the mean and variance |
| Question answered | which parameters explain this data? | what simple distribution can stand in for this one? |

As `n` grows, `Normal.fit(X.draw(n), method="moments")` approaches
`normal_approx(X)`. The approximation is not exact: its quantiles and tails are only
as good as the central limit theorem allows. `ks_distance` measures the gap, the
same quantity that a `Fit` reports as `ks`.

```python
from distribution_algebra import Poisson, ks_distance, normal_approx

calls = Poisson(lam=400)            # Calls in a day.
approx = normal_approx(calls)       # Normal(mean=400, var=400).
gap = ks_distance(calls, approx)    # About 0.013.

exact = calls.cdf(420)              # P(at most 420 calls).
corrected = approx.cdf(420.5)       # Close to it, with the continuity correction.
```

Theory: [Normal approximation](mathematical-theory.md#normal-approximation),
[Central limit theorem](mathematical-theory.md#central-limit-theorem).

## When the data are not usable

`fit` raises a `ValueError` with the reason when the data are empty, contain
infinite or missing values, lie outside what the distribution allows (for example
a negative value for a `Lognormal`), are all equal, or when the weights are
invalid.
