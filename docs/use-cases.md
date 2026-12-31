# Use cases

`distribution-algebra` is for any problem where the inputs are uncertain and
you care about the whole range of outcomes, not just a single best guess. If you
can write your answer as a formula, you can replace each uncertain number in it
with a distribution and the library will carry that uncertainty through to the
result.

This page is about *what* the library is good for. Each section is a short,
self-contained example you can paste into a Python session.

## The pattern

Almost every use follows the same three steps:

1. **Describe each uncertain input** as a distribution: a `Normal` for a
   quantity that varies symmetrically around a typical value, a `Lognormal` for
   a positive quantity with a long right tail (costs, durations, sizes), a
   `Poisson` or `Binomial` for counts, and a `Beta` for a probability or a
   fraction. [Which distribution?](which-distribution.md) goes through every
   distribution the library has, with plots. If you have data instead of known
   parameters, [fit a distribution to it](fitting-data.md).
2. **Combine them with ordinary arithmetic** (`+`, `-`, `*`, `/`, `**`).
3. **Summarize the result** with `mean`, `median`, `quantile(q)` for a
   percentile, or `ci(level)` for the range that holds a given share of
   outcomes. [Mathematical theory](mathematical-theory.md) defines the
   [moments](mathematical-theory.md#3-moments) and the
   [quantile function](mathematical-theory.md#quantile-function) behind them.

When a combination has a known formula, such as a sum of Normals or a product
of Lognormals, the result is that exact distribution. Other sums and differences
of independent variables are [computed numerically](mathematical-theory.md#numerical-convolution),
and give the same answer on every run. Everything else is a large random sample of
possible outcomes. You summarize all three the same way.

## Risk estimation

Risk is usually *how often something goes wrong* times *how much it costs when
it does*. The same model applies to equipment failures, insurance claims,
supply-chain disruptions, security incidents and fraud.

```python
from distribution_algebra import Lognormal, P, Poisson, random_sum

incidents_per_year = Poisson(lam=3.0)                  # About 3 a year.
cost_per_incident = Lognormal(mean=20_000, var=15_000**2)  # Usually modest, sometimes huge.

# Each incident has its own cost, so this is a random sum, not a product.
annual_loss = random_sum(count=incidents_per_year, summand=cost_per_incident)

annual_loss.mean            # 60000, the expected annual loss, exact.
annual_loss.quantile(0.95)  # A bad year: the 95th percentile.
P(annual_loss > 200_000)    # The chance that the insurance limit is not enough.
```

See [random sums](mathematical-theory.md#random-sums) for why `incidents_per_year * cost_per_incident`
would overstate the spread.

The tail percentiles are what make this useful: two risks with the same expected
loss can have very different worst cases.

For a quick bell-curve summary of a total, `normal_approx` gives the Normal with the
same mean and variance, and `ks_distance` says how much any probability can be off.
See [Normal approximation](mathematical-theory.md#normal-approximation).

For reliability questions, lifetimes are often `Weibull`, and `minimum` gives the
lifetime of a system that stops at its first failure. See
[weakest links](mathematical-theory.md#weibull-distribution-and-weakest-links).

When rare huge losses matter most, a `Pareto` has the heavy power-law tail that a
`Lognormal` lacks. See
[power laws](mathematical-theory.md#power-laws-and-the-pareto-distribution).

## Conditioning on what you observe

Sometimes you only see an outcome when it crosses a threshold. Losses under an
insurance deductible are never reported, so the claims an insurer sees follow a
different distribution from the losses behind them. `truncate` gives that
distribution: the original, given that it lies in a range (a
[conditional distribution](mathematical-theory.md#conditional-distribution)).

```python
from distribution_algebra import Lognormal, truncate

loss = Lognormal(mean=20_000, var=15_000**2)

# Claims are losses given that they exceed the 5,000 deductible.
reported = truncate(loss, low=5_000)
reported.mean                # Higher than loss.mean: the small ones are missing.
reported.quantile(0.95)      # A large claim.
```

Outcomes outside the range are dropped and the rest are rescaled, and for a
named distribution like this Lognormal the result's mean, variance and
percentiles are exact.

## Monte Carlo simulation, minus the loops

A typical Monte Carlo script draws samples for every input, pushes them through
a formula in a loop or with array code, and then summarizes. Here, the formula
*is* the simulation. The
[law of large numbers](mathematical-theory.md#law-of-large-numbers) is why more
draws give a steadier answer.

```python
from distribution_algebra import Normal, Lognormal, seed

seed(1)
units = Normal(mean=10_000, var=1_500**2)
price = Lognormal(mean=12.0, var=2.0**2)
fixed_costs = Normal(mean=80_000, var=10_000**2)

profit = units * price - fixed_costs

profit.ci(0.9)  # The range that holds 90% of outcomes.
```

## Forecasting and planning

Project schedules, budgets and capacity plans are sums of uncertain parts. When
the parts are Normal, the total is exactly Normal, so there is no sampling noise
at all.

```python
from distribution_algebra import Normal

design = Normal(mean=10.0, var=2.0**2)  # Days.
build = Normal(mean=25.0, var=5.0**2)
test = Normal(mean=8.0, var=3.0**2)

total = design + build + test  # Normal(mean=43.0, var=38.0), exact.

total.quantile(0.8)  # A date you can commit to with 80% confidence.
```

Parts need not be Normal. Task durations are often skewed, and a sum such as
`Gamma(shape=4, scale=2) + Lognormal(mean=25, var=25)` has no named answer, so it is
computed numerically: `quantile`, `ci` and `P` still need no seed, and `error_bound`
says how far off the probabilities can be.

## Counting events

Arrivals, defects, failures and requests are counts. Sums of independent Poisson
counts are Poisson (a
[convolution](mathematical-theory.md#distributions-of-functions-and-sums)), and sums of Binomial counts with the same success rate are
Binomial, so totals across days, sites or teams stay exact.

```python
from distribution_algebra import Binomial, Poisson

tickets = Poisson(lam=40.0) + Poisson(lam=25.0) + Poisson(lam=15.0)  # Three queues.
tickets  # Poisson(lam=80.0)

passed = Binomial(n=200, p=0.97) + Binomial(n=300, p=0.97)  # Two production batches.
passed  # Binomial(n=500, p=0.97)
```

## Growth and compounding

Quantities that multiply, such as yearly growth factors, returns or scaling
ratios, are naturally Lognormal, and the product of independent Lognormals is
Lognormal again.

```python
from distribution_algebra import Lognormal

year_1 = Lognormal(mean=1.07, var=0.10**2)
year_2 = Lognormal(mean=1.05, var=0.12**2)
year_3 = Lognormal(mean=1.06, var=0.08**2)

growth = year_1 * year_2 * year_3  # Exact Lognormal.

growth.median, growth.quantile(0.05)
```

## Probabilities that are themselves uncertain

When a rate is only known roughly, a `Beta` distribution can describe it, and
you can push that uncertainty into the counts it produces.

```python
from distribution_algebra import Beta, Normal, seed

seed(2)
conversion_rate = Beta(alpha=30, beta=970)        # Roughly 3%, from past data.
visitors = Normal(mean=50_000, var=5_000**2)

signups = visitors * conversion_rate

signups.mean, signups.ci(0.9)
```

## Teaching and exploring probability

Because results are ordinary objects with a `plot` method (install the `plot`
extra), the library is also a quick way to *see* probability: what adding two
distributions does to the spread, why products of positive quantities skew right,
and how a sample-based result approximates an exact one.

```python
from distribution_algebra import Normal
from distribution_algebra.plotting import plot

x = Normal(mean=0.0, var=1.0)
plot(x)
plot(x + Normal(mean=3.0, var=4.0))
```

## Fitting a distribution to data

The examples above start from distributions whose parameters you already know.
When you have observations instead, `fit` estimates the parameters by
[maximum likelihood](mathematical-theory.md#likelihood-and-maximum-likelihood)
and reports how well the result matches the data. Fit each family you are
considering to the same data, compare them, and keep the one that matches best.

```python
from distribution_algebra import Fit, Gamma, Lognormal, P

# Monthly rents ($) from a sample of listings.
rents: list[int] = [
    1450, 1620, 1700, 1850, 1900, 2100, 2200, 2350, 2600, 2900, 3300, 4100
]

# Fit each candidate family to the same data.
lognormal: Fit[Lognormal] = Lognormal.fit(rents)
gamma: Fit[Gamma] = Gamma.fit(rents)

# `ks` is the largest gap between the data's cumulative curve and the fitted one,
# so the smaller it is, the closer the match.
lognormal.ks  # About 0.126.
gamma.ks      # About 0.132: a little further from the data.

# The fitted distribution is an ordinary one, so everything above applies to it.
rent: Lognormal = lognormal.distribution
rent.median     # About 2,235.
rent.ci(0.9)    # The range holding 90% of rents: about (1,376, 3,632).
P(rent > 3_000)  # The share of rents above $3,000: about 0.16.
```

`fit` also takes weights, and there are ways to build a distribution from a mean
and variance, from two quantiles, or from counts per bracket when there is no raw
data. See [Fitting distributions to data](fitting-data.md), and the
[goodness of fit](mathematical-theory.md#goodness-of-fit) entry for what `ks`
measures.

## When not to use it

Different variables are always
[independent](mathematical-theory.md#independent-random-variables), and a variable reused in an
expression is the same variable each time (see
[Independence](index.md#independence)). If your inputs are strongly
[correlated](mathematical-theory.md#correlation), or you need conditioning or inference from data,
a probabilistic-programming library is a better fit.
