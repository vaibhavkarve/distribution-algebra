<p align="center">
  <a href="https://github.com/vaibhavkarve/distribution-algebra">
    <img src="https://github.com/vaibhavkarve/distribution-algebra/raw/main/docs/assets/banner.png"
         alt="distribution-algebra: a calculator for random variables" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://pypi.org/project/distribution-algebra/"><img src="https://img.shields.io/pypi/v/distribution-algebra?color=2a9d8f" alt="PyPI version"></a>
  <a href="https://pypi.org/project/distribution-algebra/"><img src="https://img.shields.io/pypi/pyversions/distribution-algebra" alt="Supported Python versions"></a>
  <a href="https://github.com/vaibhavkarve/distribution-algebra/actions/workflows/ci.yml"><img src="https://github.com/vaibhavkarve/distribution-algebra/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/vaibhavkarve/distribution-algebra/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/coverage-100%25-2a9d8f" alt="Test coverage: 100%"></a>
  <a href="https://vaibhavkarve.github.io/distribution-algebra/"><img src="https://img.shields.io/badge/docs-mkdocs-3a7bd5" alt="Documentation"></a>
  <a href="https://github.com/vaibhavkarve/distribution-algebra/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-6c5ce7" alt="License: BSD-3-Clause"></a>
  <br>
  <a href="https://peps.python.org/pep-0561/"><img src="https://img.shields.io/badge/types-typed-2a9d8f" alt="Typed (PEP 561)"></a>
  <a href="https://github.com/astral-sh/ty"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json" alt="Checked with ty"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Linted with Ruff"></a>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="Managed with uv"></a>
  <a href="https://0rwx.com/"><img src="https://github.com/vaibhavkarve/distribution-algebra/raw/main/docs/assets/ai-w.png" width="20" height="20" alt="AI:W, AI collaboration"></a>
</p>

<div align="center">
<table>
  <tr>
    <td align="center" width="96">
      <a href="https://0rwx.com/"><img src="https://github.com/vaibhavkarve/distribution-algebra/raw/main/docs/assets/ai-w.png" width="80" height="80" alt="AI:W, AI collaboration"></a>
    </td>
    <td>
      <b>Written by a human, now maintained with AI.</b><br>
      The original library was written by hand. Every new feature and idea is still chosen and shaped by a person.<br>
      AI now writes most new code, and a person reviews every line before it is merged.
    </td>
  </tr>
</table>
</div>

**distribution-algebra is a calculator for random variables authored by
[Vaibhav Karve](https://vaibhavkarve.github.io).** Write uncertain
quantities as probability distributions, then add, subtract, multiply, divide
and exponentiate them like ordinary numbers. Where a sum or product has an exact
closed form, you get it back exactly. Other sums are computed numerically, with a
stated error bound. Everywhere else, the library falls back to Monte Carlo
sampling, with the same operators.

```python
from distribution_algebra import Normal, Poisson

x = Normal(mean=1.0, var=9.0)
y = Normal(mean=1.0, var=16.0)
x + y                 # Normal(mean=2.0, var=25.0), exact.

z = x * Poisson(lam=3.0)   # No closed form, so this is a Monte Carlo sample.
z.mean, z.quantile(0.95)
```

<details open>
<summary><b>Combining variables</b></summary>
<p align="center">
  <img src="https://github.com/vaibhavkarve/distribution-algebra/raw/main/docs/assets/algebra-combining.png"
       alt="Exact rules that combine variables; separate variables are independent. aX+bY+c of Normals is Normal; aX+bY+c of Cauchys is Cauchy; aX+bY+c of Categoricals with whole numbers a, b and c is a Categorical; Poisson plus Poisson is Poisson; Binomial plus Binomial with the same p is Binomial, and with different p it is Poisson-binomial; Poisson-binomial plus Poisson-binomial is Poisson-binomial; Gamma plus Gamma with the same scale is Gamma; Negative Binomial plus Negative Binomial with the same p is Negative Binomial; Uniform plus Uniform of the same width w is an Irwin-Hall with n = 2, and Irwin-Hall(m) plus Irwin-Hall(n) of the same width is Irwin-Hall(m+n); c times X to the a times Y to the b of Lognormals (c positive, a and b not 0, Y optional) is Lognormal; a centered Normal divided by a centered Normal is Cauchy; a centered Normal divided by the square root of a Gamma(k/2, theta) is Student's t with k degrees of freedom and scale s times the square root of 2/(k theta); the product of Categoricals is a Categorical; an Exponential minus an Exponential with the same rate is Laplace. Sums with no closed form: any sum or difference of independent named variables, scaled or shifted, such as a Gamma plus a Lognormal, gets a pdf, cdf and quantile from an FFT convolution with a stated error bound. Special cases: an Exponential is a Gamma with shape 1; a Weibull with shape 1 is a Gamma with shape 1; a Rayleigh with scale sigma is a Weibull with shape 2 and scale sigma times the square root of 2; a Lomax is a Pareto shifted down by its scale; a Chi-squared with k degrees of freedom is a Gamma with shape k/2 and scale 2; a Student's t with 1 degree of freedom is a Cauchy; a Geometric is a Negative Binomial with r = 1; a Hypergeometric with population N, K successes and n draws is a Categorical; a Uniform is a Beta with both shapes 1, and an Irwin-Hall with n = 1; a Binomial with n trials is a Poisson-binomial whose n probabilities are all p. Adding the same variable n times gives nX, and X-X is 0"
       width="600">
</p>
</details>
<details>
<summary><b>Constants, functions, minimum and maximum</b></summary>
<p align="center">
  <img src="https://github.com/vaibhavkarve/distribution-algebra/raw/main/docs/assets/algebra-transforming.png"
       alt="Exact rules for one variable with a constant, for functions, and for minimum and maximum. c to the power of a Normal (c positive) is Lognormal, and log takes a Lognormal back to a Normal; c times a Gamma (c positive) is Gamma; c divided by a Gamma with shape k and scale theta (c positive) is an inverse gamma with shape k and scale c/theta, and c divided by an inverse gamma is a Gamma; c times an inverse gamma (c positive) is an inverse gamma; c times a Weibull (c positive) is a Weibull with its scale times c; a Weibull to the power p (p positive) is a Weibull with shape k/p and scale lambda to the p; a Gamma with shape 1 and scale theta to the power p is a Weibull with shape 1/p and scale theta to the p; aX+b of a Pareto (a positive) is a Pareto; a Pareto to the power p (p positive) is a Pareto with shape alpha/p and scale x_m to the p; exp of a Gamma with shape 1 and scale theta is a Pareto with shape 1/theta and scale 1, and log takes a Pareto with shape alpha and scale 1 back to a Gamma with shape 1 and scale 1/alpha; the square of a Normal with mean 0 and variance s2 is Gamma with shape 1/2 and scale 2 s2; aX+b of a Uniform (a not 0) is Uniform; c divided by a Cauchy is Cauchy; aX+b of a Student's t (a not 0) is a Student's t with the same degrees of freedom; aX+b of a Laplace (a not 0) is Laplace; 1 minus a Beta is a Beta; the absolute value of a centered Normal is a Normal truncated to non-negative values; the absolute value of a Uniform on (-h, h) is a Uniform on (0, h); the absolute value of a non-negative X is X. The minimum of Exponentials is Exponential; the minimum of Weibulls with the same shape is a Weibull; the minimum of Paretos with the same scale is a Pareto whose shapes add; the minimum of Geometrics is Geometric; the minimum or maximum of Bernoullis is a Bernoulli; the minimum of Betas with first shape 1 is a Beta whose second shapes add, and the maximum of Betas with second shape 1 is a Beta whose first shapes add, on any shared interval, Uniforms included; the minimum or maximum of a Poisson-binomial and a Binomial, or of two Categoricals, is a Categorical"
       width="600">
</p>
</details>
<details>
<summary><b>Conditioning, mixtures and fitting</b></summary>
<p align="center">
  <img src="https://github.com/vaibhavkarve/distribution-algebra/raw/main/docs/assets/algebra-inference.png"
       alt="Exact rules for conditioning, mixtures and fitting. Truncating any distribution to an interval is exact; the probability P(X > c) is an exact number; a Normal given an observed value of a jointly Normal variable is Normal; a variable with finitely many values given an event about such variables is a Categorical. A mixture stays a mixture under a sum, difference, product, quotient, power, minimum or maximum with a variable, and under exp, log and absolute value, when every component has an exact rule for the operation. A random sum of independent terms keeps its exact mean and variance, and is exact for a Poisson, Binomial or Negative Binomial count of Bernoulli terms (thinning) and for a finite count of Categorical terms. A distribution can be fitted to data: fit to observed values, fit_brackets to counts in value ranges, and from_quantiles to two quantiles. Mixture.fit fits a mixture to clusters of values or of counts. A combination with no rule, such as a product of a Beta and a Poisson, becomes Monte Carlo samples"
       width="600">
</p>
</details>

## Installation

```shell
pip install distribution-algebra            # Core library.
pip install "distribution-algebra[plot]"    # Adds matplotlib plotting.
pip install "distribution-algebra[altair]"  # Adds Vega-Altair plotting.
```

Python 3.11 or newer is required.

## What can you use it for?

Any time a number in your model is really a range of possible values, you can
write it as a distribution and let the arithmetic carry the uncertainty through.
A few common shapes of problem:

- **Risk estimation.** Combine how likely an event is with how costly it would
  be, and read off the expected loss and the bad-case tail (say, the 95th
  percentile). The same pattern fits operational, financial, safety and
  security risk.
- **Monte Carlo simulation without the boilerplate.** Instead of writing sampling
  loops, write the formula. `revenue = units * price - costs` works when every
  term is a distribution.
- **Forecasting and planning.** Project timelines, budgets, demand and capacity
  are sums and products of uncertain parts. Add up task durations, multiply
  demand by unit cost, and get a distribution of outcomes instead of a single
  guess.
- **Counting things.** Arrivals, failures, defects or support tickets per day are
  often Poisson, Binomial or Negative Binomial. Their sums stay in the same
  family, so totals across teams, machines or days come out exact.
- **Growth and compounding.** Quantities that multiply, such as returns, growth
  rates and scaling factors, are naturally Lognormal, and products of Lognormals
  stay Lognormal.
- **Teaching and exploring probability.** See what happens to a distribution's
  shape, mean and spread when you add, scale or multiply it, and plot the result.

For worked examples of each, see [Use cases](https://vaibhavkarve.github.io/distribution-algebra/use-cases/).
For classic probability puzzles solved with the library, see
[Puzzles and paradoxes](https://vaibhavkarve.github.io/distribution-algebra/puzzles-and-paradoxes/).
For the definitions and results behind the library, see
[Mathematical theory](https://vaibhavkarve.github.io/distribution-algebra/mathematical-theory/).

## Features

- **Distributions:** `Normal`, `Lognormal`, `Gamma`, `InverseGamma`, `Exponential`, `Weibull` (and `Rayleigh`), `Pareto` (and `Lomax`), `ChiSquared`, `Uniform`, `Cauchy`, `Laplace`, `StudentT`, `Beta`, `Beta4` (a Beta stretched onto any
  interval), `IrwinHall` (a sum of equally wide Uniforms), `Poisson`, `Binomial`, `PoissonBinomial` (successes among trials with different probabilities), `NegativeBinomial`, `Geometric`, `Hypergeometric` (draws without replacement) and `Categorical` (a whole number from a list with given
  probabilities; `Die(6)` is a fair die), as well as user-defined univariate distributions and sample-based `Vectorized`
  distributions.
- **Exact algebra where it exists:**
  - Normal ± Normal is Normal, and so is any affine transform `a * X + b`.
  - Poisson + Poisson is Poisson.
  - Binomial + Binomial with the same success probability `p` is Binomial. With different
    probabilities the sum is a `PoissonBinomial`, exact too.
  - NegativeBinomial + NegativeBinomial with the same `p` is NegativeBinomial. It
    counts the failures before the `r`-th success, and `Geometric(p)` is
    `NegativeBinomial(1, p)`, so Geometric + Geometric with the same `p` is
    `NegativeBinomial(2, p)`.
  - Categorical ± Categorical and Categorical × Categorical list every pair of outcomes, so
    two dice add up to the triangular pmf on 2..12, exactly. The same goes for
    adding, subtracting or multiplying by a whole number.
  - Gamma + Gamma with the same scale is Gamma, and so is `c * Gamma` for `c > 0`.
  - `c / Gamma` for `c > 0` is `InverseGamma`, `c / InverseGamma` is Gamma, and
    `c * InverseGamma` stays InverseGamma.
  - `Exponential(rate)` is `Gamma(1, 1 / rate)`, so it follows the Gamma rules:
    Exponential + Exponential with the same rate is Gamma, and `c * Exponential` is
    Exponential for `c > 0`.
  - `c * Weibull` for `c > 0` and `Weibull ** p` for `p > 0` are Weibull, and so is a
    positive power of an Exponential. The minimum of independent Weibulls with the same
    shape is Weibull.
  - `a * Pareto + b` for `a > 0` is Pareto, a positive power of a Pareto is Pareto, the
    minimum of independent Paretos with the same scale and location is Pareto, `exp` of an
    Exponential is Pareto and `log` of `Pareto(shape)` is Exponential.
  - ChiSquared + ChiSquared is ChiSquared, `c * ChiSquared` is Gamma for `c > 0`, and
    the square of a standard Normal, `Normal(0, 1) ** 2`, is `ChiSquared(1)`.
  - `a * Uniform + b` is Uniform for any number `a ≠ 0` (the ends swap when `a < 0`).
  - Uniform + Uniform of the same width is `IrwinHall(2, ...)`, and more Uniforms or
    Irwin-Halls of that width add to `n`. `a * IrwinHall + b` stays Irwin-Hall.
  - Lognormal × Lognormal and Lognormal ÷ Lognormal are Lognormal, as are
    `Lognormal ** c` and `c ** Normal`.
  - `a * StudentT + b` is Student's t, `StudentT(df=1)` is a Cauchy, and a centered
    Normal divided by the square root of a Gamma (or a `ChiSquared`) is Student's t.
  - `a * Laplace + c` is Laplace, and the difference of two Exponentials with the same
    rate is Laplace.
  - A Hypergeometric combines like the Categorical with the same probabilities.
  - Cauchy ± Cauchy is Cauchy, and so are `a * Cauchy + b` and `c / Cauchy` for
    numbers `a, c ≠ 0`. The ratio of two centered Normals is Cauchy. A Cauchy has no
    mean or variance (both are `nan`), so describe it with quantiles.
- **Functions of a variable:** `exp`, `log`, `sin`, `cos` and `abs`. `exp(Normal)` is
  Lognormal and `log(Lognormal)` is Normal, exactly; the rest are sampled. `log`
  refuses a variable that can be zero or negative. `abs` of a centered Normal is
  a truncated Normal (`truncate(X, low=0)`), `abs(Uniform(-h, h))` is `Uniform(0, h)`, and `abs(X)` of a variable
  that is never negative is `X` itself.
- **Minimum and maximum:** `minimum(X, Y, ...)` and `maximum(X, Y, ...)`, also
  against numbers. The minimum of independent Exponentials is Exponential, the
  minimum of independent Geometrics is Geometric, the minimum or maximum of
  Bernoullis (`Binomial(1, p)`) is a Bernoulli, and the minimum or maximum of
  independent Uniforms on one interval is a Beta4 (a Beta on `[0, 1]`), and the
  minimum or maximum of Categoricals (dice) is a Categorical; the rest
  are sampled.
- **Mixtures:** `Mixture([X, Y], [0.3, 0.7])` is X with probability 0.3 and Y otherwise, for
  any number of components of one kind (all continuous or all discrete). Its pdf, cdf,
  quantiles, mean and variance are exact (weighted sums, and the law of total variance).
  Adding, subtracting, multiplying, dividing or raising to a power with a number or an
  independent variable, negation, `abs`, `exp`, `log`, the minimum or maximum with an
  independent variable, `truncate` and `given` apply to every component (truncation also
  reweights them), wherever the components have an exact rule. `Mixture.fit(data, Lognormal, components=2)` and `Mixture.fit_brackets` fit two
  clusters, of continuous values or counts, by expectation-maximization; `components=range(1, 4)` lets the data choose, and
  `Mixture.fit(data, [Normal, Cauchy])` gives each cluster its own family.
- **Random sums:** `random_sum(count=N, summand=X)` is the total of a random number `N` of independent
  copies of `X`, such as the claims in a year. Its mean and variance are always exact. A Poisson,
  Binomial or Negative Binomial `N` of Bernoulli terms (`Binomial(1, q)`) is again a Poisson,
  Binomial or Negative Binomial, and a finite `N` (Binomial, Poisson-binomial, Categorical)
  of Categorical terms is a Categorical; the rest is sampled.
- **Truncation:** `truncate(X, low, high)` is X given that it lies in `[low, high]`,
  with an exact pdf, cdf, quantiles, mean and variance (closed form for a truncated
  Normal).
- **Conditioning:** `given(X, X + Y > c)` is X given an event about other variables
  that it depends on, and `given(skill, score == 90)` is X given an observed
  value. Both are exact for variables with finitely many values (dice, coins) and
  for observed Normals, and sampled otherwise. `P(A, given=B)` is a conditional
  probability, and `correlation` and `covariance` measure dependence (see
  [Conditioning](#conditioning)).
- **Normal approximation:** `normal_approx(X)` is the Normal with the mean and variance
  of `X`, and `ks_distance(X, Y)` is the largest gap between two cumulative distributions.
- **Probabilities of events:** `P(X > 3)`, `P(X <= Y)` and so on, exact from the cdf
  for named distributions and for differences with a closed form (see
  [Probabilities](#probabilities)).
- **Numeric sums:** a sum or difference of independent variables with no closed
  form, such as `Gamma + Lognormal`, gets a `pdf`, `cdf` and `quantile` from an FFT
  convolution, the same on every run, with `error_bound` saying how far off the `cdf`
  can be.
- **Monte Carlo everywhere else:** products, quotients, powers and most functions with
  no exact rule, and expressions that reuse a variable, become a `Vectorized`
  distribution backed by random samples. Exact, numeric and sampled results are
  summarized the same way, with `mean`, `median`, `quantile` and `ci`.
- **`draw`** samples of any size from any distribution, and **`plot`** its density
  or mass function with matplotlib or [Vega-Altair](https://altair-viz.github.io/)
  (see [Plotting](#plotting)).
- **Fully typed** and checked with ty, with a docstring on every module, class
  and function, and 100% line and branch test coverage.

## Built on SciPy

distribution-algebra relies on [SciPy](https://scipy.org/) for the named
distributions: the cdf, survival function and quantiles of `Normal`, `Gamma`,
`Beta`, `Poisson`, `Binomial` and the others come from `scipy.stats`. Many
thanks to the SciPy developers.

This library covers the arithmetic of random variables: adding, multiplying and
conditioning them, with exact answers where they exist. It exposes only the
common knobs of each distribution. If you need everything SciPy offers, such as
every method and option of its distributions, goodness-of-fit and hypothesis
tests, or other advanced statistics, use [`scipy.stats`](https://docs.scipy.org/doc/scipy/reference/stats.html)
directly.

## Plotting

Plotting is optional, and you pick the backend by the extra you install.
Neither matplotlib nor Altair is installed with the base package.

| Backend    | Install                                            | Import                                            |
|------------|----------------------------------------------------|---------------------------------------------------|
| matplotlib | `pip install "distribution-algebra[plot]"`         | `from distribution_algebra.plotting import plot`  |
| Altair     | `pip install "distribution-algebra[altair]"`       | `from distribution_algebra.altair_plotting import plot` |

The matplotlib `plot` draws on an axis (`ax=`, or the current one). The Altair
`plot` returns a chart, which you can show in a notebook, save with
`.save("chart.html")`, or combine with Altair's `+`, `|` and `&`:

```python
from distribution_algebra import Normal, Poisson
from distribution_algebra.altair_plotting import plot

chart = plot(Normal(mean=0, var=1)) | plot(Poisson(lam=4), width=300)
chart.save("chart.html")
```

Both draw continuous distributions as a density histogram of their sample with
the pdf on top, and discrete distributions as bars with the pmf on top.

## Independence

Each distribution object is one random variable, and different objects are
independent. `Normal(mean=1.0, var=9.0) + Normal(mean=1.0, var=9.0)` is the sum
of two independent draws, so its variance is 18.

A variable used more than once in an expression is the same random variable
every time, even through intermediate results:

```python
from distribution_algebra import Binomial, Normal

x: Normal = Normal(mean=1.0, var=9.0)

assert x + x == Normal(mean=2.0, var=36.0)  # Same as 2 * x, not two independent draws.
x - x        # Always 0.
x * x        # Same as x ** 2.
x / x        # Always 1.
(2 * x) - x  # Same as x: variance 9, not 45.

# Wealth after 20 rounds that each gain 50% or lose 40%. Wins and losses
# come from the same `wins`, so they always add up to 20.
wins = Binomial(n=20, p=0.5)
wealth = 1.5**wins * 0.6 ** (20 - wins)  # Mean about 1.05**20.
```

## Sums with no closed form

A sum or difference of independent variables that has no named answer is computed
on a grid instead of by sampling, so it needs no seed:

```python
from distribution_algebra import Gamma, Lognormal, P

total = Gamma(shape=2, scale=1) + Lognormal(mean=1, var=0.5)
total.mean            # 3.0, exact.
total.quantile(0.99)  # 8.01..., the same on every run.
total.error_bound     # 0.00085...: the cdf is within this of the truth.
P(total > 10)
```

When `Config.numeric_tolerance` (default 0.001) can't be met, as with a `Cauchy`
term, `error_bound` is None and the answers come from a sample. See
[numeric](https://vaibhavkarve.github.io/distribution-algebra/numeric/).

When both sides of an operation share a variable, the result is sampled with
each shared variable drawn once. Otherwise the exact closed forms still apply.

## Reproducible results and summaries

Operations with no closed form or numeric sum (for example `Normal * Poisson`)
are computed from random samples, so by default each run gives slightly
different numbers. Call `seed` to make them reproducible, or pass a
generator to `to_vectorized` or `draw` directly:

```python
from distribution_algebra import Normal, Poisson, seed

seed(42)  # Reseeds the library-wide generator.
z = Normal(mean=0.0, var=1.0) * Poisson(lam=2.0)

# Or seed just one sample, without touching the library-wide generator.
x = Normal(mean=2.0, var=4.0).to_vectorized(size=10_000, rng=7)

print(z.mean, z.std, z.median)
print(z.quantile(0.9))  # 90th percentile.
print(z.ci(0.95))       # Central interval holding 95% of the sample.
```

To change a setting such as the sample size for one block of code only, use
`config_context`. Every setting is restored when the block ends:

```python
from distribution_algebra import Normal, Poisson, config_context

with config_context(sample_size=1_000_000, rng=0):
    precise = (Normal(mean=0.0, var=1.0) * Poisson(lam=2.0)).var
```

Named distributions have the same `quantile` and `ci` methods, computed
exactly instead of from a sample:

```python
print(Normal(mean=0.0, var=1.0).ci(0.95))  # (-1.959..., 1.959...)
print(Poisson(lam=2.0).quantile(0.9))      # 4.0
```

## Probabilities

Comparing a distribution with `<`, `<=`, `>` or `>=` gives an event, and `P`
gives its probability:

```python
from distribution_algebra import Normal, P, Poisson

x = Normal(mean=0.0, var=1.0)
y = Normal(mean=1.0, var=3.0)

P(x > 1.96)              # 0.0249..., exact.
P(x > y)                 # 0.3085..., exact, since x - y is Normal.
P(Poisson(lam=2.0) >= 3) # 0.3233...; for discrete variables >= and > differ.
P(x + 1 > x)             # 1.0, since both sides share x.
```

A comparison against a number is exact for every named distribution. A
comparison between two distributions is `P(x - y > 0)`, so it is exact when
`x - y` has a closed form and estimated from a sample otherwise. An event is
not a `bool`, so `if x > 0:` raises an error instead of quietly picking a
branch. Comparing with `==` against a number is an event too (`P(Poisson(lam=2.0) == 3)`
is the probability of exactly 3, and `given(X, Y == 3)` observes `Y = 3`), while `==`
between two distributions still compares their parameters.

## Conditioning

Variables that were built from each other, or from a common variable, depend on
each other, and `given` conditions on that dependence:

```python
from distribution_algebra import Die, Normal, P, correlation, given

skill = Normal(mean=100, var=225)
score = skill + Normal(mean=0, var=100)   # score shares skill's draw.
given(skill, score == 130)               # Normal(mean=120.8, var=69.2), exact.
correlation(skill, score)                 # 0.83..., exact.

first, second = Die(6), Die(6)
P(first >= 5, given=first + second >= 10) # 0.833, exact: every outcome is listed.
given(first, first + second >= 10)        # A Categorical on 4, 5, 6.
```

Sums of Normals that share a variable stay Normal, with the right covariance.
`given((X, Y), event)` conditions several variables together and keeps their
pairing, so `correlation` shows how selection makes independent variables
negatively correlated (Berkson's paradox).

## Development

The project is managed with [uv](https://docs.astral.sh/uv/) and
[just](https://just.systems/). After a change, run these in order:

```shell
just lint       # ruff, including docstring rules (Google style).
just typecheck  # ty.
just test       # pytest on Python 3.11 and 3.14, failing below 100% coverage.
```

CI runs the same checks on every pull request. To run a few tests without the
coverage check, pass `--no-cov`, for example
`uv run pytest tests/test_normal.py --no-cov`.

Many tests are [Hypothesis](https://hypothesis.readthedocs.io/) properties, checked
on 100 random examples each. To search harder for a counterexample, try 5,000:
`uv run pytest tests --no-cov --hypothesis-profile=thorough`.

## Documentation

The full API reference lives at
[vaibhavkarve.github.io/distribution-algebra](https://vaibhavkarve.github.io/distribution-algebra/).

## Contributing

Bug reports, feature requests, and problem ideas are welcome as
[issues](https://github.com/vaibhavkarve/distribution-algebra/issues/new/choose).
Pull requests are limited to the project's collaborators. See
[CONTRIBUTING.md](https://github.com/vaibhavkarve/distribution-algebra/blob/main/CONTRIBUTING.md).

## Contributors

Thank you to all the contributors who have helped improve `distribution-algebra`!

[![paarthjawalkar](https://avatars.githubusercontent.com/u/334091017?s=64&v=4)](https://github.com/paarthjawalkar "paarthjawalkar")

## License

`distribution-algebra` is written by [Vaibhav Karve](https://vaibhavkarve.github.io)
and released under the [BSD 3-Clause License](https://github.com/vaibhavkarve/distribution-algebra/blob/main/LICENSE).
