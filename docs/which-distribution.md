# Which distribution?

Start from the quantity you want to model. Each distribution below lists the
quantities it typically describes and the properties to check before you pick
it.

## At a glance

| Your quantity is… | Reach for | Values |
| --- | --- | --- |
| A measurement that varies symmetrically around a typical value | [Normal](#normal) | any real number |
| A symmetric quantity with extreme outliers, such as a ratio of two noisy readings | [Cauchy](#cauchy) | any real number |
| A symmetric quantity centered on a typical value, with heavier tails than a Normal, such as a mean of few measurements with unknown spread | [StudentT](#studentt) | any real number |
| A change or error that is usually tiny and now and then large, or the difference of two waiting times | [Laplace](#laplace) | any real number |
| The number of successes out of a fixed number of tries | [Binomial](#binomial) | $0, 1, \dots, n$ |
| The number of marked items in a sample taken without replacement, such as aces in a hand of cards | [Hypergeometric](#hypergeometric) | $0, 1, \dots, n$ |
| The number of successes out of tries that each have their own probability | [PoissonBinomial](#poissonbinomial) | $0, 1, \dots, n$ |
| A whole number from a short list with known odds, such as a die roll or a survey answer | [Categorical](#categorical) | the listed whole numbers |
| The number of events in a stretch of time or space, with no fixed cap | [Poisson](#poisson) | $0, 1, 2, \dots$ |
| The number of failed tries before the first success | [Geometric](#geometric) | $0, 1, 2, \dots$ |
| The number of failed tries before the $r$-th success, or a count more spread out than Poisson | [NegativeBinomial](#negativebinomial) | $0, 1, 2, \dots$ |
| A time to failure or a lifetime, where the failure rate changes with age | [Weibull](#weibull) | $x \ge 0$ |
| The length of a two-dimensional error, such as how far a dart lands from the center | [Rayleigh](#rayleigh) | $x \ge 0$ |
| A size with a power-law tail, where a few values dwarf the rest, such as incomes or losses | [Pareto](#pareto) | $x \ge \mu + x_m$ |
| A heavy power-law tail on a quantity that starts at zero, such as claim sizes or waits that can drag on | [Lomax](#lomax) | $x \ge 0$ |
| A positive amount with a long right tail, built up by multiplying factors | [Lognormal](#lognormal) | $x > 0$ |
| The waiting time until the next random event | [Exponential](#exponential) | $x \ge 0$ |
| A total of several waiting times, or a skewed positive amount | [Gamma](#gamma) | $x > 0$ |
| A positive quantity that is one over a Gamma, such as an unknown variance | [InverseGamma](#inversegamma) | $x > 0$ |
| A sum of squared standard Normal errors, such as a squared distance | [ChiSquared](#chisquared) | $x \ge 0$ |
| A probability, rate or fraction | [Beta](#beta) | $0 \le x \le 1$ |
| A quantity known only to lie in a range, with no value in it more likely than another | [Uniform](#uniform) | $a \le x \le b$ |
| A total of several independent Uniform quantities of the same width | [IrwinHall](#irwinhall) | $a \le x \le a + nw$ |
| A quantity with a known minimum and maximum, such as an expert's estimate | [Beta4](#beta4) | $a \le x \le b$ |

## Normal

![Normal(0, 1) and Normal(2, 4)](assets/distributions/normal.png)

`Normal(mean, var)`: the bell curve, set by its mean $\mu$ and variance
$\sigma^2$.

**Typical quantities.** Measurement errors, heights and weights in a population,
test scores, the daily change in a temperature or a price, manufacturing
tolerances, and any total or average of many small independent effects (the
[central limit theorem](mathematical-theory.md#central-limit-theorem) is why it
shows up so often).

**Theory.** [The Normal distribution](mathematical-theory.md#the-normal-distribution), [Central limit theorem](mathematical-theory.md#central-limit-theorem), [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

**Keep in mind.**

* It takes every real value, negative ones included. A Normal for something
  that can't be negative, such as a duration or a price, gives impossible
  values whenever the mean is less than about 3 standard deviations above 0.
* Symmetric, with thin tails: a value more than 3 standard deviations from the
  mean has probability about $0.3\%$, and more than 5 about one in 3.5 million.
  If extreme values matter, check that the data really are this well behaved.
* Exact rules: sums and differences of independent Normals, and adding or
  multiplying by a number, are Normal again. $e^{X}$ (or `c ** X`) of a Normal
  $X$ is Lognormal, and the square of a standard Normal is Chi-squared,
  $\mathcal{N}(0, 1)^2 = \chi^2(1)$.
* To stand a Normal in for another distribution, `normal_approx(X)` matches its mean
  and variance, and `ks_distance` says how far off that is
  ([Normal approximation](mathematical-theory.md#normal-approximation)).

```python
from distribution_algebra import Normal

# One reading from a scale has a true weight of 70 kg plus a measurement error
# with a standard deviation of 0.5 kg, so a variance of 0.25.
reading = Normal(mean=70, var=0.25)

# Two independent readings averaged: Normal stays Normal, and the variance
# halves to 0.125. Distinct instances, because these are separate readings.
average = (Normal(mean=70, var=0.25) + Normal(mean=70, var=0.25)) / 2

# The range that holds 95% of averaged readings. Exact, no sampling.
low, high = average.ci(0.95)  # About 69.31 to 70.69 kg.
```

## Cauchy

![Cauchy(0, 1) and Cauchy(2, 0.5)](assets/distributions/cauchy.png)

`Cauchy(loc, scale)`: a bell-shaped curve centered on $x_0$ (`loc`), half of
whose probability lies within $\gamma$ (`scale`) of the center, but with tails
so heavy that it has no mean and no variance.

**Typical quantities.** The ratio of two independent measurement errors
centered on zero, the point where a beam from a randomly turned lamp hits a
wall, the shape of a spectral line (where physicists call it a Lorentzian),
and noise with occasional huge outliers, used to stress-test methods that
assume a Normal.

**Theory.** [When the theorems do not apply](mathematical-theory.md#when-the-theorems-do-not-apply), [Probability density function](mathematical-theory.md#probability-density-function).

**Keep in mind.**

* No mean and no variance: `mean` and `var` are `nan`. The average of a sample
  never settles down, however large the sample, because one enormous value
  can always swamp the rest. Describe it with the median, quantiles and `ci`
  instead.
* Averaging doesn't help: the average of $n$ independent
  $\mathrm{Cauchy}(x_0, \gamma)$ variables is $\mathrm{Cauchy}(x_0, \gamma)$ again,
  as spread out as one of them.
* Far heavier tails than a Normal: a value more than 10 scales from the center
  has probability about $6\%$, against essentially none for a Normal with the
  same middle 50%.
* Exact rules: sums and differences of independent Cauchys, adding or
  multiplying by a number, and dividing a number by a Cauchy all give a Cauchy
  again. The ratio of two independent centered Normals is Cauchy,
  $\mathcal{N}(0, \sigma_1^2) / \mathcal{N}(0, \sigma_2^2) = \mathrm{Cauchy}(0, \sigma_1 / \sigma_2)$.

```python
from distribution_algebra import Cauchy, P

# A lamp 2 m from a long wall is turned to a random angle facing the wall. Where
# its beam hits, measured from the point nearest the lamp, is Cauchy(0, 2) in m.
spot = Cauchy(loc=0, scale=2)

# Half the spots land within 2 m of the center. Exact, no sampling.
middle = spot.ci(0.5)  # From -2 to 2 m.

# Average 10 independent spots: exactly Cauchy(0, 2) again, no narrower.
average = sum(Cauchy(loc=0, scale=2) for _ in range(10)) / 10

far = P(average > 20)  # About 3%, the same as for a single spot.
```

## Laplace

![Laplace(0, 1) and Laplace(2, 0.5)](assets/distributions/laplace.png)

`Laplace(loc, scale)`: two exponential tails back to back, peaked at $\mu$ (`loc`),
with an average distance of $b$ (`scale`) from it. Its variance is $2 b^2$.

**Typical quantities.** The difference between two waiting times, daily changes in a
price, errors that are usually tiny and now and then large, and the noise added to
published statistics for differential privacy.

**Theory.** [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums), [Probability density function](mathematical-theory.md#probability-density-function).

**Keep in mind.**

* Sharper at the center and heavier in the tails than a Normal with the same mean and
  variance.
* Its tails are exponential, far lighter than a Cauchy's: the mean and variance exist,
  and averages settle down.
* Exact rules: adding or multiplying by a number gives a Laplace again, and the
  difference of two independent Exponentials with rate $\lambda$ is
  $\mathrm{Laplace}(0, 1 / \lambda)$. The sum of two Laplace variables is computed numerically.

```python
from distribution_algebra import Exponential, P

# Two checkout lines each serve their next customer after an Exponential wait with a
# mean of 4 minutes. How much longer does the first line take than the second?
difference = Exponential(rate=0.25) - Exponential(rate=0.25)  # Exactly Laplace(0, 4).

either_way = difference.ci(0.9)  # About -9.2 to 9.2 minutes.
much_slower = P(difference > 8)  # About 6.8%.
```

## StudentT

![StudentT(3) and StudentT(10, 2, 0.5)](assets/distributions/studentt.png)

`StudentT(df, loc=0, scale=1)`: a bell-shaped curve centered on $\mu$ (`loc`)
with heavier tails than a Normal. The smaller the degrees of freedom `df`, the
heavier the tails, and for large `df` it is nearly a Normal. With `df=1` it is a
Cauchy, so `StudentT(df=1)` returns a `Cauchy`.

**Typical quantities.** The error of a sample mean when the spread must be
estimated from the same few measurements, the ratio of a Normal error to an
independent estimate of its own spread, and noise with occasional large outliers
that a Normal would call impossible.

**Theory.** [Probability density function](mathematical-theory.md#probability-density-function), [When the theorems do not apply](mathematical-theory.md#when-the-theorems-do-not-apply).

**Keep in mind.**

* `scale` is not the standard deviation: that is $\sigma\sqrt{\nu / (\nu - 2)}$,
  and only exists for $\nu > 2$. For $1 < \nu \le 2$ the variance is infinite, and
  for $\nu \le 1$ the mean and variance are `nan`.
* Adding two independent Student's t variables is not Student's t, so sums are computed numerically, or sampled when a tail is too heavy.
* Exact rules: `a * T + b` stays Student's t, and a centered Normal divided by the
  square root of an independent Gamma (a `ChiSquared` divided by its degrees of
  freedom, say) is Student's t,
  $\mathcal{N}(0, s^2) / \sqrt{\mathrm{Gamma}(k/2, \theta)} = \mathrm{t}_k(0, s\sqrt{2 / (k\theta)})$.

```python
from distribution_algebra import ChiSquared, Normal, StudentT

# A mean of 5 measurements, standardized with a spread estimated from the same
# 5 measurements (4 degrees of freedom): a standard Normal error over the square
# root of a ChiSquared(4) divided by 4. Exact, no sampling.
error = Normal(mean=0, var=1) / (ChiSquared(df=4) / 4) ** 0.5

# The multiplier for a 95% interval, wider than the Normal's 1.96.
multiplier = error.quantile(0.975)  # About 2.78.

# The same distribution, built directly, and scaled to centimeters around 170.
height = 170 + 3 * StudentT(df=4)
low, high = height.ci(0.95)  # About 161.7 to 178.3 cm.
```

## Binomial

![Binomial(10, 0.5) and Binomial(20, 0.15)](assets/distributions/binomial.png)

`Binomial(n, p)`: the number of successes in $n$ independent tries that each
succeed with probability $p$.

**Typical quantities.** Heads in $n$ coin flips, defective items in a batch,
patients who respond to a treatment, customers who convert out of $n$ visitors,
votes for a candidate in a poll, servers that are up out of a cluster.

**Theory.** [Probability mass function](mathematical-theory.md#probability-mass-function), [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums), [Random sums](mathematical-theory.md#random-sums).

**Keep in mind.**

* Discrete: whole numbers from $0$ to $n$ only, never more than $n$.
* Assumes every try is independent with the same $p$. Contagion, batches from
  one faulty machine or customers who influence each other all break this, and
  the real spread is then wider than Binomial.
* Skewed when $p$ is near $0$ or $1$, roughly symmetric near $p = 1/2$.
  `Binomial(n=1, p=p)` is a single yes/no (Bernoulli) trial.
* Exact rule: independent Binomials with the same $p$ add up,
  $\mathrm{Binomial}(n_1, p) + \mathrm{Binomial}(n_2, p) = \mathrm{Binomial}(n_1 + n_2, p)$.
* Thinning: if each success is kept with probability $q$, independently, the number kept is
  $\mathrm{Binomial}(n, pq)$, as `random_sum(count=Binomial(n, p), summand=Binomial(n=1, p=q))` gives.

```python
import numpy as np

from distribution_algebra import Binomial

# A batch of 20 parts, each defective with probability 15%, independently.
defects = Binomial(n=20, p=0.15)

# The batch is rejected with 6 or more defects: add up the probability of
# 6, 7, ..., 20 defects. Exact, no sampling.
p_reject = defects.pdf(np.arange(6, 21)).sum()  # About 0.067.
```

## Hypergeometric

![Hypergeometric(52, 13, 13) and Hypergeometric(100, 60, 20)](assets/distributions/hypergeometric.png)

`Hypergeometric(population, successes, draws)`: take `draws` items out of `population`
without putting any back, and count how many of the `successes` marked ones you get.

**Typical quantities.** Cards of one suit in a hand, defective parts in a batch sample,
tagged animals in a second catch, and jurors from one group picked from a pool.

**Theory.** [Probability mass function](mathematical-theory.md#probability-mass-function), [Variance and standard deviation](mathematical-theory.md#variance-and-standard-deviation).

**Keep in mind.**

* The draws are not independent: each one changes what is left. With replacement you
  want a [Binomial](#binomial), which the Hypergeometric approaches when the sample is
  a small share of the population.
* Its variance is smaller than the Binomial's, by the factor $(N - n) / (N - 1)$.
* Exact rules: it combines like the [Categorical](#categorical) with the same
  probabilities, so sums, differences, products, minimum, maximum and conditioning are
  exact.

```python
from distribution_algebra import Hypergeometric, P

# A 13-card hand from a 52-card deck, which holds 13 hearts.
hearts = Hypergeometric(population=52, successes=13, draws=13)

average = hearts.mean  # 3.25 hearts.
long_suit = P(hearts >= 6)  # About 6.3%.
```

## PoissonBinomial

![Three tries with probabilities 0.1, 0.5 and 0.9, and eight tries with probabilities 0.2 and 0.8](assets/distributions/poisson_binomial.png)

`PoissonBinomial(probabilities)`: the number of successes in independent tries
where each try has its own success probability $p_i$. It is what a Binomial
becomes when the tries are not alike.

**Typical quantities.** Parcels that each have their own chance of being
redeveloped, loans of different grades that may default, machines of different
ages that may fail, bets with different odds that may win.

**Theory.** [Probability mass function](mathematical-theory.md#probability-mass-function), [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

**Keep in mind.**

* Discrete: whole numbers from $0$ to the number of tries.
* Assumes the tries are independent. Shared causes, such as one recession that
  hits every loan, make the real spread wider.
* Its variance, $\sum_i p_i(1 - p_i)$, is never above the Binomial variance with
  the same mean. Replacing the $p_i$ by their average overstates the spread.
* Exact rule: Binomials with different $p$ add up to a PoissonBinomial, one
  try for each of their tries. So does a Binomial plus a PoissonBinomial, or two
  PoissonBinomials, as long as the total stays at or below 10,000 tries.

```python
from distribution_algebra import Binomial

# Parcels that may be redeveloped, in three groups with different odds.
rundown = Binomial(n=10, p=0.05)
mixed = Binomial(n=8, p=0.2)
prime = Binomial(n=5, p=0.5)

# Different probabilities, so the total is a PoissonBinomial, computed exactly.
redeveloped = rundown + mixed + prime

# The expected number redeveloped, and the chance that at least 8 are.
average = redeveloped.mean  # 4.6 parcels.
at_least_eight = 1 - redeveloped.cdf(7)
```

## Categorical

![Die(6) and Die(6) + Die(6)](assets/distributions/categorical.png)

`Categorical({value: probability, ...})`: a whole number from a finite list, each
value with its own probability. `Die(sides)` is the fair die with faces
$1, \dots, \text{sides}$.

**Typical quantities.** A die roll or a spin of a wheel, a card's rank, a
survey answer coded as a number, the number of items in an order when you know
the odds of each size, the payoff of a game with a few outcomes.

**Theory.** [Probability mass function](mathematical-theory.md#probability-mass-function), [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

**Keep in mind.**

* Discrete, and whole numbers only. Probabilities must be non-negative and add up
  to 1. Values with probability $0$ are dropped.
* Every face is listed, so it suits short lists. For a count with no fixed cap,
  use [Poisson](#poisson) or [NegativeBinomial](#negativebinomial).
* Everything is exact, including the quantiles. A face that appears several
  times on a die is one value with a larger probability.
* Exact rules: the sum, difference and product of independent Categoricals, their
  `minimum` and `maximum`, and adding, subtracting or multiplying by a whole
  number. Each lists every pair of outcomes, so two dice add up to the triangular
  pmf on $2, \dots, 12$. Non-whole numbers fall back to sampling.

```python
from distribution_algebra import Categorical, Die, P

# A board game moves your piece by the sum of two fair dice. Adding the two
# dice lists all 36 pairs of faces, so the pmf is exact.
move = Die(6) + Die(6)

# The chance of moving 10 or more: 4 + 5 + 6 pairs out of 36. Exact, no sampling.
p_far = P(move >= 10)  # 6/36 = 0.1667.

# A loaded die that shows 6 half the time, and the other faces equally often.
loaded = Categorical({1: 0.1, 2: 0.1, 3: 0.1, 4: 0.1, 5: 0.1, 6: 0.5})
average_roll = loaded.mean  # 4.5, against 3.5 for a fair die.
```

## Poisson

![Poisson(1.5) and Poisson(6)](assets/distributions/poisson.png)

`Poisson(lam)`: the number of events in a fixed window when events happen
independently at an average rate of $\lambda$ per window.

**Typical quantities.** Calls to a support line per hour, website requests per
second, insurance claims or security incidents per year, typos per page,
radioactive decays per second, goals in a football match.

**Theory.** [Probability mass function](mathematical-theory.md#probability-mass-function), [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums), [Random sums](mathematical-theory.md#random-sums).

**Keep in mind.**

* Discrete: $0, 1, 2, \dots$ with no upper limit.
* The variance equals the mean, $\lambda$. Real counts are often more spread
  out than that (overdispersed), for example when events come in bursts. If your
  data's variance is well above its mean, Poisson will understate the risk of a
  bad period.
* Skewed to the right for small $\lambda$, close to Normal for large $\lambda$.
* Exact rule: independent Poissons add up,
  $\mathrm{Poisson}(\lambda_1) + \mathrm{Poisson}(\lambda_2) = \mathrm{Poisson}(\lambda_1 + \lambda_2)$.
* Thinning: if each event counts with probability $q$, independently, the number counted is
  $\mathrm{Poisson}(\lambda q)$, as `random_sum(count=Poisson(lam), summand=Binomial(n=1, p=q))` gives.

```python
from distribution_algebra import Poisson

# A help desk gets 4 calls an hour by phone and 2 by chat, on average.
phone = Poisson(lam=4)
chat = Poisson(lam=2)

# Independent Poissons add up exactly: Poisson(6) for all calls in an hour.
calls = phone + chat

# Enough staff for 9 out of 10 hours: the 90th percentile of the count.
staffing = calls.quantile(0.9)  # 9 calls.
```

## Geometric

![Geometric(0.5) and Geometric(0.2)](assets/distributions/geometric.png)

`Geometric(p)`: the number of failed tries before the first success, when each
try succeeds with probability $p$, independently. Its mean is $(1 - p) / p$.
It is the Negative Binomial with $r = 1$, and `Geometric(p)` gives you exactly
that `NegativeBinomial(r=1, p=p)`, so every Negative Binomial rule applies.

**Typical quantities.** Failed login attempts before one gets through, sales
calls before the first sale, retries before a flaky request succeeds, rolls of
a die before the first six, months before a part fails when each month carries
the same risk.

**Theory.** [Probability mass function](mathematical-theory.md#probability-mass-function).

**Keep in mind.**

* Discrete: $0, 1, 2, \dots$ with no upper limit, and the most likely value is
  $0$. It counts failures, not tries: the number of tries including the
  success is one more, `Geometric(p) + 1`, with mean $1 / p$.
* Memoryless: after 10 failures, the number still to come has the same
  distribution as at the start. That is right for independent tries with a
  fixed $p$, and wrong when each try teaches you something or wears something
  out.
* Exact rule: independent Geometrics with the same $p$ add up to a Negative
  Binomial, $\mathrm{Geometric}(p) + \mathrm{Geometric}(p) = \mathrm{NegativeBinomial}(2, p)$.
  The first success of several independent Geometrics, `minimum(X, Y)`, is
  Geometric again, $\mathrm{Geometric}\bigl(1 - (1 - p_1)(1 - p_2)\bigr)$.

```python
from distribution_algebra import Geometric

# A flaky request succeeds 80% of the time. Failed tries before it gets through:
failures = Geometric(p=0.8)

average = failures.mean  # 0.25 failures.

# How many retries to allow so that 99.9% of requests get through in the end:
# the 99.9th percentile of the number of failures. Exact, no sampling.
retries = failures.quantile(0.999)  # 4 retries.
```

## NegativeBinomial

![NegativeBinomial(3, 0.5) and NegativeBinomial(5, 0.4)](assets/distributions/negative_binomial.png)

`NegativeBinomial(r, p)`: the number of failed tries before the $r$-th success,
when each try succeeds with probability $p$, independently. Its mean is
$r(1 - p) / p$ and its variance $r(1 - p) / p^2$, always more than the mean.

**Typical quantities.** Sales calls missed before closing $r$ deals, games
lost before a team's $r$-th win, defective parts made before $r$ good ones. With
a shape $r$ that need not be a whole number, it is the usual model for counts
that are more spread out than a Poisson: insurance claims per policy, accidents
per driver, hospital visits per patient, bug reports per module.

**Theory.** [Probability mass function](mathematical-theory.md#probability-mass-function), [Random sums](mathematical-theory.md#random-sums).

**Keep in mind.**

* Discrete: $0, 1, 2, \dots$ with no upper limit. It counts failures, not
  tries: the number of tries including the $r$-th success is $X + r$.
* The variance is the mean times $1 / p$, so a small $p$ gives a long right
  tail. As $r$ grows with the mean held fixed, it gets closer to a Poisson.
* Exact rule: independent Negative Binomials with the same $p$ add up,
  $\mathrm{NegativeBinomial}(r_1, p) + \mathrm{NegativeBinomial}(r_2, p) = \mathrm{NegativeBinomial}(r_1 + r_2, p)$.
* Thinning: if each failure is counted with probability $q$, independently, the number counted is
  $\mathrm{NegativeBinomial}(r, p / (p + q(1 - p)))$, by `random_sum`.

```python
from distribution_algebra import NegativeBinomial

# A sales rep closes each call with probability 0.2. Calls missed before the
# 3rd sale this week, and before 2 more sales next week:
this_week = NegativeBinomial(r=3, p=0.2)
next_week = NegativeBinomial(r=2, p=0.2)

# Same p, so the total is exactly NegativeBinomial(5, 0.2).
missed = this_week + next_week

average = missed.mean          # 20 missed calls.
bad_case = missed.quantile(0.95)  # 39: a slow fortnight.
```

## Lognormal

![Two Lognormals with mean 1](assets/distributions/lognormal.png)

`Lognormal(mean, var)`: a positive variable whose logarithm is Normal. The
library takes the Lognormal's own mean and variance, not those of its
logarithm (use `Lognormal.from_normal_mean_var` for those).

**Typical quantities.** Incomes, house prices, the cost of an incident or a
claim, project and repair durations, file sizes, city populations, the size of
particles, and stock prices over time. Anything that grows by multiplying many
small independent factors.

**Theory.** [Probability density function](mathematical-theory.md#probability-density-function), [Median and mode](mathematical-theory.md#median-and-mode).

**Keep in mind.**

* Positive values only.
* Skewed to the right with a heavy tail: the mean is above the median, so a
  typical value is smaller than the average, and rare large values carry much
  of the total. Report a median and a high percentile, not just the mean.
* The larger the variance relative to the mean, the heavier the tail.
* Exact rules: products and quotients of independent Lognormals, multiplying by
  a positive number, and powers are Lognormal again. Sums are not, and are
  computed numerically, or sampled when a tail is too heavy.
* To stand a single Lognormal in for a sum of them, use `lognormal_approx`. See
  [Lognormal approximations](mathematical-theory.md#lognormal-approximations).

```python
from distribution_algebra import Lognormal

# A repair costs 2,000 on average with a standard deviation of 1,500, and the
# price level rises by a Lognormal factor of about 10% (give or take 5%).
cost = Lognormal(mean=2_000, var=1_500**2)
inflation = Lognormal(mean=1.10, var=0.05**2)

# Product of independent Lognormals: exactly Lognormal again.
next_year = cost * inflation

# All three are exact, no sampling.
typical = next_year.median  # About 1,760: less than the mean.
average = next_year.mean    # 2,200.
bad_case = next_year.quantile(0.95)  # About 5,300: the heavy right tail.
```

## Pareto

![Pareto(1, 1), Pareto(2, 1) and Pareto(4, 1)](assets/distributions/pareto.png)

`Pareto(shape, scale=1, loc=0)`: with shape $\alpha$ and scale $x_m$, a variable of at
least $x_m$ with $P(X > x) = (x / x_m)^{-\alpha}$, a power law. `loc` shifts it, and
[`Lomax(shape, scale)`](#lomax) returns the Pareto shifted to start at 0.

**Typical quantities.** Incomes and wealth above a threshold, city sizes, file sizes,
and large insurance losses: anything where a few values dwarf the rest.

**Theory.** [Power laws and the Pareto distribution](mathematical-theory.md#power-laws-and-the-pareto-distribution), [When the theorems do not apply](mathematical-theory.md#when-the-theorems-do-not-apply).

**Keep in mind.**

* The tail is far heavier than a Lognormal's. The mean is infinite for
  $\alpha \le 1$ and the variance for $\alpha \le 2$, so averages of samples can
  jump around however many you take.
* The default starts at `scale`, not at 0. Use [`Lomax`](#lomax) for a quantity that starts at 0.
* Exact rules: multiplying by a positive number and adding a number give a Pareto, a
  positive power of a Pareto with `loc=0` is Pareto, and the `minimum` of independent
  Paretos with the same scale and location is Pareto. `exp` of an Exponential is
  Pareto. Sums of Paretos are computed numerically, or sampled when a tail is too heavy.

```python
from distribution_algebra import P, Pareto

# Claims of at least 10 thousand dollars, with a power-law tail.
claim = Pareto(shape=2.5, scale=10)

average = claim.mean            # About 16.7 thousand.
typical = claim.median          # About 13.2 thousand.
huge = P(claim > 100)           # About 0.32% exceed 100 thousand.
```

## Lomax

![Lomax(1, 1), Lomax(2, 1) and Lomax(4, 1)](assets/distributions/lomax.png)

`Lomax(shape, scale=1)`: with shape $\alpha$ and scale $\lambda$, a positive variable
with $P(X > x) = (1 + x / \lambda)^{-\alpha}$. It is the Pareto shifted to start at 0,
also called the Pareto of the second kind, and `Lomax(shape, scale)` gives you exactly
that `Pareto(shape, scale=scale, loc=-scale)`, so every Pareto rule with a location applies.

**Typical quantities.** Insurance claims, file and message sizes, and waiting times
whose rate differs from one case to the next: an Exponential wait whose rate is itself
Gamma is Lomax.

**Theory.** [Power laws and the Pareto distribution](mathematical-theory.md#power-laws-and-the-pareto-distribution).

**Keep in mind.**

* Positive values only, and the most likely value is $0$.
* The mean is $\lambda / (\alpha - 1)$ for $\alpha > 1$ and infinite otherwise. The
  variance is infinite for $\alpha \le 2$.
* Exact rules: multiplying by a positive number and adding a number give a Pareto, and
  the `minimum` of independent Lomaxes with the same scale is Lomax. Powers are sampled, and sums are
  computed numerically, or sampled when a tail is too heavy.

```python
from distribution_algebra import Lomax, P

# Repair times in hours: usually short, now and then very long.
repair = Lomax(shape=3, scale=4)

average = repair.mean           # 2 hours.
typical = repair.median         # About 1.04 hours.
long_job = P(repair > 8)        # About 3.7% take more than 8 hours.
```

## Exponential

![Exponential(0.5), Exponential(1) and Exponential(2)](assets/distributions/exponential.png)

`Exponential(rate)`: the waiting time until the next event when events happen
independently at an average rate of $\lambda$ per unit of time. Its mean is
$1 / \lambda$. It is the Gamma with shape 1, and `Exponential(rate)` gives you
exactly that `Gamma(shape=1, scale=1 / rate)`, so every Gamma rule applies.

**Typical quantities.** The time until the next customer arrives, the next call
comes in, the next request hits a server or the next earthquake strikes; the
gap between radioactive decays; the lifetime of a part that fails at random
rather than by wearing out. It is the waiting-time side of the Poisson
distribution: if counts per hour are $\mathrm{Poisson}(\lambda)$, the gaps
between events are $\mathrm{Exponential}(\lambda)$.

**Theory.** [Survival function](mathematical-theory.md#survival-function), [Probability density function](mathematical-theory.md#probability-density-function).

**Keep in mind.**

* Non-negative values only, and the most likely value is $0$: short waits are
  common, long ones rare.
* Memoryless: having waited 10 minutes already doesn't make the wait left any
  shorter. That is right for random arrivals and wrong for anything that wears
  out or ages, such as a tyre or a person; use a Gamma (shape above 1) there.
* Skewed to the right, with a standard deviation equal to its mean. The tail
  is exponential, lighter than a Lognormal's.
* Exact rules: multiplying by a positive number changes the rate,
  $c \cdot \mathrm{Exponential}(\lambda) = \mathrm{Exponential}(\lambda / c)$, and
  independent Exponentials with the same rate add up to a Gamma,
  $\mathrm{Exponential}(\lambda) + \mathrm{Exponential}(\lambda) = \mathrm{Gamma}(2, 1 / \lambda)$.

```python
from distribution_algebra import Exponential

# A support line gets 6 calls an hour at random, so the wait for the next
# call is Exponential with rate 6 per hour.
wait = Exponential(rate=6)

# Convert hours to minutes: multiplying by 60 divides the rate by 60.
wait_minutes = 60 * wait

average = wait_minutes.mean           # 10 minutes.
typical = wait_minutes.median         # About 6.9 minutes: below the mean.
long_wait = wait_minutes.quantile(0.95)  # About 30 minutes, 1 time in 20.
```

## Gamma

![Gamma(1, 2), Gamma(3, 1) and Gamma(9, 0.5)](assets/distributions/gamma.png)

`Gamma(shape, scale)`: with shape $k$ and scale $\theta$, a positive variable
with mean $k\theta$. For whole-number $k$ it is the total of $k$ independent
Exponential waiting times, each with mean $\theta$.

**Typical quantities.** The time until the $k$-th event in a stream of random
events,
service and repair times, rainfall totals, insurance claim sizes, and the
lifetime of a part. In Bayesian work it is the standard prior for a positive
rate, such as a Poisson's $\lambda$.

**Theory.** [Probability density function](mathematical-theory.md#probability-density-function), [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

**Keep in mind.**

* Positive values only.
* Skewed to the right. Small shapes are very skewed: shape 1 is the
  Exponential, and shape below 1 goes to infinity at $0$. As the shape grows
  the Gamma looks more and more Normal.
* Its tail is exponential, lighter than a Lognormal's. For costs where a few
  huge values dominate, a Lognormal is often the safer choice.
* $\mathrm{Gamma}(1, \theta)$ is the Exponential with rate $1 / \theta$,
  and the Chi-squared distribution with $\nu$ degrees of freedom is
  $\mathrm{Gamma}(\nu / 2, 2)$.
* Exact rules: multiplying by a positive number scales $\theta$, and
  independent Gammas with the same scale add up,
  $\mathrm{Gamma}(k_1, \theta) + \mathrm{Gamma}(k_2, \theta) = \mathrm{Gamma}(k_1 + k_2, \theta)$.
  Adding an Exponential with rate $1 / \theta$ adds $1$ to the shape.
* Shares of a total are Beta: for Gammas $X$ and $Y$ with shapes $k_1$ and
  $k_2$ and the same scale, $X / (X + Y)$ is exactly [$\mathrm{Beta}(k_1, k_2)$](#beta).
* One over a Gamma is an [InverseGamma](#inversegamma).

```python
from distribution_algebra import Exponential

# Customers arrive at random, on average every 2 minutes, so each gap is
# Exponential with rate 1/2 per minute.
first_gap = Exponential(rate=0.5)
second_gap = Exponential(rate=0.5)
third_gap = Exponential(rate=0.5)

# The time until the third customer: three same-rate Exponentials add up to
# exactly Gamma(shape=3, scale=2).
third_arrival = first_gap + second_gap + third_gap

average = third_arrival.mean         # 6 minutes.
slow = third_arrival.quantile(0.95)  # About 12.6 minutes.
```

## InverseGamma

![InverseGamma(1, 1), InverseGamma(3, 3) and InverseGamma(9, 9)](assets/distributions/inverse_gamma.png)

`InverseGamma(shape, scale)`: with shape $\alpha$ and scale $\beta$, one over a
$\mathrm{Gamma}(\alpha, 1 / \beta)$ variable. Its mean is $\beta / (\alpha - 1)$.

**Typical quantities.** An unknown variance in Bayesian work, where it is the
standard prior for the variance of a Normal, and one over a rate, such as the hours
per unit of output when the units per hour are Gamma.

**Theory.** [Reciprocals and the inverse gamma distribution](mathematical-theory.md#reciprocals-and-the-inverse-gamma-distribution).

**Keep in mind.**

* Positive values only, skewed to the right.
* The tail is a power law, much heavier than a Gamma's. The mean is infinite for
  $\alpha \le 1$ and the variance for $\alpha \le 2$.
* `scale` is the rate of the Gamma it is one over: $1 / \mathrm{Gamma}(k, \theta)$ is
  $\mathrm{InverseGamma}(k, 1 / \theta)$.
* Exact rules: $c / \mathrm{Gamma}(k, \theta) = \mathrm{InverseGamma}(k, c / \theta)$ for
  $c > 0$, and $c$ divided by an InverseGamma is a Gamma again. Multiplying or
  dividing by a positive number stays InverseGamma. Sums are computed
  numerically, or sampled when a tail is too heavy.

```python
from distribution_algebra import Gamma, P

# What past runs say about the precision (1 / variance) of a sensor's noise,
# in 1 / cm^2.
precision = Gamma(shape=5, scale=0.5)

# The variance is exactly InverseGamma(shape=5, scale=2).
variance = 1 / precision

average = variance.mean           # 0.5 cm^2.
high = variance.quantile(0.95)    # About 1.02 cm^2.
noisy = P(variance > 1)           # About 5.3%.
```

## Weibull

![Weibull(0.8, 1), Weibull(2, 1) and Weibull(5, 1)](assets/distributions/weibull.png)

`Weibull(shape, scale)`: with shape $k$ and scale $\lambda$, a positive variable
with $P(X > x) = e^{-(x / \lambda)^k}$. The shape says how the failure rate changes
with age: below 1 it falls, at 1 it is constant (the Exponential), above 1 it rises.
[`Rayleigh(scale)`](#rayleigh) returns a Weibull with shape 2.

**Typical quantities.** Lifetimes of parts that wear out or fail early, the strength
of the weakest link in a chain, and wind speeds.

**Theory.** [Weibull distribution and weakest links](mathematical-theory.md#weibull-distribution-and-weakest-links), [Survival function](mathematical-theory.md#survival-function).

**Keep in mind.**

* Positive values only.
* `scale` is not the mean, which is $\lambda\,\Gamma(1 + 1/k)$. It is the age by
  which about 63% have failed.
* A shape far below 1 gives a very long tail; a large shape gives a sharp peak near
  `scale`.
* Exact rules: multiplying by a positive number scales `scale`, a positive power
  stays Weibull (so does a power of an Exponential), and the `minimum` of
  independent Weibulls with the same shape is Weibull. Sums are computed numerically, except that
  a shape of 1 adds like an Exponential.

```python
from distribution_algebra import P, Weibull, minimum

# A pump has two bearings that wear out: Weibull with shape 2 and a scale of 10 years.
left = Weibull(shape=2, scale=10)
right = Weibull(shape=2, scale=10)

# The pump stops at the first failure, exactly Weibull(2, 10 / sqrt(2)).
pump = minimum(left, right)

average = pump.mean         # About 6.27 years.
early = P(pump < 2)         # About 7.7% fail within 2 years.
```

## Rayleigh

![Rayleigh(0.5), Rayleigh(1) and Rayleigh(2)](assets/distributions/rayleigh.png)

`Rayleigh(scale)`: the distance from the origin of a point whose two coordinates
are independent $\mathcal{N}(0, \sigma^2)$. The scale $\sigma$ is the most likely
distance, and the mean is $\sigma \sqrt{\pi / 2}$. It is the Weibull with shape 2,
and `Rayleigh(scale)` gives you exactly that `Weibull(shape=2, scale=scale * sqrt(2))`,
so every Weibull rule applies.

**Typical quantities.** How far a dart, a shot or a GPS fix lands from its target
when the error along each axis is Normal, the speed of a wind whose two horizontal
components are Normal, and the strength of a radio signal that arrives by many
scattered paths.

**Theory.** [Weibull distribution and weakest links](mathematical-theory.md#weibull-distribution-and-weakest-links), [The Normal distribution](mathematical-theory.md#the-normal-distribution).

**Keep in mind.**

* Positive values only, in the same unit as the two coordinates.
* `scale` is the standard deviation of each coordinate, not of the distance.
* It assumes both errors are centered on zero, independent and equally spread. An
  aim that is biased or wider in one direction is not Rayleigh.
* Exact rules: multiplying by a positive number scales `scale`, and the `minimum`
  of independent Rayleighs is Rayleigh.

```python
from distribution_algebra import Normal, P

# A dart misses the center by a Normal amount across and up, 2 cm standard deviation.
across = Normal(mean=0, var=4)
up = Normal(mean=0, var=4)

# Its distance from the center is exactly Rayleigh with scale 2.
distance = (across**2 + up**2) ** 0.5

average = distance.mean       # About 2.5 cm.
inside = P(distance < 3)      # About 68% land within 3 cm.
```

## ChiSquared

![ChiSquared(1), ChiSquared(3) and ChiSquared(8)](assets/distributions/chisquared.png)

`ChiSquared(df)`: with $k$ degrees of freedom, the sum of the squares of $k$
independent standard Normals, $Z_1^2 + \dots + Z_k^2$. Its mean is $k$ and its
variance $2k$.

**Typical quantities.** The squared distance of a point from its target when
the error along each axis is a standard Normal, such as a dart's miss or a
machined part's offset. The spread of Normal data: for $n$ measurements with
sample variance $s^2$ and true variance $\sigma^2$, $(n - 1)s^2 / \sigma^2$ is
$\chi^2(n - 1)$. Test statistics such as Pearson's goodness-of-fit statistic,
and the power of Normal noise in a signal.

**Theory.** [Probability density function](mathematical-theory.md#probability-density-function).

**Keep in mind.**

* Non-negative values only. Below $2$ degrees of freedom the density goes to
  infinity at $0$; with exactly $2$ it is the Exponential with rate $1 / 2$.
* Skewed to the right, less so as $k$ grows: for large $k$ it looks Normal.
* Only standard Normals square to a Chi-squared. A Normal with mean $0$ and
  variance $\sigma^2$ squares to $\sigma^2 \chi^2(1) = \mathrm{Gamma}(1/2, 2\sigma^2)$,
  and a Normal with a nonzero mean squares to a noncentral Chi-squared, which
  is sampled.
* It is a Gamma with scale $2$: $\chi^2(k) = \mathrm{Gamma}(k / 2, 2)$.
* Exact rules: independent Chi-squareds add up,
  $\chi^2(k_1) + \chi^2(k_2) = \chi^2(k_1 + k_2)$; multiplying by a positive
  number gives a Gamma, $c \cdot \chi^2(k) = \mathrm{Gamma}(k / 2, 2c)$; and
  $\mathcal{N}(0, 1)^2 = \chi^2(1)$.

```python
from distribution_algebra import Normal

# A machined hole should sit at a target point. Its offset along each of the
# three axes, measured in standard deviations, is an independent standard Normal.
x_offset = Normal(mean=0, var=1)
y_offset = Normal(mean=0, var=1)
z_offset = Normal(mean=0, var=1)

# Each square is exactly ChiSquared(1), and independent Chi-squareds add up,
# so the squared distance from the target is ChiSquared(3).
squared_distance = x_offset**2 + y_offset**2 + z_offset**2

average = squared_distance.mean           # 3: one for each axis.
cutoff = squared_distance.quantile(0.99)  # About 11.3: flags 1 part in 100.
```

## Beta

![Beta(2, 5), Beta(5, 5) and Beta(0.5, 0.5)](assets/distributions/beta.png)

`Beta(alpha, beta)`: a variable between $0$ and $1$, with mean
$\alpha / (\alpha + \beta)$. Think of $\alpha$ and $\beta$ as counts of
successes and failures already seen.

**Typical quantities.** An unknown probability or rate: a conversion rate, a
click-through rate, a defect rate, the prevalence of a disease, a batting
average. Also fractions and proportions, such as the share of a budget spent or
the fraction of a task completed. It is the standard prior for a Binomial's
$p$.

**Theory.** [Probability density function](mathematical-theory.md#probability-density-function).

**Keep in mind.**

* Bounded: values lie between $0$ and $1$ only.
* Very flexible in shape: $\mathrm{Beta}(1, 1)$ is flat (uniform), equal
  $\alpha$ and $\beta$ are symmetric, and $\alpha, \beta < 1$ pile up at both
  ends (U-shaped).
* Larger $\alpha + \beta$ means a narrower distribution, the way more data
  means more certainty.
* A share of a total of [Gammas](#gamma) is Beta: $X / (X + Y)$ for two Gammas
  with the same scale.
* No exact rules for arithmetic between Betas: sums are computed numerically and
  other results are sampled.

```python
from distribution_algebra import Beta

# 12 sign-ups out of 200 visitors. Starting from a flat Beta(1, 1), the
# uncertainty about the true sign-up rate is Beta(1 + 12, 1 + 188).
rate = Beta(alpha=13, beta=189)

best_guess = rate.mean       # About 0.064.
low, high = rate.ci(0.95)    # About 0.035 to 0.101: still quite uncertain.
```

## Uniform

![Uniform(0, 1), Uniform(1, 3) and Uniform(-1, 4)](assets/distributions/uniform.png)

`Uniform(low, high)`: a variable equally likely to be anywhere between $a$ and
$b$, with mean $(a + b) / 2$ and variance $(b - a)^2 / 12$.

**Typical quantities.** The wait for a bus or train that runs on a fixed
timetable when you arrive at a random moment, the position of a break along a
cable, the rounding error of a measurement (between $-0.5$ and $0.5$ of the
last digit), the phase of a wave, a random arrival time within a time slot. It
is also the honest choice when all you know is a range.

**Theory.** [Probability density function](mathematical-theory.md#probability-density-function).

**Keep in mind.**

* Bounded: values lie between $a$ and $b$ only, and every stretch of the same
  length is equally likely. Real quantities usually cluster somewhere inside
  their range; if you have a "most likely" value, use a Beta4 instead.
* Symmetric, so the mean and median are both the midpoint. It has no single
  most likely value.
* $\mathrm{Uniform}(0, 1)$ is $\mathrm{Beta}(1, 1)$.
* Exact rule: adding or multiplying by a number gives a Uniform again,
  $a \cdot \mathrm{Uniform}(l, h) + b = \mathrm{Uniform}(a l + b,\ a h + b)$, with the
  ends swapped when $a < 0$. Independent Uniforms of the same width add up to an
  [IrwinHall](#irwinhall), and Uniforms of different widths are added numerically.

```python
from distribution_algebra import Uniform

# A bus comes every 12 minutes and you reach the stop at a random moment, so
# your wait is equally likely to be anything from 0 to 12 minutes.
wait = Uniform(low=0, high=12)

# Then a 25-minute ride. Adding a number shifts the interval: exactly
# Uniform(25, 37).
trip = wait + 25

average = trip.mean          # 31 minutes.
on_time = trip.quantile(0.9)  # 35.8 minutes: leave that early, late 1 day in 10.
```

## IrwinHall

![IrwinHall with n = 2, 3 and 6](assets/distributions/irwinhall.png)

`IrwinHall(n, low, width)`: the total of $n$ independent Uniforms that each
span the same width $w$. It runs from $a$, the sum of the Uniforms' lower ends,
to $a + nw$, with mean $a + nw / 2$ and variance $nw^2 / 12$.

**Typical quantities.** The total duration of several steps that each take
anywhere between the same minimum and maximum, the sum of rounding errors from
$n$ readings, the total of several random shares, and the usual
"add twelve random numbers" approximation of a Normal.

**Theory.** [Central limit theorem](mathematical-theory.md#central-limit-theorem).

**Keep in mind.**

* Bounded and symmetric, with its peak in the middle. Two Uniforms make a
  triangle, three make three joined parabolas, and as $n$ grows the shape
  approaches the Normal bell, though it never reaches beyond $a + nw$.
* A single Uniform is the case $n = 1$, so an `IrwinHall` always has $n \ge 2$:
  `Uniform` stays a class of its own because it is much more common, and it can be fitted.
* Exact rules: independent Uniforms of the same width add up to an `IrwinHall`,
  and further Uniforms or Irwin-Halls of that width add to $n$. Differences work
  too, since $-\mathrm{Uniform}$ is a Uniform. Adding a number or multiplying by
  a nonzero number gives an `IrwinHall` again, mirrored when the number is negative.
  Uniforms of different widths are added numerically.

```python
from distribution_algebra import Uniform

# Three independent legs of a trip each take anywhere from 10 to 20 minutes.
leg_a = Uniform(low=10, high=20)
leg_b = Uniform(low=10, high=20)
leg_c = Uniform(low=10, high=20)

# Equal widths, so the total is exactly IrwinHall(3, 30, 10).
trip = leg_a + leg_b + leg_c

average = trip.mean            # 45 minutes.
on_time = trip.quantile(0.95)  # About 53.3 minutes: late 1 trip in 20.
```

## Beta4

![Two Beta4s on 3 to 10](assets/distributions/beta4.png)

`Beta4(alpha, beta, minimum, maximum)`: a Beta stretched from $[0, 1]$ onto
any interval $[a, b]$.

**Typical quantities.** Expert estimates given as "at least, most likely, at
most": task durations in a project plan (as in PERT), costs with a contractual
ceiling, the time a trip takes on a known route, a percentage that has
practical floor and ceiling values.

**Theory.** [Probability density function](mathematical-theory.md#probability-density-function).

**Keep in mind.**

* Bounded: values never fall outside $[a, b]$, so outcomes beyond the stated
  range have probability zero. Pick the bounds wide enough.
* Skewed toward whichever end is more likely: $\alpha < \beta$ leans toward the
  minimum, $\alpha > \beta$ toward the maximum.
* No exact rules for arithmetic: sums are computed numerically and other results
  are sampled.

```python
from distribution_algebra import Beta4, seed

seed(0)

# Two project tasks: design takes 3 to 10 days, most likely about 5, and
# build takes 5 to 15 days, most likely about 8.
design = Beta4(alpha=2, beta=4, minimum=3, maximum=10)
build = Beta4(alpha=2, beta=3, minimum=5, maximum=15)

# The total has no exact formula, so it is computed numerically.
total = design + build

average = total.mean               # About 14.3 days.
deadline = total.quantile(0.9)     # About 17.5 days covers 9 projects in 10.
```
