# Puzzles and paradoxes

Well-known probability problems, solved with `distribution-algebra`. Each one
links to an authoritative write-up of the problem and its standard solution,
says how the library approaches it (and where it needs a helping hand), and
gives a short code block you can paste into a Python session as is.

Every code block on this page is run by the test suite
(`tests/test_puzzles_and_paradoxes.py`), which checks its answers against the
known values.

## Classic puzzles

### Monty Hall problem

Reference: [Monty Hall Problem, Wolfram MathWorld](https://mathworld.wolfram.com/MontyHallProblem.html)

The library has no notion of doors or of a host who knows where the car is, so
the one step of reasoning that makes the puzzle work is done by hand: the host
always opens an empty door, so switching wins exactly when your first pick was
wrong. With that, "your first pick is right" is a `Binomial(n=1, p=1/3)` and
"switching wins" is one minus it. The answer is a sampled estimate of the exact
$2/3$, so it moves slightly with the seed.

```python
from distribution_algebra import Binomial, seed

seed(0)
first_pick_right = Binomial(n=1, p=1 / 3)  # 1 if your first door hides the car.
switch_wins = 1 - first_pick_right         # The host's reveal makes this exact.

p_stay = first_pick_right.mean  # 1/3, exact.
p_switch = switch_wins.mean     # About 0.667, sampled.
```

### de Méré's dice bets

Reference: [de Méré's Problem, Wolfram MathWorld](https://mathworld.wolfram.com/deMeresProblem.html)

The Chevalier de Méré won money betting on at least one six in 4 rolls of a die
and lost it betting on at least one double six in 24 rolls of two dice, though
he reasoned the two bets were equal. Each bet counts successes over independent
rolls, so each is a `Binomial`, and "at least one" is the sum of its
probability mass from 1 upwards. Both answers are exact, with no sampling.

```python
import numpy as np

from distribution_algebra import Binomial

sixes = Binomial(n=4, p=1 / 6)          # Sixes in 4 rolls of one die.
double_sixes = Binomial(n=24, p=1 / 36)  # Double sixes in 24 rolls of two dice.

p_first_bet = sixes.pdf(np.arange(1, 5)).sum()           # 0.5177: a winning bet.
p_second_bet = double_sixes.pdf(np.arange(1, 25)).sum()  # 0.4914: a losing bet.
```

### Problem of points

Reference: [Problem of points, Wikipedia](https://en.wikipedia.org/wiki/Problem_of_points)

Two players stop a fair game early, when the first needs 2 more wins and the
second needs 3. Fermat's trick is to imagine the game played out for the
4 rounds that would settle it for certain. The first player takes the match if
they win at least 2 of those 4 rounds, so their share of the stakes is the
upper tail of a `Binomial(n=4, p=0.5)`. The answer, $11/16$, is exact.

```python
import numpy as np

from distribution_algebra import Binomial

needs_a, needs_b = 2, 3
rounds_left = needs_a + needs_b - 1  # 4 rounds always settle the match.
wins_a = Binomial(n=rounds_left, p=0.5)

share_a = wins_a.pdf(np.arange(needs_a, rounds_left + 1)).sum()  # 11/16 = 0.6875.
share_b = 1 - share_a                                            # 5/16 = 0.3125.
```

### Birthday problem

Reference: [Birthday Problem, Wolfram MathWorld](https://mathworld.wolfram.com/BirthdayProblem.html)

This uses the classic Poisson approximation rather than the exact product
formula. Among 23 people there are $\binom{23}{2} = 253$ pairs, and each pair shares a
birthday with probability $1/365$, so the number of matching pairs is close to a `Poisson`
with mean $\lambda = 253/365$. The chance that nobody shares is then its mass at zero, $e^{-\lambda}$. The
pairs are not quite independent, so this gives 0.500 where the exact answer is
0.493; the code computes both for comparison. Birthdays are taken as uniform
over 365 days, ignoring leap years.

```python
from math import comb, prod

import numpy as np

from distribution_algebra import Poisson

people = 23
matching_pairs = Poisson(lam=comb(people, 2) / 365)

p_no_match = matching_pairs.pdf(np.array([0]))[0]  # 0.4999, approximate.
p_match = 1 - p_no_match                           # 0.5001: better than even.
p_match_exact = 1 - prod((365 - i) / 365 for i in range(people))  # 0.5073.
```

### Two-child paradox

Reference: [Boy or girl paradox, Wikipedia](https://en.wikipedia.org/wiki/Boy_or_girl_paradox)

The library has no conditioning, so the conditional probability is written out
by hand from the probability mass of `Binomial(n=2, p=0.5)`, the number of boys
in a two-child family. The answer depends on how you learned there is a boy.
If you only know the family has at least one boy, both are boys with
probability $1/3$. If you know the older child is a boy, the younger is a boy
with probability $1/2$. Both answers are exact.

```python
import numpy as np

from distribution_algebra import Binomial

boys = Binomial(n=2, p=0.5)
p_none, p_one, p_two = boys.pdf(np.arange(3))  # 1/4, 1/2, 1/4.

p_two_given_at_least_one = p_two / (p_one + p_two)  # 1/3.

younger_is_boy = Binomial(n=1, p=0.5)  # Once the older is known to be a boy.
p_two_given_older_is_boy = younger_is_boy.mean  # 1/2.
```

## Sums and limits

### Galton board

Reference: [Galton Board, Wolfram MathWorld](https://mathworld.wolfram.com/GaltonBoard.html)

A ball falling through 10 rows of pegs bounces left or right at each one, so
its bin is the number of rightward bounces: a sum of 10 coin flips. Adding
`Binomial` distributions with the same `p` gives a `Binomial` again, so the
library returns the exact bin distribution, `Binomial(n=10, p=0.5)`. Two
things to watch. Each peg must be its own instance, because adding a
distribution to itself (`X + X`) means `2 * X`, not two independent bounces.
And give `sum` a starting value of `Binomial(n=0, p=0.5)`: by default it starts
from the number 0, and `0 + Binomial` drops to a sampled approximation.

```python
import numpy as np

from distribution_algebra import Binomial

rows = 10
pegs = (Binomial(n=1, p=0.5) for _ in range(rows))  # One instance per peg.
bin_ = sum(pegs, start=Binomial(n=0, p=0.5))         # Start from "no bounces yet".

is_exact = bin_ == Binomial(n=rows, p=0.5)  # True: an exact Binomial, not a sample.

p_middle_bin = bin_.pdf(np.array([5]))[0]  # 252/1024 = 0.246, exact.
p_edge_bin = bin_.pdf(np.array([0]))[0]    # 1/1024: almost never.
```

### Square-root law

Reference: [Standard error, Wikipedia](https://en.wikipedia.org/wiki/Standard_error)

The average of $n$ independent measurements with spread $\sigma$ has variance
$\sigma^2/n$, so its spread is only $\sigma/\sqrt{n}$: averaging $n = 100$ readings
cuts the noise by $\sqrt{100} = 10$, not by 100. This holds for any distribution
with a finite variance, not just the Normal. The code shows it twice. For
`Normal` readings the library knows that a sum of Normals is Normal, so the
answer is exact. For skewed `Lognormal` readings with the same mean and spread
there is no closed form, so the library samples, and gets the same answer. As
with the Galton board, each reading must be its own instance.

```python
from distribution_algebra import Lognormal, Normal, seed

seed(0)
n = 100
normal_average = sum(Normal(mean=5, var=4) for _ in range(n)) / n       # Exact.
skewed_average = sum(Lognormal(mean=5, var=4) for _ in range(n)) / n    # Sampled.

spread_one = Normal(mean=5, var=4).var ** 0.5  # 2, for either kind of reading.
spread_normal = normal_average.var ** 0.5      # 0.2: 10 times smaller, not 100.
spread_skewed = skewed_average.var ** 0.5      # About 0.2 as well.
```

### Merging Poisson streams

Reference: [Poisson point process, Wikipedia](https://en.wikipedia.org/wiki/Poisson_point_process)

Two independent Poisson streams merge into one Poisson stream whose rate is
the sum of the two. The library applies this rule directly: adding two
`Poisson` distributions gives a `Poisson`, so everything below is exact.

```python
import numpy as np

from distribution_algebra import Poisson

line_a = Poisson(lam=2)  # Calls per hour on one line.
line_b = Poisson(lam=3)  # Calls per hour on another.
both = line_a + line_b   # Poisson(lam=5), exact.

rate = both.mean                             # 5 calls per hour.
p_quiet_hour = both.pdf(np.array([0]))[0]    # e^-5 = 0.0067.
```

### Central limit theorem

Reference: [Central Limit Theorem, Wolfram MathWorld](https://mathworld.wolfram.com/CentralLimitTheorem.html)

Adding up many independent random numbers gives something close to a bell
curve, whatever their own shape. The classic demonstration adds 12 uniform
numbers on $[0, 1]$ and subtracts 6, which has mean 0 and variance
$12 \cdot \tfrac{1}{12} = 1$. `Beta(1, 1)`
is the uniform distribution. There is no closed form for a sum of `Beta`
distributions, so the library samples it, and the answers are close to, not
exactly, the standard normal's.

```python
from distribution_algebra import Beta, Normal, seed

seed(0)
total = sum(Beta(alpha=1, beta=1) for _ in range(12)) - 6  # 12 uniforms, centred.

mean = total.mean                # About 0.
var = total.var                  # About 1.
upper = total.quantile(0.975)    # About 1.96 ...
normal_upper = Normal(mean=0, var=1).quantile(0.975)  # ... as for a true Normal.
```

### Brownian motion as the limit of small steps

Reference: [Donsker's theorem, Wikipedia](https://en.wikipedia.org/wiki/Donsker%27s_theorem)

Take $n$ coin-flip steps of size $\pm 1/\sqrt{n}$ in one unit of time. As $n$ grows, the
position at time 1 approaches a standard normal, which is where Brownian motion
sits at time 1. The number of up-steps is a `Binomial`, so with $U$ up-steps the position is
$(2U - n)/\sqrt{n}$. The up-steps variable appears once, so this avoids the
reused-variable limitation (#95). The arithmetic on it is sampled.

```python
from distribution_algebra import Binomial, Normal, seed

seed(0)
n = 10_000
ups = Binomial(n=n, p=0.5)
position = (2 * ups - n) / n**0.5  # n steps of size ±1/√n.

var = position.var                     # About 1.
upper = position.quantile(0.975)       # About 1.96 ...
normal_upper = Normal(mean=0, var=1).quantile(0.975)  # ... as for Brownian motion.
```

## Surprising results

### Fermi estimate

Reference: [Fermi problem, Wikipedia](https://en.wikipedia.org/wiki/Fermi_problem)

Fermi's question "how many piano tuners work in Chicago?" is answered by
multiplying and dividing rough guesses. Describing each guess as a `Lognormal`
turns the single estimate into a range. Products and quotients of independent
`Lognormal` distributions are exactly `Lognormal`, so the result is exact. The
guesses here are illustrative. Note that the mean sits well above the median:
the uncertainties multiply, and so does the long right tail.

```python
from distribution_algebra import Lognormal

people = Lognormal(mean=3e6, var=1e6**2)            # People in Chicago.
piano_share = Lognormal(mean=0.05, var=0.02**2)     # Households with a piano.
tunings_per_tuner = Lognormal(mean=1000, var=250**2)  # Tunings per tuner per year.

# Two people per household, each piano tuned once a year.
tuners = people / 2 * piano_share / tunings_per_tuner  # An exact Lognormal.

typical = tuners.median        # About 68 tuners.
average = tuners.mean          # About 80: pulled up by the long tail.
low, high = tuners.ci(0.9)     # About 27 to 171.
```

### Jensen's inequality

Reference: [Jensen's inequality, Wikipedia](https://en.wikipedia.org/wiki/Jensen%27s_inequality)

For a 60 km trip at an uncertain speed that averages 60 km/h, the average trip
takes longer than an hour, because time is a convex function of speed: slow
days cost more than fast days save. With speed as a `Lognormal`, `60 / speed` is
an exact `Lognormal` too, so both numbers are exact.

```python
from distribution_algebra import Lognormal

speed = Lognormal(mean=60, var=20**2)  # km/h, averaging 60.
hours = 60 / speed                     # An exact Lognormal.

naive_hours = 60 / speed.mean  # 1.0 hour: plugging in the average speed.
mean_hours = hours.mean        # 1.11 hours: the true average trip.
```

### Volatility drag

Reference: [Volatility tax, Wikipedia](https://en.wikipedia.org/wiki/Volatility_tax)

A bet that gains 50% or loses 40% on a coin flip has a positive average return
of 5% per round, yet over many rounds the typical player loses money. After 20
rounds with $K$ wins, wealth is $1.5^K \cdot 0.6^{20 - K}$. Written that way, $K$
appears twice and the library would draw it twice independently (#95), so it
is rewritten as $0.6^{20} \cdot 2.5^K$, where $K$ appears once. The mean is sampled
from a long-tailed distribution, so it is only close to the exact $1.05^{20} \approx 2.65$.

```python
from distribution_algebra import Binomial, seed

seed(0)
rounds = 20
wins = Binomial(n=rounds, p=0.5)
wealth = 0.6**rounds * 2.5**wins  # Same as 1.5**wins * 0.6**(rounds - wins).

average = wealth.mean    # About 2.65 = 1.05**20: the average player gains.
typical = wealth.median  # 0.35 = 0.9**10: the typical player loses 65%.
```

### Base-rate fallacy with uncertain prevalence

Reference: [Base rate fallacy, Wikipedia](https://en.wikipedia.org/wiki/Base_rate_fallacy)

A test that catches 99% of cases and has a 5% false-positive rate sounds
reliable, but when the condition is rare most positives are false. Here the
prevalence itself is uncertain, about 1%, so it is a `Beta`. The chance that a
positive is real is usually written with the prevalence in two places, which
would draw it twice independently (#95). Dividing through gives
$1 / \bigl(1 + c\,(1/p - 1)\bigr)$, with prevalence $p$ and
$c = \text{false-positive rate} / \text{sensitivity}$, where $p$ appears once. The result is sampled.

```python
from distribution_algebra import Beta, seed

seed(0)
prevalence = Beta(alpha=2, beta=198)  # About 1%, give or take.
sensitivity, false_positive_rate = 0.99, 0.05

c = false_positive_rate / sensitivity
p_real = 1 / (1 + c * (1 / prevalence - 1))  # Chance a positive result is real.

average = p_real.mean     # About 0.16: most positives are false.
low, high = p_real.ci()   # About 0.02 to 0.36.
```

### Ratio of Normals is heavy-tailed

Reference: [Ratio distribution, Wikipedia](https://en.wikipedia.org/wiki/Ratio_distribution)

The ratio of two independent standard normals is a Cauchy distribution, which
has no mean at all: its tails are so heavy that a sample average never settles
down. The library has no closed form for it and samples it. Quantiles are
reliable, so they are what we compare with the exact Cauchy values. The sampled
`mean` is meaningless here and changes wildly from seed to seed.

```python
from distribution_algebra import Normal, seed

seed(0)
ratio = Normal(mean=0, var=1) / Normal(mean=0, var=1)  # Two separate instances.

upper_quartile = ratio.quantile(0.75)  # About 1, as for a Cauchy.
upper_tail = ratio.quantile(0.95)      # About 6.3: a Normal would give 1.6.
```

## Coins

### Is this coin fair?

Reference: [Checking whether a coin is fair, Wikipedia](https://en.wikipedia.org/wiki/Checking_whether_a_coin_is_fair)

A coin lands heads 60 times in 100 flips. If it were fair, the number of heads
would be `Binomial(n=100, p=0.5)`, and the two-sided p-value is the chance of a
result at least as far from 50 as this one, in either direction. Both tails are
equal by symmetry, so it is twice the upper tail. The answer is exact.

```python
import numpy as np

from distribution_algebra import Binomial

flips, heads = 100, 60
if_fair = Binomial(n=flips, p=0.5)

p_value = 2 * if_fair.pdf(np.arange(heads, flips + 1)).sum()  # 0.057: not quite 5%.
```

### Estimating a coin's bias

Reference: [Checking whether a coin is fair, Wikipedia](https://en.wikipedia.org/wiki/Checking_whether_a_coin_is_fair)

Starting from a uniform prior on the coin's heads probability, `Beta(1, 1)`,
seeing 60 heads and 40 tails gives the posterior $\mathrm{Beta}(1 + 60,\ 1 + 40)$. The
library does not do the Bayesian update itself, so that step is written by
hand, but the summaries of the posterior, including its credible interval, are
exact.

```python
from distribution_algebra import Beta

heads, tails = 60, 40
bias = Beta(alpha=1 + heads, beta=1 + tails)  # Posterior after a uniform prior.

estimate = bias.mean      # 61/102 = 0.598.
low, high = bias.ci()     # About 0.50 to 0.69: 0.5 is just inside.
```

### Fair coin from a biased coin

Reference: [Fair coin, Wikipedia](https://en.wikipedia.org/wiki/Fair_coin)

Von Neumann's trick: flip the biased coin twice, call heads-tails "heads" and
tails-heads "tails", and start again on two of a kind. The difference of the two
flips, as two separate `Binomial(n=1, p)` instances, is $+1$, $-1$ or $0$, and its
mean is 0, showing the two kept outcomes are equally likely (sampled). The
library has no Geometric distribution yet (#80), so the number of tries is
worked out from the chance a pair is kept, $2p(1-p)$, which is exact:
on average $2 / \bigl(2p(1-p)\bigr)$ flips per fair bit.

```python
import numpy as np

from distribution_algebra import Binomial, seed

seed(0)
p = 0.3  # Heads probability of the biased coin.
first, second = Binomial(n=1, p=p), Binomial(n=1, p=p)
diff = first - second  # +1 heads-tails, -1 tails-heads, 0 start again.

bias_of_output = diff.mean  # About 0: the output coin is fair.
p_keep = Binomial(n=2, p=p).pdf(np.array([1]))[0]  # 2p(1-p) = 0.42, exact.
flips_per_bit = 2 / p_keep  # 4.76 flips per fair bit, on average.
```

## Random walks

### Position after $n$ steps

Reference: [1-Dimensional Random Walk, Wolfram MathWorld](https://mathworld.wolfram.com/1-DimensionalRandomWalk.html)

A walker takes $n$ steps of $+1$ or $-1$ with equal chance. With $U$ steps up,
the position is $U - (n - U)$, which repeats $U$ (#95), so it is written as
$2U - n$. The library has no stopping times yet (#97), so questions such
as "when does the walker first reach +10?" are out of reach; the position at a
fixed time is fine. The arithmetic is sampled.

```python
from distribution_algebra import Binomial, seed

seed(0)
n = 100
ups = Binomial(n=n, p=0.5)
position = 2 * ups - n  # Not ups - (n - ups), which would draw ups twice.

mean = position.mean            # About 0.
var = position.var              # About 100 = n.
low, high = position.ci(0.95)   # About -20 to 20.
```

### $\sqrt{n}$ spread

Reference: [1-Dimensional Random Walk, Wolfram MathWorld](https://mathworld.wolfram.com/1-DimensionalRandomWalk.html)

A random walk's typical distance from the start grows like $\sqrt{n}$, not $n$: four
times as many steps only doubles the spread. The code builds the walk for
several lengths, as in the previous example, and measures its sampled spread.

```python
from distribution_algebra import Binomial, seed

seed(0)
spread = {n: (2 * Binomial(n=n, p=0.5) - n).std for n in (100, 400, 1600)}
# About {100: 10, 400: 20, 1600: 40}: 4x the steps, 2x the spread.
```

### Walk with drift

Reference: [1-Dimensional Random Walk, Wolfram MathWorld](https://mathworld.wolfram.com/1-DimensionalRandomWalk.html)

If each step goes up with probability 0.6, the walk drifts upward by
$2p - 1 = 0.2$ per step, while its spread still grows only like $\sqrt{n}$.
Over 100 steps the drift (20) is about twice the spread
($\sqrt{4np(1-p)} = \sqrt{96} \approx 9.8$), so the walker almost always
ends up ahead. The position is written with $U$ once, as before, and is
sampled.

```python
from distribution_algebra import Binomial, seed

seed(0)
n, p_up = 100, 0.6
position = 2 * Binomial(n=n, p=p_up) - n

mean = position.mean               # About 20 = n * (2p - 1).
var = position.var                 # About 96 = 4 * n * p * (1 - p).
fifth_percentile = position.quantile(0.05)  # About 4: ahead 95% of the time.
```

### Back at the start after $n$ steps

Reference: [1-Dimensional Random Walk, Wolfram MathWorld](https://mathworld.wolfram.com/1-DimensionalRandomWalk.html)

A symmetric walk is back at 0 after $2n$ steps exactly when $n$ of them went
up, so the chance is the $\mathrm{Binomial}(2n, 1/2)$ mass at $n$,
$\binom{2n}{n} / 4^n$. It is exact, and for large $n$ it is close to
$1/\sqrt{\pi n}$, so returns get rarer, but only slowly. This is the
chance of being at the start at that moment; "ever returns" needs stopping
times (#97).

```python
from math import pi

import numpy as np

from distribution_algebra import Binomial

n = 50
ups = Binomial(n=2 * n, p=0.5)

p_back = ups.pdf(np.array([n]))[0]  # 0.0796, exact.
approx = 1 / (pi * n) ** 0.5        # 0.0798.
```

### Drunkard's walk in 2D

Reference: [Random walk, Wikipedia](https://en.wikipedia.org/wiki/Random_walk)

A walker on a grid steps diagonally, one unit left or right and one unit up or
down at random, so the east-west and north-south positions are two independent
1D walks. The squared distance from the start is $D^2 = x^2 + y^2$, written `x * x + y * y`. Here `x * x`
is a variable multiplied by itself, which the library does treat as `x ** 2`
(only reuse inside a longer formula is a problem, #95). The mean squared
distance is $E[D^2] = 2n$, so the typical distance grows like $\sqrt{2n}$. The result is sampled.

```python
from distribution_algebra import Binomial, seed

seed(0)
n = 100
x = 2 * Binomial(n=n, p=0.5) - n  # East-west position.
y = 2 * Binomial(n=n, p=0.5) - n  # North-south position.
squared_distance = x * x + y * y

mean_squared = squared_distance.mean  # About 200 = 2n.
rms_distance = mean_squared**0.5      # About 14 = √(2n).
```

## Numerical precision

### Catastrophic cancellation

Reference: [Algorithms for calculating variance, Wikipedia](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance)

The textbook variance formula $E[X^2] - E[X]^2$ subtracts two huge, nearly equal
numbers when the mean is large and the spread small, and the floating-point
rounding swamps the answer. For a sample around one billion with variance 1 it
even comes out negative. The library's `var` on a sample uses numpy's two-pass
formula, which is accurate, and a named distribution's `var` is exact, with no
sampling at all.

```python
from distribution_algebra import Normal, seed

seed(0)
reading = Normal(mean=1e9, var=1)
sample = reading.to_vectorized()

naive_var = (sample * sample).mean - sample.mean**2  # Wrong: about -256.
library_var = sample.var                             # About 1.
exact_var = reading.var                              # 1, exact.
```

### Sampling error vs the exact answer

Reference: [Monte Carlo integration, Wikipedia](https://en.wikipedia.org/wiki/Monte_Carlo_integration)

When there is no closed form, the library answers from a random sample, and a
sampled answer is off by about $\sigma/\sqrt{N}$ for a sample of size $N$. A named
distribution's summaries are exact, so we can measure that error directly:
repeat the sampled mean many times and see how far it typically lands from the
exact mean. It shrinks 10 times for every 100 times more samples. The library's
default sample size is 100,000.

```python
import numpy as np

from distribution_algebra import Lognormal, seed

seed(0)
skewed = Lognormal(mean=1, var=1)  # Spread σ = 1.
exact = skewed.mean                # 1, exact.

typical_error = {
    n: np.sqrt(np.mean([(skewed.to_vectorized(size=n).mean - exact) ** 2 for _ in range(200)]))
    for n in (100, 10_000)
}  # About {100: 0.1, 10_000: 0.01}: σ/√n.
```
