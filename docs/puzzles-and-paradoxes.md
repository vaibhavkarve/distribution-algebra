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

Theory: [Conditional probability and independence](mathematical-theory.md#conditional-probability-and-independence), [Total probability and Bayes' theorem](mathematical-theory.md#total-probability-and-bayes-theorem).

The library has no notion of doors or of a host who knows where the car is, so
the one step of reasoning that makes the puzzle work is done by hand: the host
always opens an empty door, so switching wins exactly when your first pick was
wrong. With that, "your first pick is right" is a `Binomial(n=1, p=1/3)` and
"switching wins" is one minus it. The answer is a sampled estimate of the exact
$2/3$, so it moves slightly with the seed.

```python
from distribution_algebra import Binomial, seed

seed(0)

# The game: a car hides behind one of 3 doors. You pick a door, the host (who
# knows where the car is) opens one of the other two to show it's empty, and
# you may switch to the last closed door.

# Your first pick is right with probability 1/3: 1 if it hides the car, else 0.
first_pick_right = Binomial(n=1, p=1 / 3)

# The host never reveals the car, so if your first pick was wrong, the car is
# behind the one door left and switching wins. Switching wins exactly when
# your first pick was wrong: 1 - first_pick_right.
switch_wins = 1 - first_pick_right

# The mean of a 0/1 variable is the probability that it is 1.
p_stay = first_pick_right.mean  # 1/3, exact.
p_switch = switch_wins.mean     # About 0.667, sampled: switching doubles your chances.
```

### de Méré's dice bets

Reference: [de Méré's Problem, Wolfram MathWorld](https://mathworld.wolfram.com/deMeresProblem.html)

Theory: [Probability space and events](mathematical-theory.md#probability-space-and-events), [Independent random variables](mathematical-theory.md#independent-random-variables).

The Chevalier de Méré won money betting on at least one six in 4 rolls of a die
and lost it betting on at least one double six in 24 rolls of two dice, though
he reasoned the two bets were equal. Each bet counts successes over independent
rolls, so each is a `Binomial`, and "at least one" is the sum of its
probability mass from 1 upward. Both answers are exact, with no sampling.

```python
import numpy as np

from distribution_algebra import Binomial

# Bet 1: at least one six in 4 rolls of one die. Each roll is a six with
# probability 1/6, so the number of sixes in 4 rolls is a Binomial.
sixes = Binomial(n=4, p=1 / 6)

# Bet 2: at least one double six in 24 rolls of two dice. A double six has
# probability 1/36 per roll.
double_sixes = Binomial(n=24, p=1 / 36)

# "At least one" is the total probability of 1, 2, ... successes: add up the
# probability mass over those counts. Both answers are exact.
p_first_bet = sixes.pdf(np.arange(1, 5)).sum()           # 0.5177: a winning bet.
p_second_bet = double_sixes.pdf(np.arange(1, 25)).sum()  # 0.4914: a losing bet.

# De Méré reasoned that 4 * 1/6 = 24 * 1/36 = 2/3, so the bets were equal. That
# is the expected number of successes, not the chance of at least one.
```

### Problem of points

Reference: [Problem of points, Wikipedia](https://en.wikipedia.org/wiki/Problem_of_points)

Theory: [Probability mass function](mathematical-theory.md#probability-mass-function).

Two players stop a fair game early, when the first needs 2 more wins and the
second needs 3. Fermat's trick is to imagine the game played out for the
4 rounds that would settle it for certain. The first player takes the match if
they win at least 2 of those 4 rounds, so their share of the stakes is the
upper tail of a `Binomial(n=4, p=0.5)`. The answer, $11/16$, is exact.

```python
import numpy as np

from distribution_algebra import Binomial

# A fair game is stopped early. Player A needs 2 more wins, player B needs 3.
needs_a, needs_b = 2, 3

# Fermat's trick: imagine playing on for needs_a + needs_b - 1 = 4 more rounds.
# That is always enough to decide the match, and playing extra rounds after
# it is decided doesn't change who won.
rounds_left = needs_a + needs_b - 1

# Over those 4 imagined rounds, A's number of wins is a Binomial.
wins_a = Binomial(n=rounds_left, p=0.5)

# A takes the match if they win at least 2 of the 4 rounds. A fair split of the
# stakes gives each player their chance of winning. Both answers are exact.
share_a = wins_a.pdf(np.arange(needs_a, rounds_left + 1)).sum()  # 11/16 = 0.6875.
share_b = 1 - share_a                                            # 5/16 = 0.3125.
```

### Birthday problem

Reference: [Birthday Problem, Wolfram MathWorld](https://mathworld.wolfram.com/BirthdayProblem.html)

Theory: [Axioms and first consequences](mathematical-theory.md#axioms-and-first-consequences).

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

# There are comb(23, 2) = 253 pairs of people, and each pair shares a birthday
# with probability 1/365. Many unlikely events, each rare: the number of
# matching pairs is close to a Poisson with mean 253/365.
matching_pairs = Poisson(lam=comb(people, 2) / 365)

# Nobody shares a birthday when there are zero matching pairs.
p_no_match = matching_pairs.pdf(np.array([0]))[0]  # 0.4999, approximate.
p_match = 1 - p_no_match                           # 0.5001: better than even.

# For comparison, the exact answer: the chance that all 23 birthdays differ is
# 365/365 * 364/365 * ... * 343/365.
p_match_exact = 1 - prod((365 - i) / 365 for i in range(people))  # 0.5073.
```

### Two-child paradox

Reference: [Boy or girl paradox, Wikipedia](https://en.wikipedia.org/wiki/Boy_or_girl_paradox)

Theory: [Conditional probability and independence](mathematical-theory.md#conditional-probability-and-independence).

The answer depends on how you learned there is a boy. Model the two children as
two coin flips, 1 for a boy. `given` conditions on what you learned. If you only
know the family has at least one boy, both are boys with probability $1/3$. If you
know the older child is a boy, the younger is a boy with probability $1/2$. Both
answers are exact: each variable takes finitely many values, so every combination
is listed with its probability.

```python
from distribution_algebra import Binomial, P

# A family has two children, each a boy (1) or a girl (0) with equal chance.
older = Binomial(n=1, p=0.5)
younger = Binomial(n=1, p=0.5)
boys = older + younger  # The number of boys.

# Reading 1: you learn the family has at least one boy. That rules out "no
# boys", leaving three equally likely families: BB, BG and GB.
p_two_given_at_least_one = P(boys >= 2, given=boys >= 1)  # 1/3, not 1/2.

# Reading 2: you learn the older child is a boy. Now only the younger child is
# unknown, and it is a fair coin.
p_two_given_older_is_boy = P(younger >= 1, given=older >= 1)  # 1/2.
```

### Boy born on a Tuesday

Reference: [Boy or girl paradox, Wikipedia](https://en.wikipedia.org/wiki/Boy_or_girl_paradox)

Adding a seemingly irrelevant detail changes the two-child answer: "at least one
child is a boy born on a Tuesday" makes the chance of two boys $13/27$, close to
$1/2$ rather than $1/3$. A Tuesday-born boy is rarer than a boy, so learning that one
exists leaves less room for "one boy, one girl". Each child is one of 14 equally
likely kinds: a boy or girl, born on one of seven days. Number the kinds so that
`0` is "boy born on a Tuesday", `1` to `6` are boys born on other days, and `7`
to `13` are girls. The smaller of the two numbers is `0` when at least one child is
a Tuesday boy, and the larger is at most `6` when both are boys. The answer is
exact.

```python
from distribution_algebra import Categorical, P, maximum, minimum

# Each child is one of 14 equally likely kinds:
#   0       a boy born on a Tuesday,
#   1 to 6  a boy born on any other day,
#   7 to 13 a girl, born on any day.
first = Categorical({kind: 1 / 14 for kind in range(14)})
second = Categorical({kind: 1 / 14 for kind in range(14)})

# You learn that at least one child is a boy born on a Tuesday: the smaller
# kind is 0. Both are boys when the larger kind is at most 6.
at_least_one_tuesday_boy = minimum(first, second) <= 0
both_boys = maximum(first, second) <= 6

p_both_boys = P(both_boys, given=at_least_one_tuesday_boy)  # 13/27, not 1/3.
```

### Buffon's needle

Reference: [Buffon's Needle Problem, Wolfram MathWorld](https://mathworld.wolfram.com/BuffonsNeedleProblem.html)

Theory: [Independent random variables](mathematical-theory.md#independent-random-variables), [Probability density function](mathematical-theory.md#probability-density-function).

Drop a needle of length 1 on a floor ruled with lines 1 apart. Where it lands is
two independent `Uniform` variables: the distance from the needle's center to
the nearest line, and the angle between the needle and the lines. The needle
crosses a line when that distance is at most half the needle's reach across the
lines, $\tfrac{1}{2}\sin\theta$, so `P` and `sin` give the probability of a
crossing, $2/\pi$. Turned around, counting crossings estimates $\pi$. The
answer is a sampled estimate, so it moves slightly with the seed.

```python
from math import pi

from distribution_algebra import P, Uniform, seed, sin

seed(0)

# The setup: a needle of length 1 falls on a floor with parallel lines 1 apart.
# The distance from its center to the nearest line is anywhere from 0 to 1/2,
# and the angle between the needle and the lines anywhere from 0 to pi/2.
distance = Uniform(low=0, high=0.5)
angle = Uniform(low=0, high=pi / 2)

# Each half of the needle reaches sin(angle) / 2 across the lines, so the
# needle crosses a line when its center is at most that far from one.
p_cross = P(distance <= sin(angle) / 2)  # About 0.637, sampled: exactly 2 / pi.

# Count crossings to estimate pi: Buffon's way of measuring pi with needles.
pi_estimate = 2 / p_cross  # About 3.14.
```

### Broken stick

Reference: [Random Triangles, Random (Kyle Siegrist)](https://randomservices.org/random/buffon/Triangles.html)

Theory: [Independent random variables](mathematical-theory.md#independent-random-variables), [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

Break a stick of length 1 at two points chosen independently and uniformly
along it. The three pieces form a triangle with probability $1/4$, and the
longest piece is $11/18$ of the stick on average, far more than a third.
`minimum` and `maximum` of the two break points mark where the pieces start and
end, and every piece reuses those same two breaks. The answers are sampled
estimates, so they move slightly with the seed.

```python
from distribution_algebra import P, Uniform, maximum, minimum, seed

seed(0)

# The setup: break a stick of length 1 at two independent, uniform points.
first = Uniform(low=0, high=1)
second = Uniform(low=0, high=1)

# The pieces run from 0 to the lower break, between the two breaks, and from
# the upper break to 1. All three are built from the same two breaks.
low, high = minimum(first, second), maximum(first, second)
left, middle, right = low, high - low, 1 - high

# Three lengths that add up to 1 form a triangle when the longest is under 1/2.
longest = maximum(left, middle, right)
p_triangle = P(longest < 0.5)  # About 0.25, sampled: exactly 1/4.

# The longest piece is much more than a third of the stick.
mean_longest = longest.mean  # About 0.611, sampled: exactly 11/18.
```

### Distance between two random points

Reference: [Line Line Picking, Wolfram MathWorld](https://mathworld.wolfram.com/LineLinePicking.html)

Theory: [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

Pick two points at random on a stick of length 1. How far apart are they on
average? Each point sits at $1/2$ on average, but the gap between them is not
$1/2$: it is $1/3$. The gap is `abs` of the difference of two independent
`Uniform` variables, which is sampled, so the answers are close to the exact
$1/3$ and $1 - 1/\sqrt{2}$, not equal to them. Most gaps are short: half of
them are under $0.29$.

```python
from distribution_algebra import Uniform, seed

seed(0)

# Two points, each anywhere on a stick of length 1. Separate instances, because
# the points are picked independently.
first = Uniform(low=0, high=1)
second = Uniform(low=0, high=1)

# The distance between them ignores which one is on the left.
gap = abs(first - second)  # Sampled.

mean = gap.mean      # About 0.333: exactly 1/3.
median = gap.median  # About 0.293: exactly 1 - 1/sqrt(2).
```

### Lighthouse problem

Reference: [Radioactive lighthouse problem, Ohio State Physics 8820](https://furnstahl.github.io/Physics-8820/notebooks/Basics/radioactive_lighthouse_exercise.html)

Theory: [When the theorems do not apply](mathematical-theory.md#when-the-theorems-do-not-apply), [Law of large numbers](mathematical-theory.md#law-of-large-numbers).

A lighthouse stands 1 km off a straight coast and sends out flashes in random
directions. Where a flash hits the coast is $\tan\theta$ km from the point
nearest the lighthouse, for an angle $\theta$ spread evenly over
$(-\pi/2, \pi/2)$, and that position is exactly a Cauchy variable. To find the
lighthouse, averaging the positions of many flashes is no help: the average of
any number of flashes is as spread out as a single one. The quantiles show it,
since a Cauchy has no mean. (The median of many flashes does home in on the
lighthouse.) The first answer is a sampled estimate, so it moves slightly with
the seed.

```python
from math import pi

from distribution_algebra import Cauchy, P, Uniform, cos, seed, sin

seed(0)

# The lighthouse is 3 km along the coast and 1 km out to sea. A flash leaves at
# an angle anywhere between -pi/2 and pi/2 from the line to the nearest point
# of the coast, and lands tan(angle) km along the coast from that point.
angle = Uniform(low=-pi / 2, high=pi / 2)
flash = 3 + sin(angle) / cos(angle)  # Sampled.

# How often a flash lands within 1 km of the point nearest the lighthouse.
p_near = P(flash > 2) - P(flash > 4)  # About 0.5, sampled.

# That position is exactly Cauchy(3, 1), which gives the same answer exactly.
position = Cauchy(loc=3, scale=1)
p_near_exact = P(position > 2) - P(position > 4)  # Exactly 0.5.

# Average the positions of 50 independent flashes: still exactly Cauchy(3, 1),
# so the average is no closer to the lighthouse than a single flash.
average = sum(Cauchy(loc=3, scale=1) for _ in range(50)) / 50
p_average_near = P(average > 2) - P(average > 4)  # Exactly 0.5 again.
```

### Coupon collector's problem

Reference: [Coupon collector's problem, Wikipedia](https://en.wikipedia.org/wiki/Coupon_collector%27s_problem)

Theory: [Mean](mathematical-theory.md#mean), [Expectation of a function and linearity](mathematical-theory.md#expectation-of-a-function-and-linearity).

How many rolls of a fair die does it take to see every face? Split the wait
into stages: with $k$ faces seen, the rolls wasted on old faces before a new
one are `Geometric((6 - k) / 6)`. The stages have different success
probabilities, so their sum is sampled, but the mean of a sum is the sum of
the means, so the average, $6 \left(1 + \tfrac12 + \dots + \tfrac16\right) = 14.7$
rolls, is exact. The chance of needing more than 18 rolls is sampled.

```python
from distribution_algebra import Geometric, P, seed

seed(0)

# Roll a fair die until every face has shown up. With k faces already seen,
# each roll shows a new face with probability (6 - k) / 6. The rolls wasted on
# faces already seen, before the next new one, are Geometric((6 - k) / 6).
faces = 6
wasted = [Geometric(p=(faces - k) / faces) for k in range(faces)]

# Every face costs one successful roll, plus the rolls wasted before it.
# The Geometrics have different success probabilities, so their sum has no
# closed form and is sampled.
rolls = faces + sum(wasted)

# A mean of a sum is the sum of the means, so the average is exact:
# 6 * (1 + 1/2 + ... + 1/6) = 14.7 rolls.
average = faces + sum(w.mean for w in wasted)

# The last face is the slow one: once 5 faces are in, it alone takes 6 rolls
# on average, 40% of the total.
last_face = 1 + wasted[-1].mean  # 6.0, exact.

# The spread is wide: about 1 time in 5 it takes more than 18 rolls.
p_more_than_18 = P(rolls > 18)  # About 0.22, sampled.
```

## Sums and limits

### Central limit theorem

Reference: [Central Limit Theorem, Wolfram MathWorld](https://mathworld.wolfram.com/CentralLimitTheorem.html)

Theory: [Central limit theorem](mathematical-theory.md#central-limit-theorem), [Normal approximation](mathematical-theory.md#normal-approximation).

Adding up many independent random numbers gives something close to a bell
curve, whatever their own shape. The classic demonstration adds 12 uniform
numbers on $[0, 1]$ and subtracts 6, which has mean 0 and variance
$12 \cdot \tfrac{1}{12} = 1$. Independent `Uniform` distributions of the same
width add up to an exact `IrwinHall`, so the answers are exact and close to,
not equal to, the standard normal's. `normal_approx` gives the Normal with the
same mean and variance, and `ks_distance` the largest gap between the two
cumulative distributions.

```python
from distribution_algebra import Uniform, ks_distance, normal_approx

# Uniform(0, 1) is flat, nothing like a bell curve. It has mean 1/2 and
# variance 1/12.
# Add 12 independent ones (a separate instance each) and subtract 6. The result
# has mean 12 * 1/2 - 6 = 0 and variance 12 * 1/12 = 1.
total = sum(Uniform(low=0, high=1) for _ in range(12)) - 6  # Exactly IrwinHall.

mean = total.mean  # About 0.
var = total.var    # About 1.

# The CLT says the shape is close to a standard Normal too, not just the mean
# and variance. Compare a tail quantile: 97.5% of a standard Normal lies below 1.96.
approx = normal_approx(total)           # The Normal(mean=0, var=1).
upper = total.quantile(0.975)           # 1.953 ...
normal_upper = approx.quantile(0.975)   # ... against 1.960 for a true Normal.

# No probability P(total <= t) is off by more than this.
gap = ks_distance(total, approx)        # About 0.0023.
```

### Brownian motion as the limit of small steps

Reference: [Donsker's theorem, Wikipedia](https://en.wikipedia.org/wiki/Donsker%27s_theorem)

Theory: [Modes of convergence](mathematical-theory.md#modes-of-convergence), [Central limit theorem](mathematical-theory.md#central-limit-theorem).

Take $n$ coin-flip steps of size $\pm 1/\sqrt{n}$ in one unit of time. As $n$ grows, the
position at time 1 approaches a standard normal, which is where Brownian motion
sits at time 1. The number of up-steps is a `Binomial`, so with $U$ up-steps the position is
$(2U - n)/\sqrt{n}$. The arithmetic on it is sampled.

```python
from distribution_algebra import Binomial, Normal, seed

seed(0)

# Split one unit of time into n tiny steps. Each step moves up or down by
# 1/sqrt(n) with equal chance, so each step has variance 1/n and the n steps
# together have variance 1.
n = 10_000

# Only the number of up-steps matters for where the walker ends up.
ups = Binomial(n=n, p=0.5)

# Position = (ups - downs) / sqrt(n) = (2 * ups - n) / sqrt(n).
position = (2 * ups - n) / n**0.5  # Sampled.

# Brownian motion at time 1 is a standard Normal. As n grows, the walk's
# position matches it, in variance and in shape.
var = position.var                                    # About 1.
upper = position.quantile(0.975)                      # About 1.96 ...
normal_upper = Normal(mean=0, var=1).quantile(0.975)  # ... as for Brownian motion.
```

### Why sample variance divides by $n - 1$

Reference: [Bessel's correction, Wikipedia](https://en.wikipedia.org/wiki/Bessel%27s_correction)

Theory: [Variance and standard deviation](mathematical-theory.md#variance-and-standard-deviation), [Mean](mathematical-theory.md#mean).

The sample variance of $n$ measurements is the sum of squared deviations from
their average, divided by $n - 1$ rather than $n$. The average is computed from
the same measurements, so it sits closer to them than the true mean does, and
dividing by $n$ comes out too small on average. Because every use of a variable
in one expression shares its draws, the library computes the deviations
correctly: each measurement appears both in its own deviation and in the
average. The sum of squared deviations, divided by the true variance, is a
`ChiSquared` with $n - 1$ degrees of freedom, so its percentiles are exact to
compare against. The averages below are sampled.

```python
from distribution_algebra import ChiSquared, Normal, seed

seed(0)

# Five measurements, each Normal with true variance 9 (a separate instance each).
n = 5
measurements = [Normal(mean=0, var=9) for _ in range(n)]
average = sum(measurements) / n

# Sum of squared deviations from the sample average. Each measurement is used
# twice (in its own deviation and in the average) and shares its draws.
squares = sum((x - average) ** 2 for x in measurements)

divided_by_n = (squares / n).mean  # 7.2: too small, by a factor (n - 1) / n.
divided_by_n_minus_1 = (squares / (n - 1)).mean  # 9: right on average.

# Divided by the true variance, the sum of squares is ChiSquared(n - 1), which
# has exact percentiles: one degree of freedom is used up by the average.
upper = (squares / 9).quantile(0.95)
chi_squared_upper = ChiSquared(df=n - 1).quantile(0.95)  # 9.49.
```

## Surprising results

### Fermi estimate

Reference: [Fermi problem, Wikipedia](https://en.wikipedia.org/wiki/Fermi_problem)

Theory: [Median and mode](mathematical-theory.md#median-and-mode), [Quantile function](mathematical-theory.md#quantile-function).

Fermi's question "how many piano tuners work in Chicago?" is answered by
multiplying and dividing rough guesses. Describing each guess as a `Lognormal`
turns the single estimate into a range. Products and quotients of independent
`Lognormal` distributions are exactly `Lognormal`, so the result is exact. The
guesses here are illustrative. Note that the mean sits well above the median:
the uncertainties multiply, and so does the long right tail.

```python
from distribution_algebra import Lognormal

# Fermi's question: how many piano tuners work in Chicago? Each rough guess
# becomes a Lognormal: positive, with a typical value and a spread.
people = Lognormal(mean=3e6, var=1e6**2)              # People in Chicago.
piano_share = Lognormal(mean=0.05, var=0.02**2)       # Households with a piano.
tunings_per_tuner = Lognormal(mean=1000, var=250**2)  # Per tuner per year.

# Pianos = people / 2 (two people per household) * piano share. Each piano is
# tuned once a year, so tuners needed = pianos / tunings per tuner. Products and
# quotients of Lognormals are Lognormal, so the answer is exact.
tuners = people / 2 * piano_share / tunings_per_tuner

# The answer is a range, not one number.
typical = tuners.median     # About 68 tuners.
average = tuners.mean       # About 80: the long right tail pulls the mean up.
low, high = tuners.ci(0.9)  # About 27 to 171: a 90% range.
```

### Jensen's inequality

Reference: [Jensen's inequality, Wikipedia](https://en.wikipedia.org/wiki/Jensen%27s_inequality)

Theory: [Expectation of a function and linearity](mathematical-theory.md#expectation-of-a-function-and-linearity).

For a 60 km trip at an uncertain speed that averages 60 km/h, the average trip
takes longer than an hour, because time is a convex function of speed
($\text{time} \propto 1/\text{speed}$): slow
days cost more than fast days save. This holds whatever the distribution of the
speed, as long as it varies at all and stays positive. Below, the speed is
first a skewed `Lognormal` and then a symmetric `Beta4` between 30 and 90 km/h,
both averaging 60 km/h. For the `Lognormal`, `60 / speed` is an exact
`Lognormal` too, so its mean is exact. For the `Beta4` there is no closed form,
so the library samples. Either way the average trip is longer than an hour.

```python
from distribution_algebra import Beta4, Lognormal, seed

seed(0)

# A 60 km trip. The speed varies from day to day but averages 60 km/h.
# Two different speed distributions with the same average:
skewed_speed = Lognormal(mean=60, var=20**2)                    # Long right tail.
bounded_speed = Beta4(alpha=2, beta=2, minimum=30, maximum=90)  # Symmetric.

# The tempting answer: plug the average speed into time = distance / speed.
naive_hours = 60 / skewed_speed.mean  # 1.0 hour.

# The right answer: average the trip time over all days. A slow day adds more
# time than a fast day saves, so the average trip takes longer than an hour.
# 60 / Lognormal is again a Lognormal, so the first answer is exact.
skewed_hours = (60 / skewed_speed).mean    # 1.11 hours, exact.
bounded_hours = (60 / bounded_speed).mean  # About 1.06 hours, sampled.
```

### Inspection paradox

Reference: [Inspection paradox, Wikipedia](https://en.wikipedia.org/wiki/Inspection_paradox)

Theory: [Mean](mathematical-theory.md#mean).

Buses arrive at random, on average every 10 minutes. A rider who turns up at a
random time waits 10 minutes on average, not 5, and the gap between the bus
before and the bus after is 20 minutes on average, not 10. Long gaps cover more
of the clock, so a random moment is more likely to fall in one: a gap twice as
long is twice as likely to be the one you land in. That makes the mean of the
gap you land in $E[G^2] / E[G] = E[G] + \mathrm{Var}(G) / E[G]$, which the
library computes exactly from a distribution's mean and variance. The gaps of
a Poisson process are `Exponential`. The effect holds for any gaps that vary at
all: below, more regular `Gamma` gaps with the same 10-minute mean shrink it
but don't remove it. Only perfectly evenly spaced buses give the naive answer.

```python
from distribution_algebra import Exponential, Gamma

# Buses arrive at random times, 6 per hour on average: the gaps between them
# are Exponential with rate 0.1 per minute, so the mean gap is 10 minutes.
gap = Exponential(rate=0.1)

# A gap of length g contains a random moment with chance proportional to g, so
# the gap you land in has mean E[G^2] / E[G]. E[G^2] = Var(G) + E[G]^2 is exact.
landed_gap = (gap.var + gap.mean**2) / gap.mean  # 20 minutes, not 10.

# You arrive at a uniform point in that gap, so on average halfway through it.
wait = landed_gap / 2  # 10 minutes, not 5: a whole mean gap.

# Memorylessness explains the 10: however long ago the last bus left, the wait
# for the next one is still Exponential(0.1), with mean 10 minutes.
memoryless_wait = gap.mean  # 10 minutes.

# More regular buses: Gamma gaps with the same 10-minute mean, less spread.
regular_gap = Gamma(shape=4, scale=2.5)
regular_landed_gap = (regular_gap.var + regular_gap.mean**2) / regular_gap.mean
regular_wait = regular_landed_gap / 2  # 6.25 minutes: still more than 5.
```

### Memorylessness

Reference: [Memorylessness, Wikipedia](https://en.wikipedia.org/wiki/Memorylessness)

Theory: [Survival function](mathematical-theory.md#survival-function), [Conditional probability and independence](mathematical-theory.md#conditional-probability-and-independence).

You have already waited 15 minutes for a bus that comes on average every 10.
Surely it is due any moment? Not if the arrivals are random: the remaining wait
is exactly as long as if you had just arrived. `truncate` conditions the
`Exponential` wait on being at least 15 minutes, and what is left over has the
same mean, the same variance and the same chance of lasting another 10 minutes
as a fresh wait. All of the answers are exact.

```python
from distribution_algebra import Exponential, truncate

# Random arrivals, 6 per hour on average: the wait is Exponential with rate 0.1
# per minute, so 10 minutes on average.
wait = Exponential(rate=0.1)

# You have already waited 15 minutes: condition the wait on being at least 15.
still_waiting = truncate(wait, low=15)

# What is left of the wait after those 15 minutes.
remaining_mean = still_waiting.mean - 15  # 10 minutes, as if you just arrived.
remaining_var = still_waiting.var  # 100, the same spread as a fresh wait.

# The chance of waiting more than 10 more minutes is the same either way.
p_long_after_15 = 1 - still_waiting.cdf(25)  # e^-1, about 0.37.
p_long_fresh = 1 - wait.cdf(10)  # Also e^-1.
```

### Volatility drag

Reference: [Volatility tax, Wikipedia](https://en.wikipedia.org/wiki/Volatility_tax)

Theory: [Mean](mathematical-theory.md#mean), [Median and mode](mathematical-theory.md#median-and-mode).

A bet that gains 50% or loses 40% on a coin flip has an arithmetic mean return
of $+5\%$ per round, but wealth compounds, so what matters over many rounds is
the geometric mean growth factor, $\sqrt{1.5 \times 0.6} \approx 0.949$, a loss of
about $5.1\%$ per round. The gap is the volatility drag, roughly $\sigma^2/2$: the
return's standard deviation is $\sigma = 0.45$, and
$0.05 - 0.45^2/2 \approx -0.051$. It shows up as a gap between the mean and the
median of wealth. The mean grows at the arithmetic rate, carried by a few lucky
players. The median player wins half the rounds and shrinks at the geometric
rate. After 20 rounds with $K$ wins, wealth is $1.5^K \cdot 0.6^{20 - K}$. Both
factors use the same $K$, so each player's wins and losses add up to 20. The
mean is sampled from a long-tailed distribution, so it is only close to the
exact $1.05^{20} \approx 2.65$.

```python
from distribution_algebra import Binomial, seed

seed(0)

# The game: start with $1. Each round, flip a fair coin. Heads multiplies your
# wealth by 1.5 (+50%), tails by 0.6 (-40%). Play 20 rounds.
rounds = 20

# All that matters at the end is how many rounds you won, not their order, so
# the number of wins is a Binomial. This is exact.
wins = Binomial(n=rounds, p=0.5)

# Each win multiplies wealth by 1.5 and each of the other rounds by 0.6. Both
# factors use the same `wins`, so a player's wins and losses add up to 20.
wealth = 1.5**wins * 0.6 ** (rounds - wins)  # Sampled: one value per player.

# Across many players, the average wealth grows by the average return each
# round, 1.05 (+5%), so after 20 rounds it is 1.05**20.
average = wealth.mean    # About 2.65: the average player more than doubles.

# The median player wins exactly 10 of 20 rounds, so their wealth is
# 1.5**10 * 0.6**10 = (1.5 * 0.6)**10 = 0.9**10.
typical = wealth.median  # 0.35: the typical player loses 65%.

# Convert both to an equivalent steady per-round rate, r, where
# (1 + r)**20 equals the final wealth.
average_rate = average ** (1 / rounds) - 1  # About +0.05: the arithmetic mean return.
typical_rate = typical ** (1 / rounds) - 1  # -0.051: the geometric mean return.

# The gap between the two rates, about 0.10, is the volatility drag, close to
# sigma**2 / 2 = 0.45**2 / 2. A positive average return and a shrinking
# typical fortune are both true at once: a few lucky players with many wins
# hold most of the money and pull the mean up.
```

### Base-rate fallacy with uncertain prevalence

Reference: [Base rate fallacy, Wikipedia](https://en.wikipedia.org/wiki/Base_rate_fallacy)

Theory: [Total probability and Bayes' theorem](mathematical-theory.md#total-probability-and-bayes-theorem).

A test that catches 99% of cases and has a 5% false-positive rate sounds
reliable, but when the condition is rare most positives are false. Here the
prevalence itself is uncertain, about 1%, so it is a `Beta`. Bayes' rule uses
the prevalence in three places, and all three are the same uncertain value. The
result is sampled.

```python
from distribution_algebra import Beta, seed

seed(0)

# A test for a rare condition. The prevalence p (the share of people who have
# it) is only roughly known, about 1%, so it is a Beta distribution.
prevalence = Beta(alpha=2, beta=198)

# The test catches 99% of real cases, and wrongly flags 5% of healthy people.
sensitivity, false_positive_rate = 0.99, 0.05

# Bayes' rule: P(real | positive) = true positives / all positives. True
# positives are the sick who test positive, false positives the healthy who do.
true_positives = sensitivity * prevalence
false_positives = false_positive_rate * (1 - prevalence)
p_real = true_positives / (true_positives + false_positives)  # Sampled.

# A 99%-sensitive test, yet a positive result is usually a false alarm, and
# the uncertainty about prevalence makes the answer itself uncertain.
average = p_real.mean    # About 0.16.
low, high = p_real.ci()  # About 0.02 to 0.36: a 95% range.
```

### Positive test for a rare condition

Reference: [Base rate fallacy, Wikipedia](https://en.wikipedia.org/wiki/Base_rate_fallacy)

One person in a hundred has a condition. The test catches 90% of cases and also
flags 5% of healthy people. The test result depends on whether the person is
sick, so the two variables are not independent, and `P(..., given=...)` asks
how likely the condition is after a positive test. Each variable takes two values,
so the answer is exact: far below the 90% that the test's accuracy suggests.

```python
from distribution_algebra import Binomial, P

# One person in a hundred is sick (1) rather than healthy (0).
sick = Binomial(n=1, p=0.01)

# The test result is positive (1) with probability 0.9 for a sick person and
# 0.05 for a healthy one. Each person's result is built from the matching coin.
catches = Binomial(n=1, p=0.90)
false_alarm = Binomial(n=1, p=0.05)
positive = sick * catches + (1 - sick) * false_alarm

# Out of everyone who tests positive, the sick are a small minority: 0.009 of all
# people are true positives, against 0.0495 false positives.
p_sick_given_positive = P(sick >= 1, given=positive >= 1)  # 0.154, not 0.9.
```

### Regression to the mean

Reference: [Regression toward the mean, Wikipedia](https://en.wikipedia.org/wiki/Regression_toward_the_mean)

A test score is skill plus luck. Someone who scores far above average was probably
both skilled and lucky, so they will score lower on a retest. Skill and score are
both Normal and share the skill's draw, so seeing a score updates the skill exactly:
a score of 130 means a skill of about 121, and the retest averages the same 121, not 130.

```python
from distribution_algebra import Normal, given

# Skill is Normal with mean 100 and standard deviation 15. A test measures
# skill plus luck, which is Normal with standard deviation 10.
skill = Normal(mean=100, var=225)
score = skill + Normal(mean=0, var=100)  # Shares the draw of `skill`.

# Someone scores 130. Their skill is less than that: it is the observed score,
# pulled back toward the average of 100 by the amount of luck in the test.
skill_after_130 = given(skill, score == 130)  # Normal(mean=120.77, var=69.23).

# On a retest their luck is new, so the retest score has the same mean as their
# skill: about 121, not 130.
retest = skill_after_130 + Normal(mean=0, var=100)
expected_retest = retest.mean  # 120.77.
```

### Berkson's paradox

Reference: [Berkson's paradox, Wikipedia](https://en.wikipedia.org/wiki/Berkson%27s_paradox)

Two traits that are independent in the whole population look negatively
related among those selected for having a high total, such as people admitted
for a good combined score. Given that the sum is large, a low value of one trait
means the other must be high. With standard Normal traits and selection on a
positive sum, the correlation is exactly $-1/(\pi - 1) \approx -0.47$. The conditioned
variables are samples whose entries line up, so `correlation` reads
their joint behavior.

```python
from distribution_algebra import Normal, correlation, given, seed

seed(0)

# Two independent traits, each standard Normal, with correlation exactly zero.
talent = Normal(mean=0, var=1)
looks = Normal(mean=0, var=1)
before = correlation(talent, looks)  # 0.

# Keep only those whose combined score is above zero. Conditioning both traits
# together keeps each person's two values side by side.
admitted_talent, admitted_looks = given((talent, looks), talent + looks > 0)

# Among the admitted, a high talent makes up for low looks and the other way
# round, so the traits are now negatively correlated: about -0.47.
after = correlation(admitted_talent, admitted_looks)
```

### Ratio of Normals is heavy-tailed

Reference: [Ratio distribution, Wikipedia](https://en.wikipedia.org/wiki/Ratio_distribution)

Theory: [When the theorems do not apply](mathematical-theory.md#when-the-theorems-do-not-apply).

The ratio of two independent standard Normals is a Cauchy distribution, which
has no mean at all: its tails are so heavy that the average of a sample never
settles down. The library knows this ratio exactly. Its quantiles are well
defined, so they show how far the tails reach, and averaging many independent
ratios gives back the same Cauchy: the law of large numbers needs a mean, and
there is none.

```python
from distribution_algebra import Normal

# Divide one standard Normal by another, independent one (two separate
# instances). Whenever the denominator lands near 0 the ratio is huge, so the
# tails are very heavy. The ratio is exactly Cauchy(0, 1).
ratio = Normal(mean=0, var=1) / Normal(mean=0, var=1)

# A Cauchy has no mean or variance (`ratio.mean` is nan), but its quantiles are
# well defined, so compare those.
upper_quartile = ratio.quantile(0.75)  # Exactly 1.
upper_tail = ratio.quantile(0.95)      # About 6.3: a standard Normal would give 1.6.

# Average 100 independent ratios. For any distribution with a mean, the spread
# of the average shrinks like 1 / sqrt(100). Here it doesn't shrink at all: the
# average is Cauchy(0, 1) again, exactly.
ratios = [Normal(mean=0, var=1) / Normal(mean=0, var=1) for _ in range(100)]
average = sum(ratios) / 100
average_upper_tail = average.quantile(0.95)  # Still about 6.3.
```

### Back at the start after $n$ steps

Reference: [1-Dimensional Random Walk, Wolfram MathWorld](https://mathworld.wolfram.com/1-DimensionalRandomWalk.html)

Theory: [Probability mass function](mathematical-theory.md#probability-mass-function).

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

# A walker takes 2n steps, each +1 or -1 with equal chance.
n = 50

# The walker is back at 0 exactly when n of the 2n steps went up, so we need
# the number of up-steps to be exactly n.
ups = Binomial(n=2 * n, p=0.5)

p_back = ups.pdf(np.array([n]))[0]  # 0.0796, exact.

# For large n this is close to 1 / sqrt(pi * n): returns get rarer as the walk
# gets longer, but only slowly.
approx = 1 / (pi * n) ** 0.5  # 0.0798.
```

### How far a random walk gets

Reference: [Random Walk--1-Dimensional, Wolfram MathWorld](https://mathworld.wolfram.com/RandomWalk1-Dimensional.html)

Theory: [Central limit theorem](mathematical-theory.md#central-limit-theorem).

A walker takes $n$ steps of $\pm 1$ with equal chance. On average they end
where they started, yet their typical distance from the start grows like
$\sqrt{n}$, not $n$. After $n$ steps with $U$ of them up, the position is
$2U - n$ and the distance is its absolute value, which is sampled. For large
$n$ the position is close to a Normal with variance $n$, and the absolute value
of a centered Normal is an exact truncated Normal, with mean $\sqrt{2n/\pi}$.

```python
from distribution_algebra import Binomial, Normal, seed

seed(0)

# A walker takes n steps of +1 or -1 with equal chance.
n = 100

# With `ups` steps up and n - ups down, the walker ends at 2 * ups - n.
ups = Binomial(n=n, p=0.5)
position = 2 * ups - n

drift = position.mean           # About 0: no direction is favored ...
distance = abs(position).mean   # ... but the walker ends about 7.96 steps away.

# For large n the position is close to Normal(0, n), and |Normal(0, n)| is an
# exact truncated Normal, whose mean sqrt(2n / pi) is 7.98: growth like sqrt(n).
limit = abs(Normal(mean=0, var=n)).mean  # 7.98, exact.
```

### Catastrophic cancellation

Reference: [Algorithms for calculating variance, Wikipedia](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance)

Theory: [Variance and standard deviation](mathematical-theory.md#variance-and-standard-deviation).

The textbook variance formula $E[X^2] - E[X]^2$ subtracts two huge, nearly equal
numbers when the mean is large and the spread small, and the floating-point
rounding swamps the answer. For a sample around one billion with variance 1 it
even comes out negative. The library's `var` on a sample uses numpy's two-pass
formula, which is accurate, and a named distribution's `var` is exact, with no
sampling at all.

```python
from distribution_algebra import Normal, seed

seed(0)

# Readings around one billion, varying by about 1. The true variance is 1.
reading = Normal(mean=1e9, var=1)
sample = reading.to_vectorized()  # 100,000 sampled readings.

# The textbook formula Var = E[X^2] - E[X]^2 subtracts two numbers near 1e18
# that agree in almost every digit. A float only keeps about 16 digits, so the
# rounding error in each (about 100) swamps the true answer of 1.
naive_var = (sample * sample).mean - sample.mean**2  # About -256: negative!

# The library's sample variance subtracts the mean first, then squares (two
# passes), so it never forms the huge numbers.
library_var = sample.var  # About 1.

# A named distribution's variance comes from its parameters, with no sampling.
exact_var = reading.var  # 1, exact.
```

### Rounding errors grow like $\sqrt{n}$

Reference: [Round-off error, Wikipedia](https://en.wikipedia.org/wiki/Round-off_error)

Theory: [Variance and standard deviation](mathematical-theory.md#variance-and-standard-deviation), [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

Each floating-point addition rounds its result to the nearest representable
number, an error of up to half a unit in the last place. After 100 additions
the worst case is 50 units, but the errors are as likely to be positive as
negative and mostly cancel. Treating each one as an independent
`Uniform(-0.5, 0.5)`, the total has a standard deviation of only
$\sqrt{100 / 12} \approx 2.9$ units: it grows like $\sqrt{n}$, not $n$. The
sum of 100 such errors is exactly an `IrwinHall`, so its standard deviation
needs no sampling.

```python
from math import sqrt

from distribution_algebra import Uniform

# Each rounding error is between -0.5 and 0.5 units in the last place, equally
# likely anywhere in that range. A separate instance for each of 100 additions.
n = 100
total_error = sum(Uniform(low=-0.5, high=0.5) for _ in range(n))

worst_case = n * 0.5  # 50 units, if every error had the same sign.
typical = sqrt(total_error.var)  # 2.9 units, which is sqrt(100 / 12).
```

## Coins

### Is this coin fair?

Reference: [Checking whether a coin is fair, Wikipedia](https://en.wikipedia.org/wiki/Checking_whether_a_coin_is_fair)

Theory: [Law of large numbers](mathematical-theory.md#law-of-large-numbers).

A coin lands heads 60 times in 100 flips. If it were fair, the number of heads
would be `Binomial(n=100, p=0.5)`, and the two-sided p-value is the chance of a
result at least as far from 50 as this one, in either direction. Both tails are
equal by symmetry, so it is twice the upper tail. The answer is exact.

```python
import numpy as np

from distribution_algebra import Binomial

# A coin lands heads 60 times in 100 flips. Is it fair?
flips, heads = 100, 60

# Suppose it is fair. Then the number of heads is Binomial(100, 0.5).
if_fair = Binomial(n=flips, p=0.5)

# The p-value is the chance a fair coin gives a result at least this far from
# 50, in either direction: 60 or more heads, or 40 or fewer. The two tails are
# equal by symmetry, so it is twice the upper tail.
p_value = 2 * if_fair.pdf(np.arange(heads, flips + 1)).sum()  # 0.057, exact.

# 0.057 is just above the usual 0.05 cutoff: 60 heads in 100 is suspicious,
# but not conclusive.
```

### Fair coin from a biased coin

Reference: [Fair coin, Wikipedia](https://en.wikipedia.org/wiki/Fair_coin)

Theory: [Independent random variables](mathematical-theory.md#independent-random-variables).

Von Neumann's trick: flip the biased coin twice, call heads-tails "heads" and
tails-heads "tails", and start again on two of a kind. The difference of the two
flips, as two separate `Binomial(n=1, p)` instances, is $+1$, $-1$ or $0$, and its
mean is 0, showing the two kept outcomes are equally likely (sampled). A pair
is kept with probability $2p(1-p)$, so the pairs thrown away before one is
kept are `Geometric(2p(1-p))`, and the flips per fair bit, two for each pair,
average $2 / \bigl(2p(1-p)\bigr)$, exactly.

```python
import numpy as np

from distribution_algebra import Binomial, Geometric, seed

seed(0)

# A biased coin lands heads with probability 0.3. Von Neumann's trick: flip it
# twice. Heads-tails means "heads", tails-heads means "tails", and a matching
# pair means flip twice again.
p = 0.3

# Two separate flips, each 1 for heads and 0 for tails.
first, second = Binomial(n=1, p=p), Binomial(n=1, p=p)

# Their difference is +1 for heads-tails, -1 for tails-heads, and 0 for a
# matching pair. Both mixed pairs have probability p * (1 - p), so +1 and -1
# are equally likely and the difference averages 0.
diff = first - second
bias_of_output = diff.mean  # About 0, sampled: the output coin is fair.

# The price: a pair is kept only with probability 2p(1 - p), the chance of
# exactly one head in two flips.
p_keep = Binomial(n=2, p=p).pdf(np.array([1]))[0]  # 0.42, exact.

# Pairs thrown away before one is kept: the failures before the first success.
wasted_pairs = Geometric(p=p_keep)

# Each pair costs 2 flips, and the kept pair counts too.
flips_per_bit = 2 * (wasted_pairs.mean + 1)  # 4.76 flips per fair bit, exact.
```

### Kelly criterion

Reference: [Kelly criterion, Wikipedia](https://en.wikipedia.org/wiki/Kelly_criterion)

Theory: [Expectation of a function and linearity](mathematical-theory.md#expectation-of-a-function-and-linearity).

You bet a fraction $f$ of your wealth on each flip of a coin that lands heads
with probability $p = 0.6$, at even odds. Over many rounds wealth grows at the
mean of $\log(1 + f \cdot (2H - 1))$ per round, with $H$ a `Binomial(n=1, p)`
flip, so `log` turns each bet size into a growth rate. The best bet is the
Kelly fraction $f^* = 2p - 1 = 0.2$, with growth
$p\log(1 + f) + (1 - p)\log(1 - f) \approx 0.020$ per round. Betting more is
worse, and betting half your wealth shrinks it in the long run even though
every bet has a positive expected return. Growth rates are sampled, so they
are close to the exact values; the bets compared are far enough apart that
sampling does not change the winner.

```python
from distribution_algebra import Binomial, log, seed

seed(0)

# The game: a coin lands heads with probability 0.6. Each round you bet a
# fraction of your wealth at even odds: heads wins the stake, tails loses it.
p = 0.6


def growth(fraction):
    """Mean log growth of wealth per round, betting `fraction` of it each time."""
    flip = Binomial(n=1, p=p)  # 1 for heads, 0 for tails.
    # Wealth is multiplied by 1 + fraction on heads and 1 - fraction on tails.
    return log(1 + fraction * (2 * flip - 1)).mean


# Try betting 10%, 20%, ..., 90% of your wealth each round.
fractions = [k / 10 for k in range(1, 10)]
best = max(fractions, key=growth)  # 0.2, the Kelly fraction 2p - 1.

kelly_growth = growth(best)  # About 0.020 per round, sampled.

# Every bet has a positive expected return (+20% of the stake), but betting half
# your wealth each round makes it shrink: the losses compound faster.
half_growth = growth(0.5)  # About -0.034 per round, sampled.
```

## Dice

### Highest of several dice

Reference: [Dice, Wolfram MathWorld](https://mathworld.wolfram.com/Dice.html)

Theory: [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

Many tabletop games let you roll a 20-sided die twice and keep the higher result
("advantage") or the lower ("disadvantage"). A `Die(20)` lists its twenty faces, and
`maximum` and `minimum` of two independent dice list all 400 pairs, so every
probability and mean is exact. Two separate `Die(20)` calls are two independent rolls.
Passing the same variable twice would be one roll, as `maximum(X, X)` is `X`.

```python
from distribution_algebra import Die, P, maximum, minimum

# Two independent rolls of a 20-sided die.
first, second = Die(20), Die(20)

# Advantage keeps the higher roll, disadvantage the lower one.
advantage = maximum(first, second)
disadvantage = minimum(first, second)

# Reaching 15 or more: 6/20 with one roll, but 1 - (14/20)^2 with advantage.
p_single = P(first >= 15)       # 0.30.
p_advantage = P(advantage >= 15)  # 0.51.

# On average, advantage is worth about +3.3 and disadvantage about -3.3 over a
# single roll, whose mean is 10.5.
mean_advantage = advantage.mean        # 13.825.
mean_disadvantage = disadvantage.mean  # 7.175.
```

### Efron's dice

Reference: [Efron's Dice, Wolfram MathWorld](https://mathworld.wolfram.com/EfronsDice.html)

Theory: [Probability mass function](mathematical-theory.md#probability-mass-function).

Four dice, each with its own faces, form a loop in which every die beats the next
one two times out of three: A beats B, B beats C, C beats D and D beats A. "Beats"
is not transitive, so there is no best die. A face that appears several times is
one value with a larger probability, so `{0: 1/3, 4: 2/3}` is a die with faces
0, 0, 4, 4, 4, 4. `P(X > Y)` compares two independent dice by listing every pair of
faces, so the four chances are exact. Winning more often is also not the same as
having the higher average: A beats B although its mean is lower.

```python
from distribution_algebra import Categorical, P

# Each die has six faces. A face on two or more sides has the matching share.
a = Categorical({0: 1 / 3, 4: 2 / 3})  # 0, 0, 4, 4, 4, 4.
b = Categorical({3: 1.0})              # 3, 3, 3, 3, 3, 3.
c = Categorical({2: 2 / 3, 6: 1 / 3})  # 2, 2, 2, 2, 6, 6.
d = Categorical({1: 1 / 2, 5: 1 / 2})  # 1, 1, 1, 5, 5, 5.

# Each die beats the next one with probability 2/3, and D closes the loop.
a_beats_b = P(a > b)  # 2/3.
b_beats_c = P(b > c)  # 2/3.
c_beats_d = P(c > d)  # 2/3.
d_beats_a = P(d > a)  # 2/3.

# Yet A beats B with the lower average: 8/3 against 3.
mean_gap = b.mean - a.mean  # 1/3.
```

### Sicherman dice

Reference: [Sicherman Dice, Wolfram MathWorld](https://mathworld.wolfram.com/SichermanDice.html)

Theory: [Distributions of functions and sums](mathematical-theory.md#distributions-of-functions-and-sums).

Two ordinary dice give each total from 2 to 12 with the familiar triangular
probabilities. There is exactly one other pair of six-sided dice, with positive
whole-number faces, that gives the same totals: one with faces 1, 2, 2, 3, 3, 4
and one with faces 1, 3, 4, 5, 6, 8. Adding two `Categorical` dice lists every pair
of faces, so comparing the totals' probabilities, one by one, settles it exactly.

```python
import numpy as np

from distribution_algebra import Categorical, Die

# The ordinary pair: two fair dice.
ordinary = Die(6) + Die(6)

# The Sicherman pair. Repeated faces become shares: two of six sides is 1/3.
first = Categorical({1: 1 / 6, 2: 2 / 6, 3: 2 / 6, 4: 1 / 6})  # 1, 2, 2, 3, 3, 4.
second = Categorical({1: 1 / 6, 3: 1 / 6, 4: 1 / 6, 5: 1 / 6, 6: 1 / 6, 8: 1 / 6})
sicherman = first + second

# Every total from 2 to 12 has the same probability for both pairs.
totals = np.arange(2, 13)
same_totals = np.allclose(sicherman.pdf(totals), ordinary.pdf(totals))  # True.

# The totals have the same mean, 7, too.
mean_sicherman = sicherman.mean  # 7.0.
```

### Bertrand's box paradox

Reference: [Bertrand's Box Paradox, Wolfram MathWorld](https://mathworld.wolfram.com/BertrandsBoxParadox.html)

Theory: [Conditional probability and independence](mathematical-theory.md#conditional-probability-and-independence), [Total probability and Bayes' theorem](mathematical-theory.md#total-probability-and-bayes-theorem).

Three boxes each hold two coins: gold and gold, gold and silver, silver and silver.
You pick a box at random, draw a coin without looking and it is gold. What is the
chance that the other coin in the box is gold too? It feels like $1/2$, but it is $2/3$.
The library conditions a variable on a range of its own values, so the bookkeeping is
done by hand: number the six coins so that the gold ones come first, with the two coins
of the gold-and-gold box as 0 and 1 and the gold coin of the mixed box as 2. Drawing a
coin at random is a `Categorical`, "the coin is gold" is `coin <= 2`, and
`truncate` keeps only those coins. The other side is then gold exactly when the coin
is 0 or 1.

```python
from distribution_algebra import Categorical, P, truncate

# Six coins, each equally likely to be the one you draw. Coins 0, 1 are the two
# golds of the gold-and-gold box, 2 is the gold of the mixed box, 3 is its silver
# coin, and 4, 5 are the silvers of the silver-and-silver box.
coin = Categorical({k: 1 / 6 for k in range(6)})

# Given that the coin is gold: the coin is one of 0, 1, 2, equally likely.
gold = truncate(coin, high=2)

# The other coin in the box is gold exactly when you hold coin 0 or 1.
p_other_gold = P(gold <= 1)  # 2/3, not 1/2.
```
