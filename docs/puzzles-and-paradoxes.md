# Puzzles and paradoxes

Well-known probability problems, solved with `distribution-algebra`. Each one
links to an authoritative write-up of the problem and its standard solution,
says how the library approaches it (and where it needs a helping hand), and
gives a short code block you can paste into a Python session as is.

Every code block on this page is run by the test suite
(`tests/test_puzzles_and_paradoxes.py`), which checks its answer against the known
exact value.

## Classic puzzles

### Monty Hall problem

Reference: [Monty Hall Problem, Wolfram MathWorld](https://mathworld.wolfram.com/MontyHallProblem.html)

The library has no notion of doors or of a host who knows where the car is, so
the one step of reasoning that makes the puzzle work is done by hand: the host
always opens an empty door, so switching wins exactly when your first pick was
wrong. With that, "your first pick is right" is a `Binomial(n=1, p=1/3)` and
"switching wins" is one minus it. The answer is a sampled estimate of the exact
2/3, so it moves slightly with the seed.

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
upper tail of a `Binomial(n=4, p=0.5)`. The answer, 11/16, is exact.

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
formula. Among 23 people there are 253 pairs, and each pair shares a birthday
with probability 1/365, so the number of matching pairs is close to a `Poisson`
with mean 253/365. The chance that nobody shares is then its mass at zero. The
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
probability 1/3. If you know the older child is a boy, the younger is a boy
with probability 1/2. Both answers are exact.

```python
import numpy as np

from distribution_algebra import Binomial

boys = Binomial(n=2, p=0.5)
p_none, p_one, p_two = boys.pdf(np.arange(3))  # 1/4, 1/2, 1/4.

p_two_given_at_least_one = p_two / (p_one + p_two)  # 1/3.

younger_is_boy = Binomial(n=1, p=0.5)  # Once the older is known to be a boy.
p_two_given_older_is_boy = younger_is_boy.mean  # 1/2.
```
