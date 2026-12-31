#!/usr/bin/env python3
r"""Probabilities of events such as $P(X > c)$ and $P(X > Y)$.

```python
from distribution_algebra import Normal, Poisson, P

X = Normal(mean=0, var=1)
Y = Normal(mean=1, var=3)

P(X > 1.96)      # 0.0249..., exactly 1 - cdf(1.96).
P(X > Y)         # 0.3085..., exactly Φ((0 - 1) / √(1 + 3)).
P(Poisson(lam=2) >= 3)  # 0.3233..., strict and non-strict differ for discrete variables.
```

How the probability is computed:

* `X op c` for a named distribution `X` and a number `c` is exact, from `cdf`.
  `X == c` is the probability mass at `c` for a discrete variable and 0 for a
  continuous one.
* `X op Y` for two distributions is `X - Y op 0`. It is exact whenever `X - Y`
  has a closed form (for example two Normals), and estimated from a sample
  otherwise. Shared variables are respected, so `P(X > X)` is 0 and
  `P(X + 1 > X)` is 1.
* `P(event, given=known)` is the probability of `event` when the `known` events
  hold. It is exact for events about one named distribution, and for variables
  that take finitely many values (dice, coins, `Binomial`, `Categorical`), and
  estimated from a sample otherwise.
* A sum or difference with no closed form (a `NumericSum`, such as `X + Y` for
  a `Gamma` and a `Lognormal`) is computed on a grid, within its `error_bound`, and
  so is a `RandomSum`.
* Anything else involving a sampled (`VectorizedDistribution`) result is the share of
  the sample for which the comparison holds.
"""

from typing import Any

import numpy as np

from distribution_algebra import conditioning
from distribution_algebra.compound import RandomSum
from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution
from distribution_algebra.event import COMPARISONS, Comparison, Event
from distribution_algebra.numeric import NumericSum


def P(event: Event, given: Event | tuple[Event, ...] = ()) -> float:
    r"""Return the probability that `event` holds, optionally given other events.

    Params:
       event: a comparison such as `X > 3`, `2 <= X` or `X < Y`, where `X` and
          `Y` are distributions.
       given: an event, or a tuple of events, that is known to hold. The result is
          then the conditional probability $P(\text{event} \mid \text{given})$. See
          `distribution_algebra.given`.

    Returns:
       a probability in [0, 1]. Exact when the event reduces to a named
       distribution compared with a number, estimated from a sample otherwise.

    Raises:
       ValueError: if the `given` events are impossible, or too rare to estimate.
    """
    match event.right:
        case UnivariateDistribution() | VectorizedDistribution():
            variable, threshold = event.left - event.right, 0.0
        case _:
            variable, threshold = event.left, event.right
    known = (given,) if isinstance(given, Event) else given
    if known:
        variable = conditioning.given(variable, *known)
    match variable:
        case UnivariateDistribution():
            return _exact(variable, event.op, threshold)
        case NumericSum() | RandomSum() if variable.error_bound is not None:
            return _exact(variable, event.op, threshold)
        case _:
            return float(np.mean(COMPARISONS[event.op](variable.sample, threshold)))


def _exact(
    variable: UnivariateDistribution[Any] | NumericSum | RandomSum, op: Comparison, threshold: float
) -> float:
    r"""Return $P(\text{variable op threshold})$ from the variable's `cdf` and survival function.

    For a discrete (integer-valued) variable, $P(X < c) = P(X \le \lceil c \rceil - 1)$,
    so strict and non-strict comparisons differ. For a continuous one they agree,
    except at the atom at 0 of a `RandomSum`.
    """
    below = threshold if variable.is_continuous else np.ceil(threshold) - 1
    atom = 0.0
    if isinstance(variable, RandomSum) and variable.is_continuous and threshold == 0:
        atom = variable.atom_at_zero
    match op:
        case "==":
            if variable.is_continuous:
                return atom
            if not float(threshold).is_integer():
                return 0.0
            return float(variable.pdf(np.array([int(threshold)]))[0])
        case "<=":
            return float(variable.cdf(threshold))
        case ">":
            return float(variable._sf(threshold))
        case "<":
            return float(variable.cdf(below)) - atom
        case _:  # ">="
            return float(variable._sf(below)) + atom
