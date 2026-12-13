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
* `X op Y` for two distributions is `X - Y op 0`. It is exact whenever `X - Y`
  has a closed form (for example two Normals), and estimated from a sample
  otherwise. Shared variables are respected, so `P(X > X)` is 0 and
  `P(X + 1 > X)` is 1.
* Anything involving a sampled (`VectorizedDistribution`) result is the share of
  the sample for which the comparison holds.
"""

import operator
from collections.abc import Callable
from typing import Any

import numpy as np

from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution
from distribution_algebra.event import Comparison, Event

_COMPARE: dict[Comparison, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def P(event: Event) -> float:
    r"""Return the probability that `event` holds.

    Params:
       event: a comparison such as `X > 3`, `2 <= X` or `X < Y`, where `X` and
          `Y` are distributions.

    Returns:
       a probability in [0, 1]. Exact when the event reduces to a named
       distribution compared with a number, estimated from a sample otherwise.
    """
    match event.right:
        case UnivariateDistribution() | VectorizedDistribution():
            variable, threshold = event.left - event.right, 0.0
        case _:
            variable, threshold = event.left, event.right
    match variable:
        case UnivariateDistribution():
            return _exact(variable, event.op, threshold)
        case _:
            return float(np.mean(_COMPARE[event.op](variable.sample, threshold)))


def _exact(variable: UnivariateDistribution[Any], op: Comparison, threshold: float) -> float:
    r"""Return $P(\text{variable op threshold})$ from the variable's `cdf` and survival function.

    For a discrete (integer-valued) variable, $P(X < c) = P(X \le \lceil c \rceil - 1)$,
    so strict and non-strict comparisons differ. For a continuous one they agree.
    """
    below = threshold if variable.is_continuous else np.ceil(threshold) - 1
    match op:
        case "<=":
            return float(variable.cdf(threshold))
        case ">":
            return float(variable._sf(threshold))
        case "<":
            return float(variable.cdf(below))
        case _:  # ">="
            return float(variable._sf(below))
