#!/usr/bin/env python3
r"""Events such as $X > 3$ or $X \le Y$, built by comparing distributions.

Comparing a distribution with `<`, `<=`, `>` or `>=`, or with `==` against a
number, gives an `Event`, not a `bool`. (`==` against another distribution still
compares their parameters and gives a `bool`.) Pass the event to `distribution_algebra.P` to get its probability:

```python
from distribution_algebra import Normal, P

X = Normal(mean=0, var=1)
P(X > 1.96)  # 0.0249...
```

An event cannot be used as a truth value, so `if X > 3:` raises a `TypeError`
instead of silently picking a branch.
"""

import operator
from collections.abc import Callable
from typing import Any, Literal, TypeAlias

import attr

Comparison: TypeAlias = Literal["<", "<=", ">", ">=", "=="]
"""The comparison operators that build an `Event`."""

COMPARISONS: dict[Comparison, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}
"""The function behind each comparison operator."""


@attr.frozen(eq=False)
class Event:
    """The event that `left op right` holds, such as `X > 3` or `X <= Y`.

    Built by comparing a distribution with a number or with another distribution.
    `distribution_algebra.P` turns it into a probability.

    Params:
       left: the distribution on the left of the comparison. A number on the left,
          as in `3 < X`, is moved to the right by Python itself, giving `X > 3`.
       op: the comparison operator.
       right: a number or a distribution.
    """

    left: Any
    op: Comparison
    right: Any

    def __bool__(self) -> bool:
        """Refuse to act as a truth value, since an event is true only with some probability.

        Raises:
           TypeError: always. Use `P(event)` for the probability instead.
        """
        raise TypeError(
            f"The event `{self.op}` between distributions has no truth value. "
            "Use P(event) for its probability. A chained comparison such as "
            "`0 < X < 1` is not supported. For the smaller or larger of random "
            "variables, use `minimum` or `maximum` instead of `min` or `max`."
        )
