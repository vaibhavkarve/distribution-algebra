#!/usr/bin/env python3
"""Library-wide settings, including the shared random-number generator.

Every distribution draws its random samples from `Config.rng` unless an
explicit generator is passed in. Call `seed` to make results reproducible:

```python
from distribution_algebra import Normal, seed

seed(42)
a = (Normal(mean=0, var=1) + Normal(mean=1, var=2)).mean
seed(42)
b = (Normal(mean=0, var=1) + Normal(mean=1, var=2)).mean
assert a == b
```
"""

from typing import ClassVar, TypeAlias

import numpy as np
from attr import define

RngLike: TypeAlias = np.random.Generator | int | None
"""Anything accepted where a random-number generator is expected.

* `None`: use the library-wide generator `Config.rng`.
* `int`: create a fresh generator seeded with this value.
* `numpy.random.Generator`: use this generator as is.
"""


@define
class Config:
    """Library-wide settings, stored as class attributes and shared by every distribution.

    Attributes:
       rng: the shared random-number generator. Reseed it with `seed`.
       sample_size: number of samples drawn whenever a distribution has to be
          turned into a `VectorizedDistribution`, for example to compute a
          combination with no closed form. Larger values are more accurate and
          slower.
       support_min: left edge of the plotting window for distributions whose
          support reaches further left, such as `Normal`.
       support_max: right edge of the plotting window for distributions whose
          support reaches further right.
       abs_tol: absolute tolerance used when comparing distribution parameters
          for equality.
    """

    rng: ClassVar[np.random.Generator] = np.random.default_rng(None)
    sample_size: ClassVar[int] = 100_000
    support_min: ClassVar[float] = -20.0
    support_max: ClassVar[float] = +20.0
    abs_tol: ClassVar[float] = 1e-7


def seed(value: int | None = None) -> None:
    """Reseed the library-wide random-number generator `Config.rng`.

    Params:
       value: the seed. `None` reseeds from fresh OS entropy, which makes
          later results non-reproducible again.
    """
    Config.rng = np.random.default_rng(value)


def resolve_rng(rng: RngLike = None) -> np.random.Generator:
    """Turn an `RngLike` value into a `numpy.random.Generator`.

    Returns:
       `Config.rng` when `rng` is None, a new generator seeded with `rng` when it
       is an int, and `rng` itself when it is already a generator.
    """
    match rng:
        case None:
            return Config.rng
        case np.random.Generator():
            return rng
        case int():
            return np.random.default_rng(rng)
        case _:
            raise TypeError(f"Expected a numpy Generator, an int or None, got {rng!r}.")
