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

Use `config_context` to change settings for a block of code only:

```python
from distribution_algebra import Normal, config_context

with config_context(sample_size=1_000, rng=0):
    quick = Normal(mean=0, var=1).to_vectorized()
```
"""

from collections.abc import Generator
from contextlib import contextmanager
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
          product with no closed form. Larger values are more accurate and
          slower.
       support_min: left edge of the plotting window for distributions whose
          support reaches further left, such as `Normal`.
       support_max: right edge of the plotting window for distributions whose
          support reaches further right.
       abs_tol: absolute tolerance used when comparing distribution parameters
          for equality.
       numeric_tolerance: how closely the cdf of a numeric sum (see `NumericSum`)
          should match the truth. The grid is refined until it does. A sum that can't
          be computed this accurately keeps its best grid, or is sampled when the
          sample is about as good.
       grid_points: the most grid steps a numeric sum may use. More is more
          accurate and slower.
       tail_probability: the probability a numeric sum cuts from each tail of each
          term, to give the grid a finite range.
    """

    rng: ClassVar[np.random.Generator] = np.random.default_rng(None)
    sample_size: ClassVar[int] = 100_000
    support_min: ClassVar[float] = -20.0
    support_max: ClassVar[float] = +20.0
    abs_tol: ClassVar[float] = 1e-7
    numeric_tolerance: ClassVar[float] = 1e-3
    grid_points: ClassVar[int] = 2**20
    tail_probability: ClassVar[float] = 1e-9


def seed(value: int | None = None) -> None:
    """Reseed the library-wide random-number generator `Config.rng`.

    Params:
       value: the seed. `None` reseeds from fresh OS entropy, which makes
          later results non-reproducible again.
    """
    Config.rng = np.random.default_rng(value)


@contextmanager
def config_context(
    *,
    rng: RngLike = None,
    sample_size: int | None = None,
    support_min: float | None = None,
    support_max: float | None = None,
    abs_tol: float | None = None,
    numeric_tolerance: float | None = None,
    grid_points: int | None = None,
    tail_probability: float | None = None,
) -> Generator[None]:
    """Change library-wide settings inside a `with` block, and restore them on exit.

    Every `Config` setting is restored when the block ends, even if it raises,
    including any change made inside the block, such as a call to `seed`.

    Params:
       rng: the generator to use inside the block. An int seeds a fresh
          generator, and `None` keeps the current one.
       sample_size: the `Config.sample_size` to use inside the block, or `None`
          to keep the current one.
       support_min: the `Config.support_min` to use inside the block, or `None`
          to keep the current one.
       support_max: the `Config.support_max` to use inside the block, or `None`
          to keep the current one.
       abs_tol: the `Config.abs_tol` to use inside the block, or `None` to keep
          the current one.
       numeric_tolerance: the `Config.numeric_tolerance` to use inside the block, or
          `None` to keep the current one.
       grid_points: the `Config.grid_points` to use inside the block, or `None` to
          keep the current one.
       tail_probability: the `Config.tail_probability` to use inside the block, or
          `None` to keep the current one.
    """
    changes = {
        "rng": None if rng is None else resolve_rng(rng),
        "sample_size": sample_size,
        "support_min": support_min,
        "support_max": support_max,
        "abs_tol": abs_tol,
        "numeric_tolerance": numeric_tolerance,
        "grid_points": grid_points,
        "tail_probability": tail_probability,
    }
    saved = {name: getattr(Config, name) for name in changes}
    for name, value in changes.items():
        if value is not None:
            setattr(Config, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(Config, name, value)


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
        case _:
            return np.random.default_rng(rng)
