#!/usr/bin/env python3
"""A calculator for random variables.

Named distributions (`Normal`, `Gamma`, `Cauchy`, `Binomial`, ...) combine with `+`, `-`,
`*`, `/` and `**` like numbers. Combinations with a known closed form return
another named distribution. Other sums and differences are computed numerically
(`NumericSum`), with a stated error bound, and everything else falls back to a Monte Carlo
`VectorizedDistribution`.

```python
from distribution_algebra import Normal

total = Normal(mean=10, var=4) + Normal(mean=5, var=1)  # Normal(mean=15, var=5)
```

Comparisons give events, and `P` gives their probability:
`P(Normal(mean=0, var=1) > 1.96)` is about 0.025.

`exp`, `log`, `sin` and `cos` apply a function to a random variable:
`exp(Normal(mean=0, var=1))` is a Lognormal. `minimum` and `maximum` give the
smaller or larger of random variables: the minimum of Exponentials is Exponential.
`Mixture` picks one of several distributions at random: `Mixture([X, Y], [0.3, 0.7])`.
`random_sum(count=N, summand=X)` adds up a random number `N` of independent copies of `X`.
`given` conditions a variable on events about variables it depends on, `correlation`
measures the dependence. `abs` works too: `abs(Normal(mean=0, var=1))` is that Normal truncated to `[0, inf)`.

Call `fit` on a class, such as `Lognormal.fit(data)`, to estimate its parameters from
observations; it returns a `Fit` that also reports how well the distribution matches.
`best_fit(data, [Lognormal, Gamma])` fits several families and ranks them.
`normal_approx(X)` gives the Normal with the mean and variance of `X`, and `ks_distance`
measures how far it is from `X`.

Call `seed` to make sampled results reproducible, and `config_context` to change
settings such as the sample size for one block of code.
"""

import logging

from distribution_algebra.approximation import ks_distance, normal_approx
from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.categorical import Categorical, Die
from distribution_algebra.cauchy import Cauchy
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.compound import random_sum
from distribution_algebra.conditioning import correlation, covariance, given
from distribution_algebra.config import config_context, seed
from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution
from distribution_algebra.event import Event
from distribution_algebra.exponential import Exponential
from distribution_algebra.fitting import Fit
from distribution_algebra.functions import cos, exp, log, maximum, minimum, sin
from distribution_algebra.gamma import Gamma
from distribution_algebra.geometric import Geometric
from distribution_algebra.hypergeometric import Hypergeometric
from distribution_algebra.inverse_gamma import InverseGamma
from distribution_algebra.irwinhall import IrwinHall
from distribution_algebra.laplace import Laplace
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.mixture import Mixture
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.normal import Normal
from distribution_algebra.numeric import NumericSum
from distribution_algebra.pareto import Lomax, Pareto
from distribution_algebra.poisson import Poisson
from distribution_algebra.poisson_binomial import PoissonBinomial
from distribution_algebra.probability import P
from distribution_algebra.selection import best_fit, best_fit_brackets
from distribution_algebra.studentt import StudentT
from distribution_algebra.truncation import Truncated, truncate
from distribution_algebra.uniform import Uniform
from distribution_algebra.weibull import Rayleigh, Weibull

# The public API: these names are re-exported from `distribution_algebra` on purpose.
__all__ = [
    "Normal",
    "Lognormal",
    "Beta",
    "Beta4",
    "Poisson",
    "PoissonBinomial",
    "Binomial",
    "NegativeBinomial",
    "Geometric",
    "Hypergeometric",
    "IrwinHall",
    "Gamma",
    "Exponential",
    "InverseGamma",
    "Weibull",
    "Rayleigh",
    "Pareto",
    "Lomax",
    "ChiSquared",
    "Uniform",
    "Cauchy",
    "Laplace",
    "StudentT",
    "Categorical",
    "Mixture",
    "Die",
    "Truncated",
    "NumericSum",
    "truncate",
    "UnivariateDistribution",
    "VectorizedDistribution",
    "seed",
    "config_context",
    "P",
    "given",
    "correlation",
    "covariance",
    "Event",
    "Fit",
    "best_fit",
    "best_fit_brackets",
    "exp",
    "log",
    "sin",
    "cos",
    "minimum",
    "maximum",
    "random_sum",
    "normal_approx",
    "ks_distance",
]

logging.getLogger("matplotlib").setLevel(logging.ERROR)
