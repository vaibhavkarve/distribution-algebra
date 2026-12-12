#!/usr/bin/env python3

import logging

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import seed
from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution
from distribution_algebra.exponential import Exponential
from distribution_algebra.gamma import Gamma
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from distribution_algebra.truncation import Truncated, truncate
from distribution_algebra.uniform import Uniform

# Declaring this silences mypy warning on `from distribution_algebra import Beta` etc.
__all__ = [
    "Normal",
    "Lognormal",
    "Beta",
    "Beta4",
    "Poisson",
    "Binomial",
    "Gamma",
    "Exponential",
    "ChiSquared",
    "Uniform",
    "Truncated",
    "truncate",
    "UnivariateDistribution",
    "VectorizedDistribution",
    "seed",
]

logging.getLogger("matplotlib").setLevel(logging.ERROR)
