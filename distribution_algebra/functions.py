#!/usr/bin/env python3
r"""Functions of a random variable: `exp`, `log`, `sin` and `cos`.

Each one takes a distribution and returns the distribution of the function
applied to it, just as the operators do.

```python
from distribution_algebra import Lognormal, Normal, exp, log, sin

exp(Normal(mean=0, var=1))           # Lognormal, exact.
log(Lognormal(mean=1.0, var=0.5))    # Normal, exact.
sin(Normal(mean=0, var=1))           # Sampled.
```

Exact rules:

* $\exp\bigl(\mathcal{N}(\mu, \sigma^2)\bigr)$ is the Lognormal whose logarithm
  is $\mathcal{N}(\mu, \sigma^2)$.
* $\log X$ of a Lognormal $X$ is that Normal.

Everything else, including every `sin` and `cos`, falls back to Monte Carlo
sampling. `log` needs a variable that is never zero or negative, and raises
`ValueError` otherwise.

A variable used more than once is one random variable, so `exp(X) - X` draws
`X` once for both terms.
"""

from typing import Any

from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution

Variable = UnivariateDistribution[Any] | VectorizedDistribution[Any]


def exp(x: Variable) -> Any:
    r"""Return the distribution of $e^X$.

    Exact for a Normal, whose exponential is Lognormal. Sampled otherwise.

    Params:
       x: the random variable $X$.
    """
    return x._exp()


def log(x: Variable) -> Any:
    r"""Return the distribution of the natural logarithm $\log X$.

    Exact for a Lognormal, whose logarithm is Normal. Sampled otherwise.

    Params:
       x: the random variable $X$. It must be positive.

    Raises:
       ValueError: if $X$ can be zero or negative: $P(X \le 0) > 0$ for a named
          distribution, or a sampled one has a value $\le 0$.
    """
    return x._log()


def sin(x: Variable) -> Any:
    r"""Return the distribution of $\sin X$, with $X$ in radians. Always sampled.

    Params:
       x: the random variable $X$.
    """
    return x._sin()


def cos(x: Variable) -> Any:
    r"""Return the distribution of $\cos X$, with $X$ in radians. Always sampled.

    Params:
       x: the random variable $X$.
    """
    return x._cos()
