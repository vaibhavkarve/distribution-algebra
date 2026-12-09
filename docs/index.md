**A python package that implements an easy-to-use interface for random
variables, statistical distributions, and their algebra.**

<a
href="https://img.shields.io/github/license/vaibhavkarve/distribution-algebra?style=flat-square">
<img
src="https://img.shields.io/github/license/vaibhavkarve/distribution-algebra?style=flat-square"
alt="License"> </a> <a
href="https://img.shields.io/badge/Python-v3.11-blue?style=flat-square">
<img
src="https://img.shields.io/badge/Python-v3.11-blue?style=flat-square"
alt="Python:v3.11"> </a>

This Python package is brought to you by [Vaibhav
Karve](https://vaibhavkarve.github.io).

`distribution-algebra` recognizes Normal, Lognormal, Beta, Poisson and Binomial
distributions. The package implements an interface to easily construct
user-defined Univariate distributions as well Vectorized
distributions.

Additional features include:
- A `plot` function for probability density/mass function plotting.
- A `draw` function for drawing random samples of specified size from
  a given distribution.
- Addition and multiplication operations defined directly on
  distributions:
  - For example, the sum of two Normal (Poisson) distributions is
    Normal (Poisson).
  - The sum of two Binomial distributions with the same success
    probability `p` is Binomial.
  - The product of two Lognormal distributions is Lognormal.
  - The sum of two arbitrary univariate distributions is expressed as
    a Vectorized distribution.


![Example
plot](https://github.com/vaibhavkarve/distribution-algebra/raw/main/docs/example_plot_univariate.png)


This package is written in Python v3.11, and is available for
installation from
[PyPI](https://pypi.org/project/distribution-algebra/) under the
[GNU-GPL-v3.0
license](https://github.com/vaibhavkarve/normal-form/blob/main/LICENSE).


# Installation and usage

To get started on using this package,

1.  Install Python 3.11 or higher.
2.  `python3.11 -m pip install distribution-algebra`
    (or `python3.11 -m pip install "distribution-algebra[plot]"` to also
    get the `plot` function, which needs matplotlib)
3.  Use it in a python script (or interactive REPL)

```python title="Example showing addition of two Normal distributions"
from distribution_algebra import Normal  # (1)!

x: Normal = Normal(mean=1.0, var=9.0)
y: Normal = Normal(mean=1.0, var=16.0)

assert x + y == Normal(mean=2.0, var=25.0)
```

1. You can similarly import other distributions as `from distribution_algebra import Normal, Beta, Lognormal, Beta4, Poisson`.

## Independence

Every operation treats its two operands as independent random variables.
`Normal(mean=1.0, var=9.0) + Normal(mean=1.0, var=9.0)` is the sum of two
independent draws, so its variance is 18.

The exception is an operation whose operands are the same Python object. Then
both sides are one random variable:

```python
x: Normal = Normal(mean=1.0, var=9.0)

assert x + x == Normal(mean=2.0, var=36.0)  # Same as 2 * x, not two independent draws.
x - x  # Always 0.
x * x  # Same as x ** 2.
x / x  # Always 1.
```

Dependence is not tracked through intermediate results. In `(x + 1) + x`, the
left operand `x + 1` is a new object, so it is treated as independent of `x`.
Write such expressions so that each variable appears once, such as `2 * x + 1`.

# Reproducible results and summaries

Operations without a closed form (for example `Normal * Poisson`) are
computed from random samples, so by default each run gives slightly
different numbers. Call `seed` to make them reproducible, or pass a
generator to `to_vectorized` or `draw` directly:

```python
from distribution_algebra import Normal, Poisson, seed

seed(42)  # Reseeds the library-wide generator.
z = Normal(mean=0.0, var=1.0) * Poisson(lam=2.0)

# Or seed just one sample, without touching the library-wide generator.
x = Normal(mean=2.0, var=4.0).to_vectorized(size=10_000, rng=7)

print(z.mean, z.std, z.median)
print(z.quantile(0.9))  # 90th percentile.
print(z.ci(0.95))       # Central interval holding 95% of the sample.
```
