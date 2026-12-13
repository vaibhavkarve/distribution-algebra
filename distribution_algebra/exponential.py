#!/usr/bin/env python3
r"""The Exponential distribution, the waiting time of a Poisson process.

An Exponential variable with rate $\lambda > 0$ has density

$$
f(x) = \lambda e^{-\lambda x}, \qquad x \ge 0,
$$

mean $1 / \lambda$ and variance $1 / \lambda^2$. It is the waiting time until the
next event when events happen at an average rate of $\lambda$ per unit time, and
it is memoryless: $P(X > s + t \mid X > s) = P(X > t)$.

It is the Gamma distribution with shape $1$,
$\mathrm{Exp}(\lambda) = \mathrm{Gamma}(1, 1 / \lambda)$, so `Exponential(rate)`
returns that `Gamma`. Every Gamma rule then applies, for independent operands:

* $c \cdot \mathrm{Exp}(\lambda) = \mathrm{Gamma}(1, 1 / (c\lambda))$, which is
  $\mathrm{Exp}(\lambda / c)$, for $c > 0$.
* $\mathrm{Exp}(\lambda) + \mathrm{Exp}(\lambda) = \mathrm{Gamma}(2, 1 / \lambda)$ when
  both have the same rate, and more generally
  $\mathrm{Exp}(\lambda) + \mathrm{Gamma}(k, 1 / \lambda) = \mathrm{Gamma}(k + 1, 1 / \lambda)$.
  So the sum of $n$ independent $\mathrm{Exp}(\lambda)$ is $\mathrm{Gamma}(n, 1 / \lambda)$.
* $\mathrm{Exp}(1 / 2)$ is $\chi^2(2)$, so adding an independent $\chi^2(k)$ gives
  $\mathrm{Gamma}(1 + k / 2, 2)$, which is $\chi^2(k + 2)$.

Every other operation falls back to Monte Carlo sampling.
"""

from distribution_algebra.gamma import Gamma


def Exponential(rate: float) -> Gamma:
    r"""Return the Exponential distribution with rate $\lambda$, as $\mathrm{Gamma}(1, 1 / \lambda)$.

    Params:
       rate: the rate $\lambda > 0$, the average number of events per unit time.
          The mean waiting time is $1 / \lambda$.

    Raises:
       ValueError: if `rate` is not positive.

    Example:
       ```python
       from distribution_algebra import Exponential, Gamma

       # Customers arrive at a rate of 6 per hour, so the wait for each next
       # customer is Exponential(rate=6), with mean 10 minutes.
       first = Exponential(rate=6.0)
       second = Exponential(rate=6.0)
       assert first == Gamma(shape=1, scale=1 / 6)

       # Same rate, so the wait for the second customer is exactly Gamma(2, 1/6).
       two_customers = first + second

       # Converting hours to minutes scales the distribution: Exponential(rate=0.1).
       minutes = 60 * first
       ```
    """
    if not rate > 0:
        raise ValueError(f"Exponential rate must be positive, got {rate}.")
    return Gamma(shape=1.0, scale=1 / rate)
