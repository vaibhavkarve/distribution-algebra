#!/usr/bin/env python3
r"""The Geometric distribution, the failures before the first success.

Repeat independent yes-or-no trials, each a success with probability $p$. The
number of failures before the first success is Geometric, with

$$
P(X = k) = (1 - p)^k p, \qquad k = 0, 1, 2, \dots,
$$

mean $(1 - p) / p$ and variance $(1 - p) / p^2$. The number of trials up to and
including the first success is $X + 1$, with mean $1 / p$. It is memoryless:
$P(X \ge s + t \mid X \ge s) = P(X \ge t)$.

It is the Negative Binomial distribution with $r = 1$,
$\mathrm{Geom}(p) = \mathrm{NegBin}(1, p)$, so `Geometric(p)` returns that
`NegativeBinomial`. Every Negative Binomial rule then applies, for independent
operands:

* $\mathrm{Geom}(p) + \mathrm{Geom}(p) = \mathrm{NegBin}(2, p)$ when both have the
  same $p$, and more generally
  $\mathrm{Geom}(p) + \mathrm{NegBin}(r, p) = \mathrm{NegBin}(r + 1, p)$. So the sum
  of $r$ independent $\mathrm{Geom}(p)$ is $\mathrm{NegBin}(r, p)$.
* $\min\bigl(\mathrm{Geom}(p_1), \mathrm{Geom}(p_2)\bigr) = \mathrm{Geom}\bigl(1 - (1 - p_1)(1 - p_2)\bigr)$,
  with `minimum`.

Every other operation falls back to Monte Carlo sampling.
"""

from distribution_algebra.negative_binomial import NegativeBinomial


def Geometric(p: float) -> NegativeBinomial:
    r"""Return the Geometric distribution, the failures before the first success, as $\mathrm{NegBin}(1, p)$.

    Params:
       p: probability that a single trial succeeds, $0 < p \le 1$.

    Raises:
       ValueError: if `p` is not in $(0, 1]$.

    Example:
       ```python
       from distribution_algebra import Geometric, NegativeBinomial

       # A free throw goes in with probability 0.7. Misses before the first basket:
       misses = Geometric(p=0.7)
       assert misses == NegativeBinomial(r=1, p=0.7)

       # Misses before the third basket, as three separate waits: NegativeBinomial(3, 0.7).
       three = Geometric(p=0.7) + Geometric(p=0.7) + Geometric(p=0.7)
       ```
    """
    return NegativeBinomial(r=1.0, p=p)
