#!/usr/bin/env python3
"""This module defines the commutative algebra structure of probability distributions.

We define an `Algebra` class for enforcing the requisite structure via
abstract-method definitions. Addition and multiplication are commutative, so
their right-operators simply swap the arguments. Subtraction is reduced to
negation and addition. Division and exponentiation are not commutative, so
`__rtruediv__` and `__rpow__` must be implemented by each concrete subclass.

Comparisons (`<`, `<=`, `>`, `>=`) do not return a `bool`. They build an
`Event`, whose probability `distribution_algebra.P` computes. `==` keeps its
usual meaning of equal parameters.

"""
from abc import abstractmethod
from typing import Any

from distribution_algebra.event import Event


class Algebra:
    """An abstract class for enforcing the definition of operations we care about.

    We specify left-operators, negation, absolute value, and the non-commutative
    right-operators (`__rtruediv__`, `__rpow__`) as abstract methods.
    `__radd__`, `__rmul__` and `__rsub__` are derived from the left-operators.

    Note:
       This class is for internal use only.
    """

    @abstractmethod
    def __add__(self, other: Any) -> Any:
        """An abstract left-addition method."""
        ...

    @abstractmethod
    def __sub__(self, other: Any) -> Any:
        """An abstract left-subtraction method."""
        ...

    @abstractmethod
    def __mul__(self, other: Any) -> Any:
        """An abstract left-multiplication method."""
        ...

    @abstractmethod
    def __truediv__(self, other: Any) -> Any:
        """An abstract left-division method."""
        ...

    @abstractmethod
    def __pow__(self, other: Any) -> Any:
        """An abstract left-power (or left-exponentiation) method."""
        ...

    @abstractmethod
    def __rtruediv__(self, other: Any) -> Any:
        """An abstract right-division method, computing `other / self`."""
        ...

    @abstractmethod
    def __rpow__(self, other: Any) -> Any:
        """An abstract right-power method, computing `other ** self`."""
        ...

    @abstractmethod
    def __neg__(self) -> Any:
        """An abstract negation (additive inverse) method."""
        ...

    @abstractmethod
    def __abs__(self) -> Any:
        """An abstract absolute-value method, computing `abs(self)`."""
        ...

    def __radd__(self, other: Any) -> Any:
        """Compute `other + self`. Addition is commutative, so this is `self + other`."""
        return self + other

    def __rmul__(self, other: Any) -> Any:
        """Compute `other * self`. Multiplication is commutative, so this is `self * other`."""
        return self * other

    def __rsub__(self, other: Any) -> Any:
        """Compute `other - self` as `(-self) + other`."""
        return -self + other

    def __lt__(self, other: Any) -> Event:
        """Return the event `self < other`. Pass it to `P` for its probability."""
        return Event(left=self, op="<", right=other)

    def __le__(self, other: Any) -> Event:
        """Return the event `self <= other`. Pass it to `P` for its probability."""
        return Event(left=self, op="<=", right=other)

    def __gt__(self, other: Any) -> Event:
        """Return the event `self > other`. Pass it to `P` for its probability."""
        return Event(left=self, op=">", right=other)

    def __ge__(self, other: Any) -> Event:
        """Return the event `self >= other`. Pass it to `P` for its probability."""
        return Event(left=self, op=">=", right=other)
