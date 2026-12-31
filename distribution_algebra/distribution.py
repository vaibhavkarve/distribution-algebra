#!/usr/bin/env python3
"""This module defines abstract classes for statistical distributions.

We define 2 types of distributions. The first is
`UnivariateDistribution`. Most named statistical distributions we
learn about in a statistics course (Normal, Beta, Uniform, etc.) can
be thought of as instances of `UnivariateDistribution`.

Second, we define a statistical distribution whose parameter might not
be known. Such a distribution is tracked by keeping around a really
large sample. We name this a `VectorizedDistribution`. It is the fallback for
combinations with no exact rule, since any operation can be applied to a sample,
value by value. A sum or difference of independent variables with no closed form
is a `NumericSum`, which keeps a sample for further operations but computes its
own probabilities on a grid.

Independence:
   Each distribution object is one random variable, and different objects
   are *independent*. `Normal(mean=0, var=1) + Normal(mean=0, var=1)` is the sum
   of two independent draws, so it has variance 2. Two distinct but equal
   objects, such as `Normal(mean=0, var=1)` written twice, are independent.

   A variable used more than once is the same random variable every time,
   including when it is reused through intermediate results: `X + X` is
   `2 * X`, `X * X` is `X ** 2`, `X - X` is always 0, `(X + 1) + X` is
   `2 * X + 1` and `(2 * X) - X` is `X`. Every result remembers which variables
   it was built from. When both operands of an operation share a variable, the
   result is computed by sampling, with every shared variable drawn once, unless
   there is a closed form, such as `X / (X + Y)` being a Beta for Gammas `X` and
   `Y` with the same scale. Otherwise each operation keeps its exact closed form.

   A truncated distribution (see `truncate`) is a new variable, independent
   of the one it was truncated from.

"""

import copy
import functools
import operator
import warnings
import weakref
from abc import abstractmethod
from collections.abc import Callable
from contextvars import ContextVar
from math import isclose
from typing import Any, ClassVar, Generic, Literal, TypeAlias, TypeVar, get_args

import attr
import numpy as np
from numpy.typing import NDArray

from distribution_algebra.algebra import Algebra
from distribution_algebra.config import Config, RngLike
from distribution_algebra.event import Event

T_in = TypeVar("T_in", np.float64, np.int_)


def _check_quantile(q: float) -> None:
    """Raise ValueError unless `q` is a probability in [0, 1]."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile must be in [0, 1], got {q}.")


def _tail(level: float) -> float:
    """Return the probability in each tail of a central interval of the given `level`.

    Raises:
       ValueError: if `level` is outside (0, 1).
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"Interval level must be in (0, 1), got {level}.")
    return (1.0 - level) / 2.0


@attr.frozen(kw_only=True)
class VectorizedDistribution(Algebra, Generic[T_in]):
    """A Vectorized form of a probability distribution.

    This is what a combination with no exact rule becomes: a product, a quotient, most
    functions, and any expression that uses a variable more than once without a closed
    form. `NumericSum` is a subclass that computes sums of independent variables more
    accurately.

    Params:
       sample: the sample-vector used in lieu of a closed-form expression for
          the distribution.
       is_continuous: used to track if the distribution is continuous or discrete.

    Other Params: Implementation details
       * We use `attr.frozen` in this definition because it supports validation and
         immutability.
       * We use `attr.frozen` to enforce immutability of each instance of this class.
         To modify the class or its sample-attribute, the user must define a new
         instance (or use `attr.evolve`) instead of modifying an existing one.
       * `sample` is chosen to be a numpy array to leverage the fast, vectorized
         operations enabled by numpy's C API.

    """

    sample: NDArray[T_in] = attr.field(eq=attr.cmp_using(eq=np.array_equal))
    is_continuous: bool = attr.field(repr=False)

    @is_continuous.validator
    def check_is_continuous(
        self, _: Literal["is_continuous"], is_continuous_value: bool
    ) -> None:
        """Check that `is_continuous` matches the dtype of `sample`.

        Raises:
           ValueError: if an integer sample is marked continuous, or a float sample
              is marked discrete.
           TypeError: if the sample is neither integer nor float. ty cannot catch
              this, because numpy arrays do not carry their dtype in their static type.
        """
        match self.sample.dtype:
            case np.int_ if is_continuous_value:
                raise ValueError("An integer sample must have is_continuous=False.")
            case np.float64 if not is_continuous_value:
                raise ValueError("A float sample must have is_continuous=True.")
            case np.int_ | np.float64:
                pass
            case _:
                raise TypeError(
                    f"Encountered unknown type {self.sample.dtype} in VectorizedDistribution."
                )

    def __eq__(self, other: Any) -> Any:
        """Return True if `other` is a sample with the same entries and continuity.

        Comparing with a number gives an `Event` instead (see `distribution_algebra.P`).
        """
        match other:
            case VectorizedDistribution():
                return self.is_continuous == other.is_continuous and bool(
                    np.array_equal(self.sample, other.sample)
                )
            case _:
                return NotImplemented

    @property
    def mean(self) -> np.float64:
        """Mean of the distribution, defined as the mean of the sample.

        Returns:
           mean of the distribution, defined as the mean of the sample.
        """
        return np.float64(self.sample.mean())

    @property
    def var(self) -> np.float64:
        """Variance of the distribution, defined as the variance of the sample.

        Returns:
           variance of the distribution, defined as the variance of the sample.
        """
        return np.float64(self.sample.var())

    @property
    def std(self) -> np.float64:
        """Standard deviation of the distribution, defined as that of the sample.

        Returns:
           square root of `var`.
        """
        return np.float64(self.sample.std())

    @property
    def median(self) -> np.float64:
        """Median of the distribution, defined as the median of the sample."""
        return np.float64(np.median(self.sample))

    def quantile(self, q: float) -> np.float64:
        """Return the `q`-th quantile of the sample.

        Params:
           q: probability in the closed interval [0, 1]. For example 0.5 gives the
              median and 0.95 gives the value below which 95% of the sample lies.

        Raises:
           ValueError: if `q` is outside [0, 1].
        """
        _check_quantile(q)
        return np.float64(np.quantile(self.sample, q))

    def ci(self, level: float = 0.95) -> tuple[np.float64, np.float64]:
        """Return the central (equal-tailed) interval holding `level` of the sample.

        For `level=0.95` this is the pair of 2.5% and 97.5% quantiles, so 95% of the
        sample lies between them.

        Params:
           level: coverage probability in the open interval (0, 1).

        Raises:
           ValueError: if `level` is outside (0, 1).
        """
        tail = _tail(level)
        low, high = np.quantile(self.sample, [tail, 1.0 - tail])
        return np.float64(low), np.float64(high)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the empirical cumulative distribution function $P(X \le x)$ at each point of `x`.

        This is the share of the sample that is at most `x`.

        Params:
           x: a number or an array of points.
        """
        sample = np.sort(self.sample)
        points = np.asarray(x, dtype=np.float64)
        return np.searchsorted(sample, points, side="right") / len(sample)

    def _combine(self, function: Callable[[NDArray[Any], Any], NDArray[Any]], other: Any) -> Any:
        """Return `function` of `self` and `other`, or `NotImplemented` for any other type.

        `other` is a sample or a number. The result is continuous if either side is.
        """
        if not isinstance(other, VectorizedDistribution | float | int):
            return NotImplemented
        return self._elementwise(function, other)

    def __add__(self, other: Any) -> Any:
        """Return the left-sum of a VectorDistribution with any other type.

        Types:
           - `VectorizedDistribution + VectorizedDistribution`: the result is also a
             vectorized-distribution whose samples parameter is the element-wise sum
             of the sample parameters of the summands.
           - `VectorizedDistribution + Number`: the result is a vectorized-distribution
             whose sample values have been shifted.
        """
        return self._combine(np.add, other)

    def __mul__(self, other: Any) -> Any:
        """Return the left-product of a VectorDistribution with any other type.

        Types:
           - `VectorizedDistribution * VectorizedDistribution`: the result is also a
             vectorized-distribution whose samples parameter is the element-wise product
             of the sample parameters of the multiplicands.
           - `VectorizedDistribution * Number`: the result is a vectorized-distribution
             whose sample values have been scaled.
        """
        return self._combine(np.multiply, other)

    def __sub__(self, other: Any) -> Any:
        """Return the left-difference of a VectorDistribution with any other type.

        Types:
           - `VectorizedDistribution - VectorizedDistribution`: the result is also a
             vectorized-distribution whose samples parameter is the element-wise difference
             of the sample parameters of the arguments.
           - `VectorizedDistribution - Number`: the result is a vectorized-distribution
             whose sample values have been shifted.
        """
        return self._combine(np.subtract, other)

    def __pow__(self, other: Any) -> Any:
        """Return the left-power of a VectorDistribution with any other type.

        Types:
           - `VectorizedDistribution ** VectorizedDistribution`: the result is also a
             vectorized-distribution. Result's i'th sample entry is
             `self.sample[i] ** other.sample[i]`.
           - `VectorizedDistribution - Number`: the result is a vectorized-distribution.
             Result's i'th sample entry is `self.sample[i] ** other`.

        Warns:
           - UserWarning: if computing `VectorizedDistribution ** (VectorizedDistribution | Number)`
             would result in raising a negative number to any power. A whole-number
             constant power of a negative number, such as a square, is well defined and
             does not warn.
           - UserWarning: if computing `VectorizedDistribution ** (VectorizedDistribution | Number)`
             would result in a `0 ** 0` computation.
        """
        match other:
            case VectorizedDistribution():
                if (self.sample < 0).any():
                    warnings.warn("All entries in base array should be positive.", stacklevel=2)
                if (other.sample == 0).any() and (self.sample == 0).any():
                    warnings.warn(
                        "Attempting to compute 0**0 during (base array)**(other array) computation.",
                        stacklevel=2,
                    )
                return VectorizedDistribution(
                    sample=self.sample**other.sample,
                    is_continuous=self.is_continuous or other.is_continuous,
                )
            case float() | int():
                # A negative base is fine for a whole-number power, such as a square.
                if (self.sample < 0).any() and not float(other).is_integer():
                    warnings.warn("All entries in base array should be positive.", stacklevel=2)
                if not other and (self.sample == 0).any():
                    warnings.warn(
                        "Attempting to compute 0**0 during (base array)**other computation.",
                        stacklevel=2,
                    )
                return VectorizedDistribution(
                    sample=self.sample**other,
                    is_continuous=self.is_continuous or isinstance(other, float),
                )
            case _:
                return NotImplemented

    def __truediv__(self, other: Any) -> Any:
        """Return the left-division of a VectorDistribution with any other type.

        Types:
           - `VectorizedDistribution / VectorizedDistribution`: the result is also a
             vectorized-distribution whose sample parameter is the element-wise ratio
             of the sample parameters of the arguments.
           - `VectorizedDistribution / Number`: the result is a vectorized-distribution
             whose sample parameter has been scaled down.

        Raises:
           - ZeroDivisionError: if the number is zero.

        Warns:
           - UserWarning: if any entry of a `VectorizedDistribution` denominator is zero.
        """
        match other:
            case VectorizedDistribution():
                if (other.sample == 0).any():
                    warnings.warn(
                        "All entries in denominator array should be non-zero.", stacklevel=2
                    )
                return VectorizedDistribution(
                    sample=self.sample / other.sample, is_continuous=True
                )
            case float() | int():
                return VectorizedDistribution(
                    sample=self.sample / other, is_continuous=True
                )
            case _:
                return NotImplemented

    def __rtruediv__(self, other: Any) -> Any:
        """Return the right-division `other / self` of a number by a VectorizedDistribution.

        Types:
           - `Number / VectorizedDistribution`: the result is a vectorized-distribution
             whose i'th sample entry is `other / self.sample[i]`.

        Warns:
           - UserWarning: if any entry of the sample is zero.
        """
        match other:
            case VectorizedDistribution():
                return other / self
            case _:
                if (self.sample == 0).any():
                    warnings.warn(
                        "All entries in denominator array should be non-zero.", stacklevel=2
                    )
                return VectorizedDistribution(
                    sample=other / self.sample, is_continuous=True
                )

    def __rpow__(self, other: Any) -> Any:
        """Return the right-power `other ** self` of a number and a VectorizedDistribution.

        Types:
           - `Number ** VectorizedDistribution`: the result is a vectorized-distribution
             whose i'th sample entry is `other ** self.sample[i]`.

        Warns:
           - UserWarning: if the base `other` is negative.
           - UserWarning: if the computation would involve `0 ** 0`.
        """
        match other:
            case VectorizedDistribution():
                return other ** self
            case _:
                if other < 0:
                    warnings.warn("Base should be positive.", stacklevel=2)
                if not other and (self.sample == 0).any():
                    warnings.warn(
                        "Attempting to compute 0**0 during other**(exponent array) computation.",
                        stacklevel=2,
                    )
                base: float | int = other
                if not self.is_continuous and (self.sample < 0).any():
                    # numpy refuses integer bases with negative integer exponents.
                    base = float(other)
                return VectorizedDistribution(
                    sample=base**self.sample,
                    is_continuous=self.is_continuous or isinstance(base, float),
                )

    def __neg__(self) -> Any:
        """Return the negative of a VectorizedDistribution.

        Returns:
           (VectorizedDistribution): A VectorizedDistribution whose sample entries are the
              negative of the original's.
        """
        return VectorizedDistribution(sample=-self.sample,
                                      is_continuous=self.is_continuous)

    def __abs__(self) -> Any:
        """Return the absolute value of a VectorizedDistribution, computed on every sample value."""
        return VectorizedDistribution(sample=np.abs(self.sample), is_continuous=self.is_continuous)

    def _apply(self, function: Callable[[NDArray[Any]], NDArray[np.float64]]) -> Any:
        """Return the continuous distribution of `function` applied to every sample value."""
        return VectorizedDistribution(
            sample=function(self.sample.astype(np.float64)), is_continuous=True
        )

    def _exp(self) -> Any:
        """Return `exp(self)`, computed on every sample value."""
        return self._apply(np.exp)

    def _log(self) -> Any:
        """Return `log(self)`, computed on every sample value.

        Raises:
           ValueError: if any sample value is zero or negative.
        """
        if (self.sample <= 0).any():
            raise ValueError("log needs a positive variable, but the sample has values <= 0.")
        return self._apply(np.log)

    def _sin(self) -> Any:
        """Return `sin(self)`, computed on every sample value."""
        return self._apply(np.sin)

    def _cos(self) -> Any:
        """Return `cos(self)`, computed on every sample value."""
        return self._apply(np.cos)

    def _elementwise(
        self, function: Callable[[NDArray[Any], Any], NDArray[Any]], other: Any
    ) -> Any:
        """Return `function` of `self` and `other` (a sample or a number), value by value."""
        match other:
            case VectorizedDistribution():
                return VectorizedDistribution(
                    sample=function(self.sample, other.sample),
                    is_continuous=self.is_continuous or other.is_continuous,
                )
            case _:
                return VectorizedDistribution(
                    sample=function(self.sample, other),
                    is_continuous=self.is_continuous or isinstance(other, float),
                )

    def _minimum(self, other: Any) -> Any:
        """Return the smaller of `self` and `other` (a sample or a number), value by value."""
        return self._elementwise(np.minimum, other)

    def _maximum(self, other: Any) -> Any:
        """Return the larger of `self` and `other` (a sample or a number), value by value."""
        return self._elementwise(np.maximum, other)


_TRACKED_MARKER = "_tracks_dependence"

_BINARY_OPERATORS: tuple[str, ...] = (
    "__add__",
    "__sub__",
    "__mul__",
    "__truediv__",
    "__pow__",
)
_REFLECTED_OPERATORS: tuple[str, ...] = (
    "__radd__",
    "__rsub__",
    "__rmul__",
    "__rtruediv__",
    "__rpow__",
)
# Functions such as `exp(X)` and `minimum(X, Y)`. `distribution_algebra.functions`
# calls these methods, so they are tracked like the operators.
_FUNCTIONS: tuple[str, ...] = ("_exp", "_log", "_sin", "_cos", "_minimum", "_maximum")
_TRACKED_OPERATORS: tuple[str, ...] = (
    *_BINARY_OPERATORS,
    *_REFLECTED_OPERATORS,
    "__neg__",
    "__abs__",
    *_FUNCTIONS,
)
# For each operator, the constant that leaves its left operand unchanged: `X + 0`,
# `0 + X`, `X - 0`, `X * 1`, `1 * X`, `X / 1` and `X ** 1` are all just `X`.
_IDENTITY_ELEMENTS: dict[str, int] = {
    "__add__": 0,
    "__radd__": 0,
    "__sub__": 0,
    "__mul__": 1,
    "__rmul__": 1,
    "__truediv__": 1,
    "__pow__": 1,
}


def _equality_event(method: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
    """Wrap `__eq__` so that comparing a distribution with a number gives an `Event`.

    Comparing with anything else, such as another distribution, is unchanged.
    """

    @functools.wraps(method)
    def wrapper(self: Any, other: Any) -> Any:
        """Return the event `self == other` for a number, else what `method` returns."""
        if _is_number(other) or isinstance(other, np.integer):
            return Event(left=self, op="==", right=other)
        return method(self, other)

    setattr(wrapper, _TRACKED_MARKER, True)
    return wrapper


def _is_identity(op_name: str, other: Any) -> bool:
    """Return True if `X op other` is `X` itself, such as `X + 0` or `X * 1`."""
    return _is_number(other) and op_name in _IDENTITY_ELEMENTS and other == _IDENTITY_ELEMENTS[op_name]


@attr.frozen
class _Node:
    """How a distribution was computed: an operator applied to operands.

    Params:
       op_name: the operator's method name, such as `"__add__"` or `"__neg__"`.
       operands: the operator's arguments, `self` first. Each one is a `_Node`
          for a computed distribution, the distribution itself for a base variable
          (one that no operator produced), or a plain number.
       leaves: `id`s of the base variables that the result depends on.
       law: what the result's distribution is known to be, independently of its
          history: a named distribution, or the `_Node` of a sum of independent
          terms (see `NumericSum`). None when it is only known through a sample.

    Note:
       This class is for internal use only.
    """

    op_name: str
    operands: tuple[Any, ...]
    leaves: frozenset[int]
    law: Any = None


# Maps `id(distribution)` to the `_Node` recording how it was computed. Keyed by
# identity, because equal but distinct distributions are independent variables.
_LINEAGE: dict[int, _Node] = {}

# True while `_evaluate_jointly` is running, so operators it applies to raw samples
# are neither redirected nor recorded.
_EVALUATING: ContextVar[bool] = ContextVar("_EVALUATING", default=False)


# Maps `id(distribution)` to the `id`s of the base variables whose values were
# conditioned on when it was made by `given`. Combining it with one of those variables
# would treat them as independent when they are not, so that is refused.
_CONDITIONED_ON: dict[int, frozenset[int]] = {}


def _is_distribution(value: Any) -> bool:
    """Return True if `value` is a named or vectorized distribution."""
    return isinstance(value, UnivariateDistribution | VectorizedDistribution)


def _ref(value: Any) -> Any:
    """Return what a `_Node` stores for `value`: its own node, the variable itself, or the number."""
    if _is_distribution(value):
        return _LINEAGE.get(id(value), value)
    return value


def _leaves(value: Any) -> frozenset[int]:
    """Return the `id`s of the base variables that `value` depends on (none for a number)."""
    match _ref(value):
        case _Node() as node:
            return node.leaves
        case ref if _is_distribution(ref):
            return frozenset({id(ref)})
        case _:
            return frozenset()


def _forget(key: int) -> None:
    """Drop the lineage of a distribution that has been garbage-collected."""
    _LINEAGE.pop(key, None)
    _CONDITIONED_ON.pop(key, None)


def _conditioned_on(value: Any) -> frozenset[int]:
    """Return the `id`s of the base variables that `value` was conditioned on (none for a number)."""
    return _CONDITIONED_ON.get(id(value), frozenset()) if _is_distribution(value) else frozenset()


def _mark_conditioned(result: Any, involved: tuple[Any, ...]) -> None:
    """Remember that `result` was made by conditioning on events about `involved`.

    Args:
       result: the conditioned distribution.
       involved: the conditioned variables and everything the events compare.
    """
    leaves = frozenset().union(*(_leaves(value) | _conditioned_on(value) for value in involved))
    key = id(result)
    weakref.finalize(result, _forget, key)
    _CONDITIONED_ON[key] = leaves


def _check_not_conditioned_together(left: Any, right: Any) -> None:
    """Raise if one operand was conditioned on a variable that the other one is built from.

    Raises:
       ValueError: always, when that is the case.
    """
    if _conditioned_on(left) & _leaves(right) or _conditioned_on(right) & _leaves(left):
        raise ValueError(
            "One operand was conditioned on an event involving a variable that the other "
            "is built from, so they are no longer independent and cannot be combined "
            "separately. Condition them together: `x, y = given((x, y), event)`."
        )


def _law_of(result: Any) -> Any:
    """Return the `law` of a computed distribution (see `_Node`)."""
    from distribution_algebra.numeric import NumericSum  # noqa: PLC0415 (circular import)

    match result:
        case UnivariateDistribution():
            return copy.copy(result)  # A copy, so that the node does not keep `result` alive.
        case NumericSum():
            return result.source
        case _:
            return None


def _is_term(value: Any) -> bool:
    """Return True if `value` can be a term of a numeric sum: its distribution is known.

    That takes an exact cdf and quantile, a mean and a variance, or a sum of such terms.
    """
    match _ref(value):
        case _Node(law=law):
            ref = law
        case ref:
            pass
    match ref:
        case _Node():
            return True
        case UnivariateDistribution():
            kind = type(ref)
            return kind._has_exact_ppf() and hasattr(kind, "mean") and hasattr(kind, "var")
        case _:
            return False


def _is_constant(value: Any) -> bool:
    """Return True for a Python or numpy number."""
    return _is_number(value) or isinstance(value, np.integer)


def _as_numeric_sum(result: Any, op_name: str, operands: tuple[Any, ...]) -> Any:
    """Return `result` as a `NumericSum` when it is a linear function of independent terms.

    Only called for operands that share no variable. Anything but a plain sample
    is returned unchanged.
    """
    from distribution_algebra.numeric import NumericSum  # noqa: PLC0415 (circular import)

    if type(result) is not VectorizedDistribution:
        return result
    match op_name:
        case "__add__" | "__sub__" | "__neg__":
            linear = all(_is_constant(x) or _is_term(x) for x in operands)
        case "__mul__" | "__truediv__":
            # `X * 0` is a constant, not a term.
            linear = _is_term(operands[0]) and _is_constant(operands[1]) and operands[1] != 0
        case _:
            linear = False
    if not linear:
        return result
    refs = tuple(_ref(operand) for operand in operands)
    leaves = frozenset().union(*(_leaves(operand) for operand in operands))
    return NumericSum(
        sample=result.sample,
        is_continuous=result.is_continuous,
        source=_Node(op_name=op_name, operands=refs, leaves=leaves),
    )


def _linear_terms(source: _Node) -> tuple[list[tuple[float, Any]], float]:
    """Return the terms `(a, X)` and the constant `b` of a `NumericSum`'s `source`.

    The sum is `sum(a * X) + b`, where every `X` is a named distribution and
    independent of the others. Walks with a stack, so long sums are fine.
    """
    terms: list[tuple[float, Any]] = []
    shift = 0.0
    stack: list[tuple[float, Any]] = [(1.0, source)]
    top = True
    while stack:
        factor, ref = stack.pop()
        if isinstance(ref, _Node) and not top:
            ref = ref.law
        top = False
        match ref:
            case _Node(op_name="__neg__", operands=(inner,)):
                stack.append((-factor, inner))
            case _Node(op_name="__mul__", operands=(inner, number)):
                stack.append((factor * float(number), inner))
            case _Node(op_name="__truediv__", operands=(inner, number)):
                stack.append((factor / float(number), inner))
            case _Node(op_name=op_name, operands=(left, right)):
                sign = -1.0 if op_name == "__sub__" else 1.0
                stack.append((factor * sign, right))
                stack.append((factor, left))
            case UnivariateDistribution():
                terms.append((factor, ref))
            case _:
                shift += factor * float(ref)
    return terms, shift


def _record(result: Any, op_name: str, operands: tuple[Any, ...]) -> None:
    """Remember that `result` is `op_name` applied to `operands`.

    Nothing is recorded when the operator returned something other than a new
    distribution (such as `NotImplemented`, or one of its own operands unchanged).
    """
    if not _is_distribution(result) or any(result is operand for operand in operands):
        return
    refs = tuple(_ref(operand) for operand in operands)
    leaves = frozenset().union(*(_leaves(operand) for operand in operands))
    key = id(result)
    if key not in _LINEAGE and key not in _CONDITIONED_ON:
        weakref.finalize(result, _forget, key)
    _LINEAGE[key] = _Node(op_name=op_name, operands=refs, leaves=leaves, law=_law_of(result))
    conditioned = frozenset().union(*(_conditioned_on(operand) for operand in operands))
    if conditioned:
        _CONDITIONED_ON[key] = conditioned


# How deep `_affine` looks into an expression before giving up. Folded results
# are recorded as one operation, so real chains stay shallow.
_MAX_FOLD_DEPTH = 32


def _is_number(value: Any) -> bool:
    """Return True for an int or float, but not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _affine(ref: Any, depth: int = 0) -> tuple[float, float, Any] | None:
    """Return `(a, b, X)` if the stored operand `ref` is `a * X + b` for one named variable `X`.

    Recognizes a named base variable itself, and negating, scaling, shifting,
    adding and subtracting such expressions in the same variable. Returns None
    for anything else.
    """
    if depth > _MAX_FOLD_DEPTH:
        return None
    match ref:
        case UnivariateDistribution():
            return 1.0, 0.0, ref
        case _Node(op_name="__neg__", operands=(inner,)):
            match _affine(inner, depth + 1):
                case (a, b, base):
                    return -a, -b, base
        case _Node(op_name=op_name, operands=(inner, number)) if _is_number(number):
            match op_name, _affine(inner, depth + 1):
                case ("__mul__" | "__rmul__", (a, b, base)):
                    return a * number, b * number, base
                case ("__truediv__", (a, b, base)) if number != 0:
                    return a / number, b / number, base
                case ("__add__" | "__radd__", (a, b, base)):
                    return a, b + number, base
                case ("__sub__", (a, b, base)):
                    return a, b - number, base
                case ("__rsub__", (a, b, base)):
                    return -a, number - b, base
        case _Node(op_name="__add__" | "__sub__" as op_name, operands=(left, right)):
            match _affine(left, depth + 1), _affine(right, depth + 1):
                case (a1, b1, base), (a2, b2, other_base) if base is other_base:
                    sign = 1 if op_name == "__add__" else -1
                    return a1 + sign * a2, b1 + sign * b2, base
    return None


def _as_gamma(ref: Any, depth: int = 0) -> Any:
    """Return the stored operand `ref` as a `Gamma`, or None if it is not one.

    Recognizes a named `Gamma` or `ChiSquared`, and one scaled by a positive number
    (`ChiSquared(k) / k`, `2 * Gamma(...)`), since those scalings are Gamma again.
    """
    from distribution_algebra.chisquared import ChiSquared  # noqa: PLC0415 (circular import)
    from distribution_algebra.gamma import Gamma  # noqa: PLC0415 (circular import)

    if depth > _MAX_FOLD_DEPTH:
        return None
    match ref:
        case Gamma():
            return ref
        case ChiSquared():
            return ref.to_gamma()
        case _Node(op_name=op_name, operands=(inner, number)) if (
            _is_number(number) and number > 0 and op_name in ("__mul__", "__rmul__", "__truediv__")
        ):
            gamma = _as_gamma(inner, depth + 1)
            if gamma is None:
                return None
            factor = 1 / number if op_name == "__truediv__" else number
            return Gamma(shape=gamma.shape, scale=gamma.scale * factor)
    return None


def gamma_under_square_root(value: Any) -> Any:
    """Return the `Gamma` `G` when `value` was computed as `G ** 0.5`, else None.

    `G` may be a `Gamma`, a `ChiSquared`, or one of those multiplied or divided by a
    positive number. Used for the rule `Normal / sqrt(Gamma)` = Student's t.
    """
    match _ref(value):
        case _Node(op_name="__pow__", operands=(inner, power)) if (
            _is_number(power) and power == 0.5
        ):
            return _as_gamma(inner)
    return None


def _tidy(number: float) -> float | int:
    """Return `number` as an int when it is a whole number, so integer rules still apply."""
    return int(number) if float(number).is_integer() else number


def _fold_linear(op_name: str, left: Any, right: Any) -> Any:
    """Return `left op right` as `a * X + b` when both sides are affine in one named variable `X`.

    This keeps closed forms for sums such as `X + X + X` (`3 * X`), `2 * X + X`
    and `(X + 1) + X` (`2 * X + 1`), which would otherwise be computed from a
    shared sample. Returns None when the operands are not both affine in the same
    named variable, or when the variable cancels out (`X - X`).
    """
    if op_name not in ("__add__", "__sub__"):
        return None
    match _affine(_ref(left)), _affine(_ref(right)):
        case (a1, b1, base), (a2, b2, other_base) if base is other_base:
            sign = 1 if op_name == "__add__" else -1
            a, b = a1 + sign * a2, b1 + sign * b2
        case _:
            return None
    if a == 0:
        return None
    return base * _tidy(a) + _tidy(b)


# A linear form in independent Normal variables: the coefficient of each (by `id`),
# the constant term, and the variables themselves.
_NormalForm: TypeAlias = tuple[dict[int, float], float, dict[int, Any]]


def _scaled_form(form: _NormalForm | None, factor: float, shift: float = 0.0) -> _NormalForm | None:
    """Return `factor * form + shift`, or None when `form` is None."""
    if form is None:
        return None
    coeffs, const, leaves = form
    return {key: factor * coeff for key, coeff in coeffs.items()}, factor * const + shift, leaves


def _added_forms(
    first: _NormalForm | None, second: _NormalForm | None, sign: float
) -> _NormalForm | None:
    """Return `first + sign * second`, or None when either is None."""
    if first is None or second is None:
        return None
    coeffs = dict(first[0])
    for key, coeff in second[0].items():
        coeffs[key] = coeffs.get(key, 0.0) + sign * coeff
    return coeffs, first[1] + sign * second[1], {**first[2], **second[2]}


def _normal_form(ref: Any, depth: int = 0) -> _NormalForm | None:
    """Return the stored operand `ref` as `c0 + sum(ck * Zk)` for independent Normals `Zk`.

    Recognizes a named Normal itself, and negating, scaling by a number, shifting
    by a number, adding and subtracting such expressions. Returns None for
    anything else.
    """
    from distribution_algebra.normal import Normal  # noqa: PLC0415 (circular import)

    if depth > _MAX_FOLD_DEPTH:
        return None
    match ref:
        case Normal():
            return {id(ref): 1.0}, 0.0, {id(ref): ref}
        case _Node(op_name="__neg__", operands=(inner,)):
            return _scaled_form(_normal_form(inner, depth + 1), -1.0)
        case _Node(op_name=op_name, operands=(inner, number)) if _is_number(number):
            form = _normal_form(inner, depth + 1)
            match op_name:
                case "__mul__" | "__rmul__":
                    return _scaled_form(form, number)
                case "__truediv__":
                    return _scaled_form(form, 1 / number)
                case "__add__" | "__radd__":
                    return _scaled_form(form, 1.0, number)
                case "__sub__":
                    return _scaled_form(form, 1.0, -number)
                case "__rsub__":
                    return _scaled_form(form, -1.0, number)
        case _Node(op_name="__add__" | "__sub__" as op_name, operands=(left, right)):
            sign = 1.0 if op_name == "__add__" else -1.0
            return _added_forms(
                _normal_form(left, depth + 1), _normal_form(right, depth + 1), sign
            )
    return None


def _form_cov(first: _NormalForm, second: _NormalForm) -> float:
    """Return the covariance of two linear forms in independent Normal variables."""
    return sum(
        coeff * second[0].get(key, 0.0) * first[2][key].var for key, coeff in first[0].items()
    )


def _form_mean(form: _NormalForm) -> float:
    """Return the mean of a linear form in independent Normal variables."""
    coeffs, const, leaves = form
    return const + sum(coeff * leaves[key].mean for key, coeff in coeffs.items())


def _fold_normal(op_name: str, left: Any, right: Any) -> Any:
    """Return `left op right` as one Normal when both sides are linear in Normal variables.

    This is what keeps correlated Normals exact: `X` and `Y = X + Z` share the draw
    of `X`, but `X + Y` is still a Normal, with variance
    `Var(X) + Var(Y) + 2 Cov(X, Y)`. Returns None when either operand is not a
    linear form in Normals, or when the result would have no variance.
    """
    from distribution_algebra.normal import Normal  # noqa: PLC0415 (circular import)

    if op_name not in ("__add__", "__sub__"):
        return None
    first, second = _normal_form(_ref(left)), _normal_form(_ref(right))
    form = _added_forms(first, second, 1.0 if op_name == "__add__" else -1.0)
    if form is None:
        return None
    var = _form_cov(form, form)
    if var == 0:
        return None
    return Normal(mean=_form_mean(form), var=var)


def _gamma_term(ref: Any) -> Any:
    """Return the `Gamma` that the stored operand `ref` is distributed as, or None.

    Besides what `_as_gamma` recognizes, this takes any result known to be a Gamma,
    such as the square of a centered Normal, and a Weibull with shape 1.
    """
    from distribution_algebra.gamma import Gamma  # noqa: PLC0415 (circular import)
    from distribution_algebra.weibull import Weibull  # noqa: PLC0415 (circular import)

    scaled = _as_gamma(ref)
    if scaled is not None:
        return scaled
    law = ref.law if isinstance(ref, _Node) else ref
    match law:
        case Weibull(shape=1, scale=scale):
            return Gamma(shape=1.0, scale=scale)
    return _as_gamma(law)


def _summands(ref: Any) -> list[Any]:
    """Return the stored operands that add up to `ref`, or `[ref]` if it is not a sum.

    Walks with a stack, so long sums are fine.
    """
    terms: list[Any] = []
    stack = [ref]
    while stack:
        match stack.pop():
            case _Node(op_name="__add__", operands=(left, right)):
                stack.extend((right, left))
            case term:
                terms.append(term)
    return terms


def _fold_beta(op_name: str, left: Any, right: Any) -> Any:
    """Return `left / right` as a Beta when it is a share of a sum of Gammas.

    That is `S / (S + T)`, where `S` and `T` are sums of independent Gammas with one
    common scale: it is `Beta(a, b)`, with `a` and `b` the total shapes of `S` and `T`.
    Returns None for anything else.
    """
    from distribution_algebra.beta import Beta  # noqa: PLC0415 (circular import)

    if op_name != "__truediv__":
        return None
    part, whole = _summands(_ref(left)), _summands(_ref(right))
    part_ids = {id(term) for term in part}
    rest = [term for term in whole if id(term) not in part_ids]
    # Every term of `left` has to be a term of `right`, with others left over.
    if not rest or len(rest) + len(part) != len(whole):
        return None
    seen: set[int] = set()
    for term in whole:
        leaves = _leaves(term)
        if seen & leaves:  # Terms that share a variable are not independent.
            return None
        seen |= leaves
    gammas = {id(term): _gamma_term(term) for term in whole}
    if None in gammas.values() or len({gamma.scale for gamma in gammas.values()}) != 1:
        return None
    return Beta(
        alpha=sum(gammas[id(term)].shape for term in part),
        beta=sum(gammas[id(term)].shape for term in rest),
    )


def _evaluate_refs(
    roots: tuple[Any, ...], size: int, leaf_values: dict[int, Any] | None = None
) -> tuple[Any, ...]:
    """Return the vectorized value of each stored operand in `roots`, from one shared draw.

    Each base variable is drawn once (`size` values), or taken from `leaf_values`
    (keyed by `id`) when it is given there, and every expression that uses it is
    computed from that one value. Base variables that are already vectorized use
    their own sample.
    """
    values: dict[int, Any] = {} if leaf_values is None else dict(leaf_values)

    def evaluate(root: Any) -> Any:
        """Return the vectorized value of a stored operand, reusing earlier results.

        Walks the expression with an explicit stack rather than recursion, so that
        long chains such as a sum of thousands of terms do not hit Python's
        recursion limit.
        """
        stack = [root]
        while stack:
            ref = stack[-1]
            match ref:
                case _Node() if id(ref) not in values:
                    pending = [
                        operand
                        for operand in ref.operands
                        if isinstance(operand, _Node | UnivariateDistribution)
                        and id(operand) not in values
                    ]
                    if pending:
                        stack.extend(pending)
                        continue
                    args = tuple(values.get(id(operand), operand) for operand in ref.operands)
                    values[id(ref)] = getattr(args[0], ref.op_name)(*args[1:])
                case UnivariateDistribution() if id(ref) not in values:
                    values[id(ref)] = ref.to_vectorized(size=size)
                case _:
                    # Already computed, a vectorized base variable, or a number.
                    pass
            stack.pop()
        return values.get(id(root), root)

    token = _EVALUATING.set(True)
    try:
        return tuple(evaluate(root) for root in roots)
    finally:
        _EVALUATING.reset(token)


def _sample_size(operands: tuple[Any, ...]) -> int:
    """Return the size of a vectorized base variable's sample, else `Config.sample_size`."""
    sizes = [
        len(leaf.sample)
        for leaf in _base_variables(operands)
        if isinstance(leaf, VectorizedDistribution)
    ]
    return sizes[0] if sizes else Config.sample_size


def _evaluate_jointly(op_name: str, operands: tuple[Any, ...]) -> Any:
    """Compute `op_name` on `operands` from one shared draw of every base variable.

    Each base variable is drawn once, and every expression that uses it is computed
    from that one draw, so a variable appearing on both sides is one random variable.
    Base variables that are already vectorized use their own sample.
    """
    args = _evaluate_refs(
        tuple(_ref(operand) for operand in operands), _sample_size(operands)
    )
    token = _EVALUATING.set(True)
    try:
        return getattr(args[0], op_name)(*args[1:])
    finally:
        _EVALUATING.reset(token)


def _base_variables(operands: tuple[Any, ...]) -> list[Any]:
    """Return every base variable reachable from `operands`, each once."""
    seen: dict[int, Any] = {}
    stack = [_ref(operand) for operand in operands]
    while stack:
        match stack.pop():
            case _Node() as node:
                stack.extend(node.operands)
            case ref if _is_distribution(ref):
                seen[id(ref)] = ref
            case _:
                pass
    return list(seen.values())


def _tracked(op_name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an operator so that a variable used more than once is one random variable.

    The wrapped operator:

    * returns `X` itself for an identity such as `X + 0` or `X * 1`;
    * computes `X op X` (the same object on both sides) as a function of one
      variable, using `_self_op` for named distributions;
    * computes `A op B`, where `A` and `B` were both built from some common variable
      `X`, from one shared draw of every variable involved;
    * otherwise calls `method`, which treats its operands as independent;
    * records how the result was computed, so that later operations can tell what
      it depends on.

    Callers skip methods that are already wrapped (they carry the
    `_TRACKED_MARKER` attribute), so a method is never wrapped twice.

    Note:
       This function is for internal use only.
    """

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any) -> Any:
        """Compute `self op *args`, sharing draws of any variable used more than once."""
        if _EVALUATING.get():
            return method(self, *args)
        if op_name == "__truediv__" and _is_number(args[0]) and args[0] == 0:
            msg = f"cannot divide {self!r} by zero"
            raise ZeroDivisionError(msg)
        if (
            args
            and isinstance(self, UnivariateDistribution)
            and _is_identity(op_name, args[0])
        ):
            # Keep the exact distribution, so that `sum(xs)` (which starts from 0)
            # and `math.prod(xs)` (which starts from 1) stay exact.
            return self
        operands = (self, *args)
        if args and args[0] is not self:
            _check_not_conditioned_together(self, args[0])
        if args and args[0] is self:
            if op_name in _BINARY_OPERATORS and isinstance(self, UnivariateDistribution):
                result = self._self_op(op_name)
            else:
                result = method(self, *args)
        elif args and _leaves(self) & _leaves(args[0]):
            folded = _fold_linear(op_name, self, args[0])
            if folded is not None:
                return folded
            result = _fold_normal(op_name, self, args[0])
            if result is None:
                result = _fold_beta(op_name, self, args[0])
            if result is None:
                result = _evaluate_jointly(op_name, operands)
        else:
            result = _as_numeric_sum(method(self, *args), op_name, operands)
        _record(result, op_name, operands)
        return result

    setattr(wrapper, _TRACKED_MARKER, True)
    return wrapper


def _vectorized(value: Any) -> Any:
    """Return a named distribution as a fresh sample, and anything else unchanged."""
    if isinstance(value, UnivariateDistribution):
        return value.to_vectorized()
    return value


def point_mass(value: int) -> VectorizedDistribution[np.int_]:
    r"""Return a degenerate distribution that always takes the given integer value.

    Used when an operation collapses a named distribution to a constant, such as
    `Normal(...) * 0` or `Lognormal(...) ** 0`, whose result has zero variance and
    so cannot be expressed as the named distribution itself.

    A point mass is discrete ($P(X = \text{value}) = 1$; it has a probability mass function
    but no density), so the result has `is_continuous=False`. Discrete
    distributions store integer samples, so `value` must be an integer.
    """
    return VectorizedDistribution(
        sample=np.full(Config.sample_size, value, dtype=np.int_), is_continuous=False
    )


@attr.frozen(kw_only=True)
class UnivariateDistribution(Algebra, Generic[T_in]):
    """A univariate probability distribution.

    All named distributions defined in this library are subclasses of
    `UnivariateDistribution`. This class can also be used by a user for defining new
    distributions (as subclasses) but beware that the class mandates
    lots of properties and methods be defined for each concrete subclass.

    Params:
       is_continuous: used to track if the distribution is continuous or discrete.

    Other Params: Implementation details
       * If `is_continuous` is set to True, then `T_in` should be a "continuous" type like
         `float` or `numpy.float64`. If it is set to False, then `T_in` should be a discrete
         type like `int` or `numpy.int_`.
       * We set `frozen=True` to enforce immutability of each subclass and each instance of
         this class.
       * We set `unsafe_hash=True` to make this class hashable (it is immutable
         after all).
       * Operators treat every use of one variable in an expression as the same
         random variable, as described in the module docstring. Subclasses get
         this automatically, including for operators they override (see
         `__init_subclass__`).
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Make every operator a subclass defines track the variables it is built from."""
        super().__init_subclass__(**kwargs)
        equals = cls.__dict__.get("__eq__")
        if callable(equals) and not getattr(equals, _TRACKED_MARKER, False):
            cls.__eq__ = _equality_event(equals)  # ty: ignore[invalid-assignment]
        for op_name in _TRACKED_OPERATORS:
            method = cls.__dict__.get(op_name)
            if not callable(method) or getattr(method, _TRACKED_MARKER, False):
                continue
            # Keep the unwrapped method in the class namespace too. With
            # `attr.frozen`, attrs rebuilds the class and repoints each method's
            # zero-argument `super()` at the new class, but it only finds
            # methods that sit directly in the namespace, not inside a wrapper.
            setattr(cls, f"_unwrapped{op_name}", method)
            setattr(cls, op_name, _tracked(op_name, method))

    def _self_op(self, op_name: str) -> Any:
        """Return `self op self`, where both operands are one random variable.

        `X + X` is computed as `X * 2`, so it reuses a subclass's closed form
        for scaling. `X * X` is computed as `X ** 2` when the subclass has its
        own closed form for powers. Every other case is computed element-wise
        on a single vectorized sample.
        """
        match op_name:
            case "__add__":
                return self * 2
            case "__mul__" if type(self).__pow__ is not UnivariateDistribution.__pow__:
                return self**2
            case _:
                sample = self.to_vectorized()
                return getattr(sample, op_name)(sample)

    @property
    def is_continuous(self) -> bool:
        """Return True if the distribution is continuous, else return False.

        Continuity (or discreteness) of the distribution is the
        continuity (or discreteness) of its support space. This is
        captured by the Generic type variable `T_in`. If the
        distribution is continuous (like `Normal <:
        UnivariateDistribution[numpy.float64]`, the this property returns
        True. If the distribution is discrete (like `Binomial <:
        UnivariateDistribution[numpy.int_]`, then this property is False.

        """
        orig_bases: tuple[Any, ...] = getattr(self, "__orig_bases__")  # noqa: B009 (not visible to type checkers)
        T_in_at_runtime: type = get_args(orig_bases[0])[0]
        # `T_in` is constrained to these two types, which ty checks.
        return T_in_at_runtime is not np.int_

    @property
    @abstractmethod
    def median(self) -> float:
        """Return the median value of the distribution if it is defined."""

    @property
    @abstractmethod
    def mode(self) -> float:
        """Return the mode (most-likely) value of the distribution if it is defined."""

    @property
    @abstractmethod
    def support(self) -> tuple[T_in, T_in]:
        """Return the (min, max) range of the distribution's support interval.

        In some cases, if one of the support ends is positive or
        negative infinity, we use the closest value to infinity
        expressible while using a constrained `T_in` type.

        """

    @abstractmethod
    def draw(self, size: int, rng: RngLike = None) -> NDArray[T_in]:
        """Draw a random sample of given `size` from the distribution.

        Params:
           size: number of values to draw.
           rng: generator to draw from. `None` (the default) uses the library-wide
              `Config.rng`, which `distribution_algebra.seed` reseeds. An int seeds a
              fresh generator, so the same int always gives the same sample.

        For efficiently drawing many random numbers from a
        distribution with fixed parameters, it is recommended that
        this method be used with the appropriate `size` instead of
        drawing `size=1` samples inside a separate loop.

        Note:
           Not to be confused with `distribution_algebra.plotter.plot`
           method which is used for plotting a distribution's graph.

        Implementation detail:
           This method should always use numpy's `default_rng` and its
           associated methods for drawing random samples from various
           distributions.

        """

    # The `scipy.stats` distribution that backs `cdf`, `_sf`, `_isf` and `_ppf`, or None for
    # a distribution that has none. A subclass that sets it also overrides `_scipy_params`.
    _scipy: ClassVar[Any] = None

    def _scipy_call(self, function: str, argument: Any) -> Any:
        """Return scipy's `function` (`"cdf"`, `"sf"`, `"ppf"` or `"isf"`) at `argument`.

        Needs `_scipy`, and a `_scipy_params` method that returns the keyword arguments
        selecting this distribution within it.
        """
        params = getattr(self, "_scipy_params")()  # noqa: B009 (only classes with `_scipy` define it)
        with np.errstate(over="ignore"):
            return getattr(self._scipy, function)(argument, **params)

    @classmethod
    def _has_exact_ppf(cls) -> bool:
        """Return True if `_ppf` is computed exactly, and not estimated from a sample."""
        return cls._scipy is not None or cls._ppf is not UnivariateDistribution._ppf

    def _ppf(self, q: float) -> float:
        """Return the exact inverse of the cumulative distribution function at `q`.

        A distribution with a `_scipy` backing uses scipy's `ppf`. Far in a tail that can
        overflow to an infinity, and for a discrete distribution scipy returns -1 at `q = 0` and
        infinity at `q = 1`. `quantile` clips both to the support. Otherwise the
        inverse is estimated from a fresh sample, so that user-defined subclasses still
        get `quantile` and `ci`.
        """
        if self._scipy is None:
            return float(self.to_vectorized().quantile(q))
        return float(self._scipy_call("ppf", q))

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the cumulative distribution function $P(X \le x)$ at each point of `x`.

        Exact for every named distribution in this library, from scipy where it has the
        distribution. The default estimates it from a fresh sample, so that user-defined
        subclasses still get `cdf`.

        Params:
           x: a number or an array of points.
        """
        if self._scipy is None:
            return self.to_vectorized().cdf(x)
        return np.asarray(self._scipy_call("cdf", x), dtype=np.float64)

    def _sf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the survival function $P(X > x)$ at each point of `x`.

        Computed by scipy where it has the distribution, which stays accurate far in the
        upper tail. Otherwise it is `1 - cdf(x)`, which loses all precision there, so
        subclasses override it when they can do better.
        """
        if self._scipy is None:
            return 1.0 - np.asarray(self.cdf(x), dtype=np.float64)
        return np.asarray(self._scipy_call("sf", x), dtype=np.float64)

    def _isf(self, q: float) -> float:
        """Return the inverse of the survival function: the `x` with `_sf(x) == q`.

        Computed by scipy where it has the distribution, and `_ppf(1 - q)` otherwise.
        """
        if self._scipy is None:
            return self._ppf(1.0 - q)
        return float(self._scipy_call("isf", q))

    def quantile(self, q: float) -> np.float64:
        r"""Return the `q`-th quantile of the distribution.

        This is the smallest value $x$ with $P(X \le x) \ge q$, computed exactly
        (no sampling) for every named distribution in this library. Results are
        clipped to `support`, so `quantile(0)` and `quantile(1)` are the support
        ends rather than infinities.

        Params:
           q: probability in the closed interval [0, 1]. For example 0.5 gives the
              median and 0.95 gives the value below which 95% of the mass lies.

        Raises:
           ValueError: if `q` is outside [0, 1].
        """
        _check_quantile(q)
        low, high = self.support
        return np.float64(np.clip(self._ppf(q), low, high))

    def ci(self, level: float = 0.95) -> tuple[np.float64, np.float64]:
        """Return the central (equal-tailed) interval holding `level` of the probability.

        For `level=0.95` this is the pair of 2.5% and 97.5% quantiles.

        Params:
           level: coverage probability in the open interval (0, 1).

        Raises:
           ValueError: if `level` is outside (0, 1).
        """
        tail = _tail(level)
        return self.quantile(tail), self.quantile(1.0 - tail)

    def _central_histogram(
        self, bins: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return `(density, edges)`: a density histogram of a fresh sample, for plotting.

        The bins cover the middle 99.8% of the distribution, cut to the plotting
        window from `Config.support_min` to `Config.support_max` when that leaves
        any of it. Without that, a heavy tail such as a Cauchy's stretches the bins
        so wide that the whole sample lands in one or two of them. The density is
        a share of the whole sample, values outside the bins included, so the bars
        match the pdf.
        """
        sample = self.to_vectorized().sample
        low, high = float(self.quantile(0.001)), float(self.quantile(0.999))
        window = max(low, Config.support_min), min(high, Config.support_max)
        if window[0] < window[1]:
            low, high = window
        counts, edges = np.histogram(sample, bins=bins, range=(low, high))
        return counts / (len(sample) * np.diff(edges)), edges

    def to_vectorized(
        self, size: int | None = None, rng: RngLike = None
    ) -> VectorizedDistribution[T_in]:
        """Convert to a `VectorizedDistribution`.

        This method is called internally when we perform algebraic
        operations on distributions whose closed-form expressions are
        not known.

        Params:
           size: number of sample values. Defaults to `Config.sample_size`.
           rng: generator to draw from, as in `draw`. Pass an int or a seeded
              `numpy.random.Generator` for a reproducible sample.

        Note:
           In most cases, if using `(x:
           UnivariateDistribution).to_vectorized()` to create a
           `VectorizedDistribution` instance, the instance's
           `is_continuous` parameter is equal to `x.is_continuous`. In
           other words, continuous (discrete) univariate distributions
           give rise to continuous (discrete) vectorized
           distributions.

        """
        return VectorizedDistribution(
            sample=self.draw(size=Config.sample_size if size is None else size, rng=rng),
            is_continuous=self.is_continuous,
        )

    @abstractmethod
    def pdf(self, linspace: NDArray[T_in]) -> NDArray[np.float64]:
        """Return the probability density (or mass) function's values at the given domain points.

        Implementation detail:
           This method usually uses scipy's statistical distribution's
           probability density/mass functions.

        In the case of continuous (or discrete) distributions, this
        function accepts a parameter vector of points in
        `numpy.float64` (or `numpy.int_`) space. While the function's
        implementation does not put any constraints on the input
        vector, the user can usually generate an appropriate input by
        using `numpy.linspace` or `numpy.arange`.

        """

    def _sampled(self, function: Callable[[Any, Any], Any], other: Any) -> Any:
        """Return `function(self, other)` computed on a fresh sample of `self`.

        A distribution on the right is sampled too, and a number is used as it is.
        """
        left = self.to_vectorized()  # Drawn first, so a seeded result does not change.
        return function(left, other.to_vectorized() if isinstance(other, UnivariateDistribution) else other)

    def __add__(self, other: Any) -> Any:
        """Return the left-sum of a UnivariateDistribution with any other type.

        Types:
           - `UnivariateDistribution + UnivariateDistribution`: the result is the sum of
             the vectorized versions of the two distributions. It is returned as a
             `NumericSum` when the two are independent.
           - `UnivariateDistribution + Any`: the left-parameter is vectorized and then
             added to the right-parameter.

        """
        return self._sampled(operator.add, other)

    def __mul__(self, other: Any) -> Any:
        """Return the left-product of a UnivariateDistribution with any other type.

        Types:
           - `UnivariateDistribution * UnivariateDistribution`: the result is the product of
             the vectorized versions of the two distributions.
           - `UnivariateDistribution * Any`: the left-parameter is vectorized and then
             multiplied by the right-parameter.
        """
        return self._sampled(operator.mul, other)

    def __sub__(self, other: Any) -> Any:
        """Return the left-difference of a UnivariateDistribution with any other type.

        Types:
           - `UnivariateDistribution - UnivariateDistribution`: the result is the
             difference of the vectorized versions of the two distributions.
           - `UnivariateDistribution - Any`: the left-parameter is vectorized and then
             the right-parameter is subtracted from it.
        """
        return self._sampled(operator.sub, other)

    def __truediv__(self, other: Any) -> Any:
        """Return the left-division of a UnivariateDistribution with any other type.

        Types:
           - `UnivariateDistribution / UnivariateDistribution`: the result is the
             ratio of the vectorized versions of the two distributions.
           - `UnivariateDistribution / Any`: the left-parameter is vectorized and then
             divided by the right-parameter.

        """
        return self._sampled(operator.truediv, other)

    def __pow__(self, other: Any) -> Any:
        """Return the left-power of a VectorDistribution with any other type.

        Types:
           - `UnivariateDistribution ** UnivariateDistribution`: the result is the
              vectorized version of the first distribution raised to the power
              of the two distributions.
           - `UnivariateDistribution ** Any`: the left-parameter is vectorized and then
             raised to the right-parameter.

        """
        return self._sampled(operator.pow, other)

    def __rtruediv__(self, other: Any) -> Any:
        """Return the right-division `other / self` of any type by a UnivariateDistribution.

        The distribution is vectorized and `other` is divided by it.
        """
        return self.to_vectorized().__rtruediv__(other)

    def __rpow__(self, other: Any) -> Any:
        """Return the right-power `other ** self` of any type and a UnivariateDistribution.

        The distribution is vectorized and `other` is raised to it.
        """
        return self.to_vectorized().__rpow__(other)

    def __neg__(self) -> Any:
        """Return `-self`, computed by sampling unless a subclass knows a closed form."""
        return -self.to_vectorized()

    def __abs__(self) -> Any:
        """Return `abs(self)`.

        A variable that is never negative is its own absolute value, so `abs(X)` is
        `X` itself. A variable that is never positive gives `-X`. Otherwise the
        result is sampled, unless a subclass knows a closed form.
        """
        low, high = self.support
        if low >= 0:
            return self
        if high <= 0:
            return -self
        return abs(self.to_vectorized())

    def _exp(self) -> Any:
        """Return `exp(self)`, computed by sampling unless a subclass knows a closed form."""
        return self.to_vectorized()._exp()

    def _log(self) -> Any:
        r"""Return `log(self)`, computed by sampling unless a subclass knows a closed form.

        Raises:
           ValueError: if the variable can be zero or negative, that is if
              $P(X \le 0) > 0$.
        """
        p_not_positive = float(self.cdf(0.0))
        if p_not_positive > 0:
            raise ValueError(
                f"log needs a positive variable, but P(X <= 0) = {p_not_positive:.3g}"
                f" for {self}."
            )
        return self.to_vectorized()._log()

    def _sin(self) -> Any:
        """Return `sin(self)`, computed by sampling."""
        return self.to_vectorized()._sin()

    def _cos(self) -> Any:
        """Return `cos(self)`, computed by sampling."""
        return self.to_vectorized()._cos()

    def _minimum(self, other: Any) -> Any:
        """Return the smaller of `self` and an independent `other`.

        Exact when `distribution_algebra.functions` knows a closed form, and
        computed by sampling otherwise. `other` is a distribution or a number.
        """
        # Imported here because `functions` imports the named distributions,
        # which import this module.
        from distribution_algebra.functions import _exact_extremum

        exact = _exact_extremum("minimum", self, other)
        if exact is not None:
            return exact
        return self.to_vectorized()._minimum(_vectorized(other))

    def _maximum(self, other: Any) -> Any:
        """Return the larger of `self` and an independent `other`.

        Exact when `distribution_algebra.functions` knows a closed form, and
        computed by sampling otherwise. `other` is a distribution or a number.
        """
        from distribution_algebra.functions import _exact_extremum

        exact = _exact_extremum("maximum", self, other)
        if exact is not None:
            return exact
        return self.to_vectorized()._maximum(_vectorized(other))

    def __repr__(self) -> str:
        """Show the class name and a dict of its parameters.

        This is only a fallback: `attr.frozen` subclasses, which include every named
        distribution here, get their own `Normal(mean=0, var=1)` style repr instead.
        """
        return f"{self.__class__.__name__}({vars(self)})"

    def __eq__(self, other: Any) -> Any:
        """Return True if `other` is the same kind of distribution with matching parameters.

        Parameters are compared with an absolute tolerance of `Config.abs_tol`, so
        results of floating-point arithmetic still compare equal to the exact value.
        Distributions of different classes are never equal, even when they describe
        the same law (such as `ChiSquared(df=2)` and `Gamma(shape=1, scale=2)`).
        """
        match other:
            case UnivariateDistribution():
                if not isinstance(other, type(self)):
                    return False
                if not vars(self).keys() == vars(other).keys():
                    return False
                return all(
                    isclose(value, vars(other)[field], abs_tol=Config.abs_tol)
                    for field, value in vars(self).items()
                )
            case _:
                return NotImplemented


# `__init_subclass__` only wraps operators that subclasses define, so wrap the
# ones that subclasses inherit from `UnivariateDistribution` itself here, and
# those of `VectorizedDistribution`.
for _cls in (UnivariateDistribution, VectorizedDistribution):
    _cls.__eq__ = _equality_event(_cls.__eq__)  # ty: ignore[invalid-assignment]
    for _op_name in _TRACKED_OPERATORS:
        setattr(_cls, _op_name, _tracked(_op_name, getattr(_cls, _op_name)))
