#!/usr/bin/env python3
r"""Conditioning one random variable on another, and measuring how they move together.

`given(X, event)` is $X$ given that `event` happened. The event can be about $X$
itself, as with `truncate`, or about other variables that $X$ depends on:

```python
from distribution_algebra import Normal, given

skill = Normal(mean=100, var=225)
score = skill + Normal(mean=0, var=100)  # score shares skill's draw.
lucky = given(skill, score > 130)        # skill, for those who scored above 130.
```

Variables depend on each other whenever one was computed from the other (`score`
above), or both from a third. A variable that shares nothing with the event is
unchanged by it.

How the answer is computed:

* `given(X, X > c)`, an event about `X` alone, is `truncate(X, low=c)`: exact.
* When every variable involved takes finitely many values (dice, coins,
  `Binomial`, `Categorical`), every combination of values is listed with its
  probability. The answer is exact, and a whole number comes back as a `Categorical`.
* Otherwise the variables are drawn jointly, and only the draws where the
  event holds are kept.

A conditioned variable is a new variable that remembers only what it was
conditioned on. Combining it with a variable from its event, as in
`given(X, X + Y > 0) + Y`, raises a `ValueError`, because the two are no longer
independent. Condition them together, `X2, Y2 = given((X, Y), X + Y > 0)`, and the
results can be combined.

`given(X, Y == y)` is $X$ given the observation $Y = y$. For a whole-number `Y` that
is an ordinary event. A continuous `Y` equals any one value with probability zero, so
the observation means the limit of conditioning on `Y` near `y`: it is exact when
`X` and `Y` are linear combinations of Normals, and an error otherwise. Sums, differences and multiples of
Normals that share a variable stay Normal, with the covariance that the sharing
implies, so a bivariate Normal is `Y = ρ·X + noise`. `covariance` and `correlation`
measure the dependence, exactly for such Normals.
"""

from collections.abc import Callable
from math import ceil, floor, inf, prod, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray

from distribution_algebra.categorical import _merge
from distribution_algebra.config import Config, resolve_rng
from distribution_algebra.distribution import (
    UnivariateDistribution,
    VectorizedDistribution,
    _base_variables,
    _evaluate_refs,
    _form_cov,
    _is_number,
    _leaves,
    _mark_conditioned,
    _normal_form,
    _NormalForm,
    _ref,
    _sample_size,
)
from distribution_algebra.event import COMPARISONS, Event
from distribution_algebra.normal import Normal
from distribution_algebra.truncation import truncate

# The largest table of combinations of values that is listed instead of sampled.
_MAX_JOINT = 1_000_000
# How many batches of draws are tried for an event that rarely holds.
_MAX_BATCHES = 100
# The fewest draws that satisfy the event for an estimate to be worth returning.
_MIN_KEPT = 100

# A condition: `left` and `right` are variables or numbers, compared by the function.
_Condition = tuple[Any, Callable[[Any, Any], Any], Any]


def given(variable: Any, event: Event, *more: Event) -> Any:
    r"""Return `variable` given that every one of `events` happened.

    Params:
       variable: a distribution, or a tuple of distributions. A tuple is
          conditioned together: the results are samples whose entries line up,
          so adding them or calling `correlation` keeps how they move together.
       event: a comparison such as `X + Y > 3`, built from the variables
          themselves, as in `given(X, X + Y > 3)`. `Y == y` is the observation that
          `Y` equals the number `y`.
       more: further events. All of the events must hold.

    Returns:
       the conditioned distribution, or a tuple of them for a tuple. It is a new
       variable: it no longer shares draws with anything else, except the entries
       of one tuple with each other.

       * An event about `variable` alone gives a `Truncated` distribution.
       * Variables that take finitely many values give an exact `Categorical`
         (for a whole-number `variable`).
       * Anything else is a sample of `Config.sample_size` draws satisfying the events.

    Raises:
       ValueError: if the events are impossible, or hold so rarely that they are
          not met by enough draws to estimate the result. Also for an observation
          `Y == y` of a continuous `Y`, which has probability zero, unless `variable`
          and `Y` are linear combinations of Normals (then the answer is an exact
          `Normal`, the limit of conditioning on `Y` near `y`). Such an observation
          cannot be combined with other events.

    Example:
       ```python
       from distribution_algebra import Binomial, given

       older, younger = Binomial(n=1, p=0.5), Binomial(n=1, p=0.5)
       # Given at least one boy, the number of boys is 1 or 2, with odds 2 : 1.
       boys = given(older + younger, older + younger >= 1)

       from distribution_algebra import Normal

       skill = Normal(mean=100, var=225)
       score = skill + Normal(mean=0, var=100)
       given(skill, score == 130)  # Normal(mean=120.8, var=69.2), exact.
       ```
    """
    events = (event, *more)
    if any(e.op == "==" and e.left.is_continuous for e in events):
        return _observe(variable, events)
    if isinstance(variable, UnivariateDistribution) and all(
        e.left is variable and _is_number(e.right) for e in events
    ):
        low, high = _interval(variable, events)
        return _marked((truncate(variable, low=low, high=high),), (variable,), ())[0]
    conditions: list[_Condition] = [
        (e.left, COMPARISONS[e.op], e.right) for e in events
    ]
    variables = variable if isinstance(variable, tuple) else (variable,)
    result = _marked(
        _condition(variables, conditions, as_categorical=not isinstance(variable, tuple)),
        variables,
        _sides(conditions),
    )
    return result if isinstance(variable, tuple) else result[0]


def _interval(
    variable: UnivariateDistribution[Any], events: tuple[Event, ...]
) -> tuple[float, float]:
    """Return the closed interval `[low, high]` that `events` of the form `variable op c` allow.

    For a whole-number variable a strict bound moves to the next whole number:
    `X > 2` is `X >= 3`.
    """
    low, high = -inf, inf
    for event in events:
        number = event.right
        match event.op:
            case "==":
                low, high = max(low, ceil(number)), min(high, floor(number))
            case ">":
                low = max(low, number if variable.is_continuous else floor(number) + 1)
            case ">=":
                low = max(low, number if variable.is_continuous else ceil(number))
            case "<":
                high = min(high, number if variable.is_continuous else ceil(number) - 1)
            case _:  # "<="
                high = min(high, number if variable.is_continuous else floor(number))
    return low, high


def _observe(variable: Any, events: tuple[Event, ...]) -> Any:
    r"""Return `variable` given the observation `on == value` of a continuous variable.

    The probability of one exact value is zero, so this is the limit of conditioning on
    `on` near `value`. It is an exact `Normal` when both are linear combinations of
    Normals (the bivariate Normal rule: the mean moves by
    $\operatorname{Cov}(X, Y)/\operatorname{Var}(Y)$ times the surprise $y - \mathbb{E}Y$,
    and the variance shrinks by $\operatorname{Cov}(X, Y)^2/\operatorname{Var}(Y)$).

    Raises:
       ValueError: if it is combined with other events or variables, if the pair is not
          jointly Normal, or if `on` never varies or determines `variable`.
    """
    if isinstance(variable, tuple) or len(events) > 1:
        raise ValueError(
            "An observed value of a continuous variable cannot be combined with other "
            "events or conditioned on several variables at once."
        )
    on, value = events[0].left, events[0].right
    if _independent((variable,), (on,)):
        return variable
    first, second = _normal_form(_ref(variable)), _normal_form(_ref(on))
    if first is None or second is None:
        raise ValueError(
            "An exact value of a continuous variable has probability zero, and only "
            "linear combinations of Normals have a closed form for it. Condition on a "
            "range instead, such as `given(X, Y > y - h, Y < y + h)`."
        )
    return _marked((_normal_given_value(first, second, value),), (variable,), (on,))[0]


def _sides(conditions: list[_Condition]) -> tuple[Any, ...]:
    """Return everything the conditions compare, left and right of each."""
    return tuple(side for condition in conditions for side in (condition[0], condition[2]))


def _marked(
    results: tuple[Any, ...], variables: tuple[Any, ...], sides: tuple[Any, ...]
) -> tuple[Any, ...]:
    """Record that each new result was conditioned on events about `variables` and `sides`.

    A result that is its input unchanged (nothing depended on the events) is not recorded.
    """
    for result, variable in zip(results, variables, strict=True):
        if result is not variable:
            _mark_conditioned(result, (*variables, *sides))
    return results


def _form_mean(form: _NormalForm) -> float:
    """Return the mean of a linear form in independent Normals."""
    coeffs, const, leaves = form
    return const + sum(coeff * leaves[key].mean for key, coeff in coeffs.items())


def _normal_given_value(first: _NormalForm, second: _NormalForm, value: float) -> Normal:
    """Return `first` given `second = value`, for two linear forms in independent Normals."""
    var_second = _form_cov(second, second)
    if var_second == 0:
        raise ValueError("Cannot condition on a variable that never varies.")
    var_first = _form_cov(first, first)
    cov = _form_cov(first, second)
    var = var_first - cov**2 / var_second
    if var <= 1e-12 * var_first:
        raise ValueError("The observation determines the variable, which leaves no spread.")
    mean = _form_mean(first) + cov / var_second * (value - _form_mean(second))
    return Normal(mean=mean, var=var)


def covariance(first: Any, second: Any) -> float:
    r"""Return the covariance $\operatorname{Cov}(X, Y)$ of two distributions.

    Exact for linear combinations of Normals, and 0 for variables that share
    nothing. Otherwise estimated from one joint sample. Two sampled
    (`VectorizedDistribution`) variables are compared entry by entry.

    Params:
       first: a distribution.
       second: another distribution.
    """
    forms = _normal_form(_ref(first)), _normal_form(_ref(second))
    if forms[0] is not None and forms[1] is not None:
        return _form_cov(forms[0], forms[1])
    if _independent((first,), (second,)):
        return 0.0
    x, y = _joint_samples((first, second))
    return float(np.mean((x - x.mean()) * (y - y.mean())))


def correlation(first: Any, second: Any) -> float:
    r"""Return the correlation coefficient of two distributions, in $[-1, 1]$.

    This is $\operatorname{Cov}(X, Y) / (\sigma_X \sigma_Y)$, computed as in `covariance`.
    Independent variables have correlation 0, and `Y = a X + b` has correlation
    $\pm 1$.

    Params:
       first: a distribution.
       second: another distribution.
    """
    forms = _normal_form(_ref(first)), _normal_form(_ref(second))
    if forms[0] is not None and forms[1] is not None:
        spread = sqrt(_form_cov(forms[0], forms[0]) * _form_cov(forms[1], forms[1]))
        return _form_cov(forms[0], forms[1]) / spread
    if _independent((first,), (second,)):
        return 0.0
    x, y = _joint_samples((first, second))
    return float(np.corrcoef(x, y)[0, 1])


def _joint_samples(variables: tuple[Any, ...]) -> tuple[NDArray[Any], ...]:
    """Return one sample of each variable, drawn together so that shared variables agree."""
    values = _evaluate_refs(tuple(_ref(v) for v in variables), _sample_size(variables))
    return tuple(value.sample for value in values)


def _independent(first: tuple[Any, ...], second: tuple[Any, ...]) -> bool:
    """Return True if nothing in `first` can depend on anything in `second`.

    Two sampled variables are lined up entry by entry, so they may depend on each
    other whatever their history says.
    """
    shared = frozenset().union(*(_leaves(v) for v in first)) & frozenset().union(
        *(_leaves(v) for v in second)
    )
    sampled = any(
        isinstance(leaf, VectorizedDistribution) for leaf in _base_variables((*first, *second))
    )
    return not shared and not sampled


def _condition(
    variables: tuple[Any, ...], conditions: list[_Condition], *, as_categorical: bool
) -> tuple[Any, ...]:
    """Return `variables` given that every condition holds, listing or sampling the joint draws.

    Params:
       variables: the distributions to condition.
       conditions: `(left, compare, right)` triples that must all hold.
       as_categorical: whether a single whole-number result from a listing of all
          combinations is returned as an exact `Categorical`.
    """
    sides = _sides(conditions)
    if _independent(variables, sides):
        return variables
    operands = (*variables, *sides)
    leaves = _base_variables(operands)
    tables = [_table(leaf) for leaf in leaves]
    if all(table is not None for table in tables) and prod(len(t[0]) for t in tables if t) <= _MAX_JOINT:
        return _enumerate(variables, conditions, leaves, tables, as_categorical)  # type: ignore[arg-type]
    return _rejection(variables, conditions)


def _table(leaf: Any) -> tuple[NDArray[np.int_], NDArray[np.float64]] | None:
    """Return the possible values of a whole-number `leaf` and their probabilities, or None.

    None means the variable is sampled, continuous, or has too many possible values to list.
    """
    if not isinstance(leaf, UnivariateDistribution) or leaf.is_continuous:
        return None
    low, high = leaf.support
    if not np.isfinite(low) or not np.isfinite(high) or high - low >= _MAX_JOINT:
        return None
    values = np.arange(int(low), int(high) + 1)
    probabilities = np.asarray(leaf.pdf(values), dtype=np.float64)
    possible = probabilities > 0
    return values[possible], probabilities[possible]


def _holds(
    conditions: list[_Condition], values: dict[int, Any]
) -> NDArray[np.bool_]:
    """Return which entries satisfy every condition, given the evaluated sides in `values`."""
    outcomes = [
        compare(_entries(values, left), _entries(values, right))
        for left, compare, right in conditions
    ]
    return np.logical_and.reduce(outcomes)


def _entries(values: dict[int, Any], side: Any) -> Any:
    """Return the sample of an evaluated side of a condition, or the number it is."""
    evaluated = values.get(id(side), side)
    return evaluated.sample if isinstance(evaluated, VectorizedDistribution) else evaluated


def _enumerate(
    variables: tuple[Any, ...],
    conditions: list[_Condition],
    leaves: list[Any],
    tables: list[Any],
    as_categorical: bool,
) -> tuple[Any, ...]:
    """Return `variables` given the conditions, from every combination of the leaves' values."""
    grids = np.meshgrid(*(values for values, _ in tables), indexing="ij")
    weight_grids = np.meshgrid(*(p for _, p in tables), indexing="ij")
    weights = np.multiply.reduce(weight_grids).ravel()
    leaf_values = {
        id(leaf): VectorizedDistribution(sample=grid.ravel(), is_continuous=False)
        for leaf, grid in zip(leaves, grids, strict=True)
    }
    sides = _sides(conditions)
    evaluated = _evaluate_refs(
        tuple(_ref(operand) for operand in (*variables, *sides)), len(weights), leaf_values
    )
    values = dict(zip(map(id, (*variables, *sides)), evaluated, strict=True))
    kept = _holds(conditions, values)
    total = weights[kept].sum()
    if total <= 0:
        raise ValueError("The events given cannot happen.")
    odds = weights[kept] / total
    samples = [values[id(variable)].sample[kept] for variable in variables]
    if as_categorical and samples[0].dtype.kind == "i":
        return (_merge(samples[0], odds),)
    rows = resolve_rng(None).choice(len(odds), size=Config.sample_size, p=odds)
    return tuple(_vectorized(sample[rows]) for sample in samples)


def _vectorized(sample: NDArray[Any]) -> VectorizedDistribution[Any]:
    """Return `sample` as a vectorized distribution, continuous if it holds floats."""
    return VectorizedDistribution(sample=sample, is_continuous=sample.dtype.kind == "f")


def _rejection(variables: tuple[Any, ...], conditions: list[_Condition]) -> tuple[Any, ...]:
    """Return `variables` given the conditions, keeping the joint draws where they hold."""
    sides = _sides(conditions)
    operands = (*variables, *sides)
    size = _sample_size(operands)
    fixed = any(isinstance(leaf, VectorizedDistribution) for leaf in _base_variables(operands))
    kept: list[list[NDArray[Any]]] = [[] for _ in variables]
    count = 0
    for _ in range(1 if fixed else _MAX_BATCHES):
        evaluated = _evaluate_refs(tuple(_ref(operand) for operand in operands), size)
        values = dict(zip(map(id, operands), evaluated, strict=True))
        mask = _holds(conditions, values)
        for rows, variable in zip(kept, variables, strict=True):
            rows.append(values[id(variable)].sample[mask])
        count += int(mask.sum())
        if count >= size:
            break
    if count < _MIN_KEPT:
        raise ValueError(
            f"The events given hold in only {count} of the draws tried. "
            "They are impossible or too rare to estimate."
        )
    columns = [np.concatenate(rows) for rows in kept]
    if count < size:
        picks = resolve_rng(None).choice(count, size=size)
    else:
        picks = np.arange(size)
    return tuple(_vectorized(column[picks]) for column in columns)
