"""Closed-form rules and summary statistics of NegativeBinomial and Geometric."""

from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from distribution_algebra import Geometric, NegativeBinomial, P, Poisson, truncate
from distribution_algebra.distribution import VectorizedDistribution

shapes = st.floats(min_value=1e-3, max_value=1e3)
success = st.floats(min_value=1e-6, max_value=1.0)


@given(r1=shapes, r2=shapes, p=success)
def test_same_p_sum_adds_shapes(r1: float, r2: float, p: float) -> None:
    total = NegativeBinomial(r=r1, p=p) + NegativeBinomial(r=r2, p=p)
    assert total == NegativeBinomial(r=r1 + r2, p=p)


@given(p=success)
def test_geometric_is_negative_binomial_with_one_success(p: float) -> None:
    assert Geometric(p=p) == NegativeBinomial(r=1.0, p=p)


def test_geometric_p_can_be_positional() -> None:
    assert Geometric(0.3) == Geometric(p=0.3)


@given(r=st.integers(min_value=1, max_value=20), p=success)
def test_sum_of_geometrics_is_negative_binomial(r: int, p: float) -> None:
    total: Any = Geometric(p=p)
    for _ in range(r - 1):
        total = total + Geometric(p=p)
    assert total == NegativeBinomial(r=r, p=p)


@given(r=shapes, p=success)
def test_geometric_plus_negative_binomial(r: float, p: float) -> None:
    nb = NegativeBinomial(r=r, p=p)
    assert Geometric(p=p) + nb == NegativeBinomial(r=r + 1, p=p)
    assert nb + Geometric(p=p) == NegativeBinomial(r=r + 1, p=p)


@given(p=st.floats(min_value=1e-3, max_value=0.999), s=st.integers(0, 50), t=st.integers(0, 50))
def test_geometric_is_memoryless(p: float, s: int, t: int) -> None:
    # P(X >= s + t | X >= s) = P(X >= t).
    x = Geometric(p=p)
    assert P(x >= s + t) / P(x >= s) == pytest.approx(P(x >= t), rel=1e-9)


@given(r=shapes, p=success)
def test_variance_is_mean_over_p(r: float, p: float) -> None:
    x = NegativeBinomial(r=r, p=p)
    assert x.var == pytest.approx(x.mean / p)


@pytest.mark.parametrize(
    ("r", "p", "mode"),
    [
        (3.0, 0.5, 2),  # (r - 1)(1 - p) / p = 2 is whole: 1 and 2 are both modes.
        (3.5, 0.4, 3),
        (1.0, 0.3, 0),  # Geometric: the mode is always 0.
        (0.5, 0.3, 0),  # r < 1: the mass falls from 0.
        (4.0, 1.0, 0),  # p = 1: never a failure.
    ],
)
def test_mode(r: float, p: float, mode: int) -> None:
    assert NegativeBinomial(r=r, p=p).mode == mode


def test_certain_success_never_fails() -> None:
    x = NegativeBinomial(r=2.5, p=1.0)
    assert (x.mean, x.var, x.median) == (0.0, 0.0, 0.0)
    assert not x.draw(size=100).any()


def test_summary_statistics() -> None:
    x = Geometric(p=0.25)
    assert x.mean == 3.0
    assert x.var == 12.0
    assert x.median == 2.0  # P(X <= 1) = 0.4375, P(X <= 2) = 0.578.
    assert not x.is_continuous
    assert float(x.quantile(0.0)) == 0.0


def test_sum_with_itself_is_doubling() -> None:
    # X + X is 2X, one variable, not NegativeBinomial(2r, p): only even values.
    doubled = Geometric(p=0.5) + Geometric(p=0.5)
    x = Geometric(p=0.5)
    assert doubled == NegativeBinomial(r=2.0, p=0.5)
    assert not ((x + x).sample % 2).any()


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(
            lambda: NegativeBinomial(r=2, p=0.3) + NegativeBinomial(r=2, p=0.4), id="other-p"
        ),
        pytest.param(lambda: Geometric(p=0.3) + Poisson(lam=2.0), id="poisson"),
        pytest.param(lambda: Geometric(p=0.3) + 1, id="shift"),
        pytest.param(lambda: 2 * Geometric(p=0.3), id="scaling"),
    ],
)
def test_other_operations_fall_back_to_sampling(result: Any) -> None:
    assert isinstance(result(), VectorizedDistribution)


# Each example lists a million values before falling back to the survival function,
# about 0.2 s, so this runs on a small share of the profile's examples.
@settings(max_examples=max(5, settings().max_examples // 20))
@given(
    p=st.floats(min_value=1e-9, max_value=1e-7),
    s=st.floats(min_value=1.0, max_value=20.0),
    q=st.floats(min_value=0.01, max_value=0.99),
)
@example(p=1e-8, s=5.0, q=0.3)
def test_wide_geometric_is_memoryless_far_in_its_tail(p: float, s: float, q: float) -> None:
    # Given X >= k, X - k is the same Geometric again, so the truncated quantile is
    # k plus the untruncated one. With p this small there are too many likely values
    # to list one by one, and k lies above the median.
    x = Geometric(p=p)
    k = int(s / p)
    assert float(truncate(x, low=k).quantile(q)) == pytest.approx(
        k + float(x.quantile(q)), rel=1e-9
    )
