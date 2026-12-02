"""Property-based invariants for numerical and execution-cost correctness."""
import numpy as np
from hypothesis import given, settings, strategies as st

from omarbotai.backtest import buy_and_hold
from omarbotai.genetics import Node
from omarbotai.market import Bar


finite_values = st.floats(
    min_value=-5.0,
    max_value=5.0,
    allow_nan=False,
    allow_infinity=False,
    width=32,
)


@given(st.lists(st.tuples(finite_values, finite_values), min_size=1, max_size=64))
@settings(max_examples=100, deadline=None)
def test_vectorized_expression_matches_scalar_evaluation(pairs):
    """Vectorized GP evaluation must preserve scalar arithmetic semantics."""
    left = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
    right = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
    features = {"left": left, "right": right}
    expressions = [
        Node("add", children=(Node("feature", "left"), Node("feature", "right"))),
        Node("sub", children=(Node("feature", "left"), Node("feature", "right"))),
        Node("mul", children=(Node("feature", "left"), Node("feature", "right"))),
        Node("gt", children=(Node("feature", "left"), Node("feature", "right"))),
        Node("lt", children=(Node("feature", "left"), Node("feature", "right"))),
    ]

    for expression in expressions:
        vectorized = expression.evaluate_array(features)
        scalar = [
            expression.evaluate({"left": float(a), "right": float(b)})
            for a, b in pairs
        ]
        np.testing.assert_allclose(vectorized, scalar, rtol=1e-12, atol=1e-12)


@given(
    fee=st.floats(min_value=0.0, max_value=0.02, allow_nan=False, allow_infinity=False),
    slippage=st.floats(min_value=0.0, max_value=0.02, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100, deadline=None)
def test_buy_and_hold_costs_never_improve_final_equity(fee, slippage):
    """Higher non-negative execution costs cannot increase a long-only result."""
    bars = [
        Bar("0", 100.0, 102.0, 99.0, 101.0, 100.0),
        Bar("1", 101.0, 112.0, 100.0, 110.0, 100.0),
    ]
    no_costs = buy_and_hold(bars, fee_rate=0.0, slippage=0.0)
    with_costs = buy_and_hold(bars, fee_rate=fee, slippage=slippage)

    assert with_costs.final_equity <= no_costs.final_equity + 1e-10
    assert with_costs.fees_paid >= 0.0
    assert np.isfinite(with_costs.final_equity)
    assert 0.0 <= with_costs.max_drawdown_pct <= 100.0
