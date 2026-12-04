from omarbotai.market import Bar, build_features
from omarbotai.genetics import Genome, Node
from omarbotai.backtest import buy_and_hold, run_backtest


def test_backtest_returns_finite_metrics():
    bars = []
    price = 100.0
    for index in range(150):
        close = price * (1.002 if index % 3 else .997)
        bars.append(Bar(str(index), price, max(price, close) * 1.002,
                        min(price, close) * .998, close, 100 + index))
        price = close
    genome = Genome(
        Node("gt", children=(Node("feature", "ret_1"), Node("const", -1))),
        Node("gt", children=(Node("feature", "ret_1"), Node("const", 10))),
        .02, .04, 20, .1,
    )
    result = run_backtest(bars, build_features(bars), genome)
    assert result.final_equity > 0
    assert 0 <= result.max_drawdown_pct <= 100
    assert result.fees_paid >= 0


def test_entry_signal_executes_at_next_bar_open_not_signal_close():
    bars = [
        Bar("0", 100, 101, 99, 100, 10),
        Bar("1", 100, 101, 99, 100, 10),
        Bar("2", 200, 210, 200, 210, 10),
    ]
    feature_rows = [{"trigger": 0.0}, {"trigger": 1.0}, {"trigger": 0.0}]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .10, .40, 1, .10,
    )
    result = run_backtest(bars, feature_rows, genome)
    # A next-open entry at 200 yields a small gain, not the huge gain from an invalid close fill at 100.
    assert result.trades == 1
    assert 1030 < result.final_equity < 1060


def test_stop_loss_wins_when_stop_and_target_touch_same_candle():
    bars = [
        Bar("0", 100, 101, 99, 100, 10),
        Bar("1", 100, 140, 80, 100, 10),
    ]
    feature_rows = [{"trigger": 1.0}, {"trigger": 0.0}]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .10, .30, 2, .10,
    )
    result = run_backtest(bars, feature_rows, genome)
    assert result.trades == 1
    assert result.wins == 0
    assert 870 < result.final_equity < 920


def test_known_opening_gap_is_resolved_before_intrabar_stop_first_rule():
    bars = [
        Bar("0", 100, 101, 99, 100, 10),
        Bar("1", 100, 105, 95, 100, 10),
        Bar("2", 140, 145, 80, 120, 10),
    ]
    feature_rows = [{"trigger": 1.0}, {"trigger": 0.0}, {"trigger": 0.0}]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .10, .30, 3, .10,
    )
    result = run_backtest(bars, feature_rows, genome)
    # The open gaps above target before the later low reaches the stop.
    assert result.trades == 1
    assert result.wins == 1
    assert result.final_equity > 1200



def test_buy_and_hold_benchmark_includes_entry_exit_costs():
    bars = [
        Bar("0", 100, 111, 99, 110, 100),
        Bar("1", 110, 122, 109, 121, 100),
    ]
    result = buy_and_hold(bars, initial_cash=1000, fee_rate=.001, slippage=.001)
    assert result.trades == 1
    assert result.exposure_pct == 100
    assert result.fees_paid > 0
    assert 0 < result.total_return_pct < 21.0
    assert 0 <= result.max_drawdown_pct <= 100



def test_rejects_market_arrays_with_wrong_length():
    import numpy as np
    import pytest
    from omarbotai.backtest import MarketArrays

    bars = [Bar("0", 100, 101, 99, 100, 10), Bar("1", 100, 101, 99, 100, 10)]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .02, .04, 2, .1,
    )
    market = MarketArrays(
        np.array([100.0, 100.0]), np.array([101.0, 101.0]),
        np.array([99.0]), np.array([100.0, 100.0]),
    )
    with pytest.raises(ValueError, match="low prices must match"):
        run_backtest(bars, {"trigger": np.zeros(2)}, genome, market=market)


def test_rejects_inconsistent_ohlc_candles():
    import pytest
    from omarbotai.backtest import MarketArrays
    import numpy as np

    bars = [Bar("0", 100, 101, 99, 100, 10)]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .02, .04, 2, .1,
    )
    market = MarketArrays(
        np.array([100.0]), np.array([98.0]),
        np.array([99.0]), np.array([100.0]),
    )
    with pytest.raises(ValueError, match="candle high"):
        run_backtest(bars, {"trigger": np.zeros(1)}, genome, market=market)


def test_rejects_non_finite_feature_values():
    import numpy as np
    import pytest

    bars = [Bar("0", 100, 101, 99, 100, 10)]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .02, .04, 2, .1,
    )
    with pytest.raises(ValueError, match="finite values"):
        run_backtest(bars, {"trigger": np.array([np.nan])}, genome)



def test_stop_gap_fills_at_worse_open_not_stop_price():
    bars = [
        Bar("0", 100, 101, 99, 100, 10),
        Bar("1", 100, 101, 95, 100, 10),
        Bar("2", 80, 85, 70, 82, 10),
    ]
    features = [{"trigger": 1.0}, {"trigger": 0.0}, {"trigger": 0.0}]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .10, .30, 3, .01,
    )
    result = run_backtest(bars, features, genome, initial_cash=1000, fee_rate=.001, slippage=.0005)
    expected = 1000 - 100 + ((100 - .1) / (100 * (1 + .0005))) * 80 * (1 - .0005) * (1 - .001)
    assert result.trades == 1
    assert result.wins == 0
    assert abs(result.final_equity - expected) < 1e-8


def test_max_hold_exit_executes_at_next_bar_open():
    bars = [
        Bar("0", 100, 101, 99, 100, 10),
        Bar("1", 100, 101, 99, 100, 10),
        Bar("2", 120, 121, 119, 120, 10),
    ]
    features = [{"trigger": 1.0}, {"trigger": 0.0}, {"trigger": 0.0}]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .10, .30, 1, .01,
    )
    result = run_backtest(bars, features, genome, initial_cash=1000, fee_rate=0, slippage=0)
    assert result.trades == 1
    assert result.final_equity == 1020.0


def test_final_open_position_is_liquidated_at_last_close():
    bars = [
        Bar("0", 100, 101, 99, 100, 10),
        Bar("1", 100, 101, 99, 100, 10),
        Bar("2", 105, 111, 104, 110, 10),
    ]
    features = [{"trigger": 1.0}, {"trigger": 0.0}, {"trigger": 0.0}]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .10, .30, 5, .01,
    )
    result = run_backtest(bars, features, genome, initial_cash=1000, fee_rate=0, slippage=0)
    assert result.trades == 1
    assert result.final_equity == 1010.0



def test_drawdown_marks_open_positions_at_net_liquidation_value():
    bars = [
        Bar("0", 100, 101, 99, 100, 10),
        Bar("1", 100, 111, 99, 110, 10),
        Bar("2", 110, 111, 109, 110, 10),
        Bar("3", 100, 101, 99, 100, 10),
    ]
    features = [
        {"trigger": 1.0}, {"trigger": 0.0},
        {"trigger": 0.0}, {"trigger": 0.0},
    ]
    genome = Genome(
        Node("gt", children=(Node("feature", "trigger"), Node("const", .5))),
        Node("gt", children=(Node("feature", "trigger"), Node("const", 10))),
        .50, .80, 5, .01,
    )
    fee_rate = .001
    slippage = .0005
    result = run_backtest(
        bars, features, genome, initial_cash=1000,
        fee_rate=fee_rate, slippage=slippage,
    )

    spend = 1000 * .01 / .50
    entry_fee = spend * fee_rate
    entry_fill = 100 * (1 + slippage)
    quantity = (spend - entry_fee) / entry_fill
    free_cash = 1000 - spend
    net_mark_at_peak = free_cash + quantity * 110 * (1 - slippage) * (1 - fee_rate)
    final_equity = free_cash + quantity * 100 * (1 - slippage) * (1 - fee_rate)
    expected_drawdown = (net_mark_at_peak - final_equity) / net_mark_at_peak * 100

    assert result.trades == 1
    assert abs(result.final_equity - final_equity) < 1e-8
    assert abs(result.max_drawdown_pct - expected_drawdown) < 1e-8
