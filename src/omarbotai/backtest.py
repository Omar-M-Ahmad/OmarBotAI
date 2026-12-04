"""Vectorized, causal long-only spot backtester with conservative intrabar fills."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np

from .genetics import Genome
from .market import Bar, features_to_arrays


@dataclass(frozen=True)
class MarketArrays:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    @classmethod
    def from_bars(cls, bars: list[Bar]) -> "MarketArrays":
        return cls(
            np.fromiter((bar.open for bar in bars), dtype=np.float64, count=len(bars)),
            np.fromiter((bar.high for bar in bars), dtype=np.float64, count=len(bars)),
            np.fromiter((bar.low for bar in bars), dtype=np.float64, count=len(bars)),
            np.fromiter((bar.close for bar in bars), dtype=np.float64, count=len(bars)),
        )


@dataclass
class Result:
    initial_cash: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    trades: int
    wins: int
    win_rate_pct: float
    fees_paid: float
    exposure_pct: float
    fitness: float = 0.0


def _as_feature_arrays(features: list[dict[str, float]] | dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if isinstance(features, dict):
        return features
    return features_to_arrays(features)


def run_backtest(
    bars: list[Bar],
    features: list[dict[str, float]] | dict[str, np.ndarray],
    genome: Genome,
    initial_cash: float = 1000.0,
    fee_rate: float = .001,
    slippage: float = .0005,
    market: MarketArrays | None = None,
) -> Result:
    """Evaluate close-of-bar signals at the following bar's open.

    Stops/targets are checked against each candle's OHLC. If both are touched in
    one candle that opens between them, stop-loss wins. A stop gap fills at the
    worse opening price. Signal/time exits execute at the next open; final positions
    are liquidated at the last close. Entry and exit fees both affect win/loss counts.
    """
    if not all(np.isfinite(value) for value in (initial_cash, fee_rate, slippage)):
        raise ValueError("Cash, fee, and slippage must be finite")
    if initial_cash <= 0 or not (0 <= fee_rate < 1) or not (0 <= slippage < 1):
        raise ValueError("Cash must be positive; fee and slippage must be in [0, 1)")
    if not bars:
        raise ValueError("Backtest requires at least one candle")

    market = market or MarketArrays.from_bars(bars)
    count = len(bars)
    market_values: dict[str, np.ndarray] = {}
    for name in ("open", "high", "low", "close"):
        values = np.asarray(getattr(market, name), dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"Market {name} prices must be one-dimensional")
        if len(values) != count:
            raise ValueError(f"Market {name} prices must match the number of bars")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Market {name} prices must contain only finite values")
        market_values[name] = values

    market = MarketArrays(**market_values)
    if any(np.any(values <= 0) for name, values in market_values.items()):
        raise ValueError("OHLC prices must be strictly positive")
    if np.any(market.high < np.maximum.reduce((market.open, market.close, market.low))):
        raise ValueError("Each candle high must be at least its open, close, and low")
    if np.any(market.low > np.minimum.reduce((market.open, market.close, market.high))):
        raise ValueError("Each candle low must be at most its open, close, and high")

    feature_arrays = _as_feature_arrays(features)
    for name, values in feature_arrays.items():
        try:
            array = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"Feature {name!r} must contain numeric values") from None
        if array.ndim != 1 or len(array) != count:
            raise ValueError(f"Feature {name!r} must be a one-dimensional array matching the bars")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Feature {name!r} must contain only finite values")
        feature_arrays[name] = array

    genome_values = (genome.stop_loss, genome.take_profit, genome.risk_fraction)
    if not all(np.isfinite(value) for value in genome_values):
        raise ValueError("Genome risk parameters must be finite")
    if not (0 < genome.stop_loss < 1 and 0 < genome.take_profit < 1):
        raise ValueError("Genome stop-loss and take-profit must be in (0, 1)")
    if not (0 < genome.risk_fraction <= 1) or genome.max_hold < 1:
        raise ValueError("Genome risk fraction must be in (0, 1] and max_hold must be positive")

    entry_signals = np.broadcast_to(
        np.asarray(genome.entry.evaluate_array(feature_arrays), dtype=bool), (count,)
    )
    exit_signals = np.broadcast_to(
        np.asarray(genome.exit.evaluate_array(feature_arrays), dtype=bool), (count,)
    )
    entry_indices = np.flatnonzero(entry_signals[:-1])  # Last candle has no next open to execute at.

    cash = float(initial_cash)
    fees_paid = 0.0
    trades = 0
    wins = 0
    exposure_bars = 0
    equity_curve = np.full(count, initial_cash, dtype=np.float64)
    signal_cursor = 0
    signal_position = 0

    while signal_position < len(entry_indices) and cash > 1e-12:
        signal_index = int(entry_indices[signal_position])
        signal_position += 1
        if signal_index < signal_cursor:
            continue
        entry_index = signal_index + 1
        if entry_index >= count:
            break

        entry_fill = market.open[entry_index] * (1.0 + slippage)
        budget = min(cash, cash * genome.risk_fraction / max(genome.stop_loss, .003))
        spend = min(cash, max(0.0, budget))
        entry_fee = spend * fee_rate
        quantity = max(0.0, (spend - entry_fee) / entry_fill)
        if quantity <= 0:
            break
        cash_before_trade = cash
        cash -= spend
        fees_paid += entry_fee
        stop_price = entry_fill * (1.0 - genome.stop_loss)
        target_price = entry_fill * (1.0 + genome.take_profit)

        last_held_index = min(count - 1, entry_index + max(1, genome.max_hold) - 1)
        window = slice(entry_index, last_held_index + 1)
        stop_hits = market.low[window] <= stop_price
        target_hits = market.high[window] >= target_price
        exit_hits = exit_signals[window]
        event_mask = stop_hits | target_hits | exit_hits
        event_offsets = np.flatnonzero(event_mask)
        event_index = (entry_index + int(event_offsets[0])) if len(event_offsets) else last_held_index
        offset = event_index - entry_index
        stop_hit = bool(stop_hits[offset])
        target_hit = bool(target_hits[offset])

        if stop_hit and market.open[event_index] <= stop_price:
            # A gap through the stop is known to happen first: fill at the worse open.
            raw_exit = float(market.open[event_index])
            exit_index = event_index
        elif target_hit and market.open[event_index] >= target_price:
            # A target gap is known to happen first; do not assume price improvement.
            raw_exit = target_price
            exit_index = event_index
        elif stop_hit:
            # If both levels trade after an open between them, assume stop-first.
            raw_exit = stop_price
            exit_index = event_index
        elif target_hit:
            raw_exit = target_price
            exit_index = event_index
        else:
            # Exit rule or max-hold timeout is known only after this candle closes.
            if event_index + 1 < count:
                raw_exit = float(market.open[event_index + 1])
                exit_index = event_index + 1
            else:
                raw_exit = float(market.close[event_index])
                exit_index = event_index

        exit_fill = raw_exit * (1.0 - slippage)
        proceeds = quantity * exit_fill
        exit_fee = proceeds * fee_rate
        cash += proceeds - exit_fee
        fees_paid += exit_fee
        trades += 1
        wins += int(proceeds - exit_fee - spend > 0.0)
        exposure_bars += event_index - entry_index + 1

        # Mark to market until the event candle closes; the account is cash thereafter.
        # Mark positions at net liquidation value, not gross market value.
        # This keeps unrealized equity, drawdown, and Sharpe consistent with
        # the slippage and exit-fee assumptions used by actual sell fills.
        equity_curve[entry_index:event_index + 1] = (
            cash_before_trade - spend
            + quantity * market.close[entry_index:event_index + 1]
            * (1.0 - slippage) * (1.0 - fee_rate)
        )
        equity_curve[exit_index:] = cash
        # A signal on the candle with an intrabar exit may act at that candle's close.
        signal_cursor = event_index if exit_index == event_index else exit_index
        signal_position = int(np.searchsorted(entry_indices, signal_cursor, side="left"))

    # No signal on the final candle can open a trade without a following candle.
    equity_curve[-1] = cash
    peaks = np.maximum.accumulate(np.maximum(equity_curve, initial_cash))
    drawdowns = np.divide(peaks - equity_curve, peaks, out=np.zeros_like(peaks), where=peaks > 0)
    max_drawdown = float(np.max(drawdowns)) if len(drawdowns) else 0.0
    if count > 1:
        returns = np.divide(np.diff(equity_curve), equity_curve[:-1], out=np.zeros(count - 1),
                            where=equity_curve[:-1] > 0)
        volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
        sharpe = float(np.mean(returns) / volatility * sqrt(365 * 24)) if volatility > 1e-12 else 0.0
    else:
        sharpe = 0.0

    final_equity = float(equity_curve[-1])
    return Result(
        initial_cash=float(initial_cash), final_equity=final_equity,
        total_return_pct=(final_equity / initial_cash - 1.0) * 100.0,
        max_drawdown_pct=max_drawdown * 100.0, sharpe_ratio=sharpe,
        trades=trades, wins=wins, win_rate_pct=(wins / trades * 100.0) if trades else 0.0,
        fees_paid=fees_paid, exposure_pct=exposure_bars / max(1, count) * 100.0,
    )


def score(result: Result) -> float:
    if result.trades < 3:
        return -100.0 + result.trades
    return (result.total_return_pct - 1.35 * result.max_drawdown_pct
            + min(max(result.sharpe_ratio, -2), 4) * 2.0 - max(0, 8 - result.trades) * 1.5)



def buy_and_hold(
    bars: list[Bar],
    initial_cash: float = 1000.0,
    fee_rate: float = .001,
    slippage: float = .0005,
) -> Result:
    """Buy BTC at the first candle open and liquidate at the final close, including costs."""
    if len(bars) < 2:
        raise ValueError("Buy-and-hold benchmark requires at least two candles")
    if initial_cash <= 0 or not (0 <= fee_rate < 1) or not (0 <= slippage < 1):
        raise ValueError("Cash must be positive; fee and slippage must be in [0, 1)")

    market = MarketArrays.from_bars(bars)
    entry_fill = float(market.open[0]) * (1.0 + slippage)
    entry_fee = initial_cash * fee_rate
    quantity = (initial_cash - entry_fee) / entry_fill
    exit_fill = float(market.close[-1]) * (1.0 - slippage)
    proceeds = quantity * exit_fill
    exit_fee = proceeds * fee_rate
    final_equity = proceeds - exit_fee

    # Mark each candle at estimated liquidation value, including exit slippage and fees.
    marked_equity = quantity * market.close * (1.0 - slippage) * (1.0 - fee_rate)
    equity_curve = np.concatenate(([float(initial_cash)], marked_equity))
    peaks = np.maximum.accumulate(np.maximum(equity_curve, initial_cash))
    drawdowns = np.divide(peaks - equity_curve, peaks, out=np.zeros_like(peaks), where=peaks > 0)
    max_drawdown = float(np.max(drawdowns))
    returns = np.divide(np.diff(equity_curve), equity_curve[:-1], out=np.zeros(len(equity_curve) - 1),
                        where=equity_curve[:-1] > 0)
    volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    sharpe = float(np.mean(returns) / volatility * sqrt(365 * 24)) if volatility > 1e-12 else 0.0

    return Result(
        initial_cash=float(initial_cash),
        final_equity=float(final_equity),
        total_return_pct=(final_equity / initial_cash - 1.0) * 100.0,
        max_drawdown_pct=max_drawdown * 100.0,
        sharpe_ratio=sharpe,
        trades=1,
        wins=int(final_equity > initial_cash),
        win_rate_pct=100.0 if final_equity > initial_cash else 0.0,
        fees_paid=entry_fee + exit_fee,
        exposure_pct=100.0,
        fitness=0.0,
    )
