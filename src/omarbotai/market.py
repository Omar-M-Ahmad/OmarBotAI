"""Causal OHLCV feature construction and strict CSV loading."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Bar:
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


FEATURE_NAMES = (
    "ret_1", "ret_2", "ret_4", "ret_8", "body", "upper_wick", "lower_wick",
    "range_pct", "gap", "volume_change", "volume_pressure", "close_location",
    "path_efficiency", "compression", "expansion", "higher_high_count",
    "lower_low_count", "drawdown_from_peak", "rebound_from_trough", "time_sin", "time_cos",
)


def _safe_div(a: float, b: float) -> float:
    return a / b if abs(b) > 1e-12 else 0.0


def _parse_timestamp(value: str) -> datetime | None:
    """Parse ISO timestamps and common Unix second/millisecond/microsecond values."""
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = int(text)
    except ValueError:
        numeric = None
    if numeric is not None:
        if abs(numeric) >= 100_000_000_000_000:
            seconds = numeric / 1_000_000
        elif abs(numeric) >= 100_000_000_000:
            seconds = numeric / 1_000
        else:
            seconds = numeric
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def build_features(bars: list[Bar]) -> list[dict[str, float]]:
    """Build features using only the current completed candle and earlier candles."""
    out: list[dict[str, float]] = []
    closes = [bar.close for bar in bars]
    parsed_times = [_parse_timestamp(bar.timestamp) for bar in bars]

    for index, bar in enumerate(bars):
        previous = bars[index - 1] if index else bar

        def ret(period: int) -> float:
            return (_safe_div(bar.close - closes[index - period], closes[index - period])
                    if index >= period else 0.0)

        window = bars[max(0, index - 8):index + 1]
        path = sum(abs(window[j].close - window[j - 1].close) for j in range(1, len(window)))
        net = abs(window[-1].close - window[0].close) if len(window) > 1 else 0.0
        ranges = [_safe_div(item.high - item.low, item.close) for item in window]
        average_range = sum(ranges) / len(ranges) if ranges else 0.0
        prior = bars[max(0, index - 8):index]
        higher_high_count = sum(1 for item in prior if bar.high > item.high)
        lower_low_count = sum(1 for item in prior if bar.low < item.low)
        peak = max(closes[max(0, index - 20):index + 1])
        trough = min(closes[max(0, index - 20):index + 1])

        timestamp = parsed_times[index]
        # Missing timestamps and synthetic index labels use a deterministic 24-bar cycle.
        hour = ((timestamp.hour + timestamp.minute / 60 + timestamp.second / 3600)
                if timestamp else index % 24)
        angle = hour / 24 * 2 * math.pi
        values = {
            "ret_1": ret(1), "ret_2": ret(2), "ret_4": ret(4), "ret_8": ret(8),
            "body": _safe_div(bar.close - bar.open, bar.open),
            "upper_wick": _safe_div(bar.high - max(bar.open, bar.close), bar.close),
            "lower_wick": _safe_div(min(bar.open, bar.close) - bar.low, bar.close),
            "range_pct": _safe_div(bar.high - bar.low, bar.close),
            "gap": _safe_div(bar.open - previous.close, previous.close),
            "volume_change": _safe_div(bar.volume - previous.volume, previous.volume) if index else 0.0,
            "volume_pressure": _safe_div(bar.volume, sum(item.volume for item in window) / len(window)) - 1.0,
            "close_location": _safe_div(bar.close - bar.low, max(bar.high - bar.low, 1e-12)) * 2 - 1,
            "path_efficiency": _safe_div(net, path),
            "compression": _safe_div(average_range, max(ranges) if ranges else 0.0),
            "expansion": _safe_div(ranges[-1], average_range) - 1.0 if average_range else 0.0,
            "higher_high_count": higher_high_count / 8.0,
            "lower_low_count": lower_low_count / 8.0,
            "drawdown_from_peak": _safe_div(bar.close - peak, peak),
            "rebound_from_trough": _safe_div(bar.close - trough, trough),
            "time_sin": math.sin(angle), "time_cos": math.cos(angle),
        }
        out.append({key: max(-10.0, min(10.0, value if math.isfinite(value) else 0.0))
                    for key, value in values.items()})
    return out


def features_to_arrays(features: list[dict[str, float]]) -> dict[str, np.ndarray]:
    """Convert row-oriented features once, for fast vectorized genome evaluation."""
    names: set[str] = set(FEATURE_NAMES)
    for row in features:
        names.update(row)
    return {
        name: np.fromiter((row.get(name, 0.0) for row in features), dtype=np.float64, count=len(features))
        for name in names
    }


def load_csv(path: str) -> list[Bar]:
    bars: list[Bar] = []
    previous_timestamp: datetime | None = None
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"open", "high", "low", "close", "volume"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}; timestamp is optional")
        has_timestamp = "timestamp" in reader.fieldnames
        for row_number, row in enumerate(reader, start=2):
            try:
                values = {key: float(row[key]) for key in required}
            except (TypeError, ValueError):
                raise ValueError(f"Non-numeric OHLCV value on CSV row {row_number}") from None
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"Non-finite OHLCV value on CSV row {row_number}")
            if min(values["open"], values["high"], values["low"], values["close"]) <= 0 or values["volume"] < 0:
                raise ValueError(f"Invalid OHLCV values on CSV row {row_number}")
            if values["high"] < max(values["open"], values["close"], values["low"]):
                raise ValueError(f"Invalid high price on CSV row {row_number}")
            if values["low"] > min(values["open"], values["close"], values["high"]):
                raise ValueError(f"Invalid low price on CSV row {row_number}")

            timestamp = str(row.get("timestamp", "")).strip() if has_timestamp else f"index:{row_number - 2}"
            if has_timestamp:
                if not timestamp:
                    raise ValueError(f"Missing timestamp on CSV row {row_number}")
                parsed = _parse_timestamp(timestamp)
                if parsed is None:
                    raise ValueError(f"Unrecognized timestamp on CSV row {row_number}: {timestamp!r}")
                if previous_timestamp is not None and parsed <= previous_timestamp:
                    raise ValueError(
                        f"Timestamps must be strictly increasing; duplicate or out-of-order value on CSV row {row_number}"
                    )
                previous_timestamp = parsed
            bars.append(Bar(timestamp, **values))

    if len(bars) < 300:
        raise ValueError(f"At least 300 bars are required; found {len(bars)}")
    return bars
