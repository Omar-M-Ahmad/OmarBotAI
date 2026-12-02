"""Reproducible micro-benchmark for the current NumPy backtest engine.

Run with:
    uv run python scripts/benchmark_backtest.py --candles 43823 --repeats 5

This measures the existing implementation; it does not alter trading logic.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import time

import numpy as np

from omarbotai.backtest import run_backtest
from omarbotai.genetics import Genome, Node
from omarbotai.market import Bar, build_features, load_csv


def make_bars(count: int, seed: int = 42) -> list[Bar]:
    rng = random.Random(seed)
    price = 100.0
    bars = []
    for index in range(count):
        open_price = price
        close = max(0.01, open_price * (1.0 + rng.gauss(0.0001, 0.008)))
        high = max(open_price, close) * (1.0 + rng.random() * 0.003)
        low = min(open_price, close) * (1.0 - rng.random() * 0.003)
        volume = rng.uniform(10.0, 1000.0)
        bars.append(Bar(f"benchmark:{index}", open_price, high, low, close, volume))
        price = close
    return bars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Optional historical OHLCV CSV; otherwise use deterministic synthetic candles")
    parser.add_argument("--candles", type=int, default=10_000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.candles < 300 or args.repeats < 1:
        parser.error("--candles must be >=300 and --repeats must be >=1")

    bars = load_csv(args.data) if args.data else make_bars(args.candles)
    features = build_features(bars)
    genome = Genome(
        Node("gt", children=(Node("feature", "ret_1"), Node("const", 0.001))),
        Node("gt", children=(Node("feature", "ret_1"), Node("const", 10.0))),
        0.02, 0.04, 12, 0.10,
    )

    # Warm up NumPy dispatch and caches; exclude this run from the measurement.
    warmup = run_backtest(bars, features, genome)
    samples = []
    results = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        result = run_backtest(bars, features, genome)
        samples.append(time.perf_counter() - started)
        results.append(result.final_equity)

    median_seconds = statistics.median(samples)
    payload = {
        "benchmark": "numpy_backtest",
        "candles": len(bars),
        "data_source": args.data or "deterministic_synthetic",
        "repeats": args.repeats,
        "warmup_final_equity": warmup.final_equity,
        "median_seconds": median_seconds,
        "candles_per_second": args.candles / median_seconds if median_seconds else None,
        "min_seconds": min(samples),
        "max_seconds": max(samples),
        "final_equity_min": min(results),
        "final_equity_max": max(results),
        "numerically_stable": bool(np.allclose(results, results[0], rtol=0.0, atol=1e-10)),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
