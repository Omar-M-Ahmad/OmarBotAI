# OmarBotAI

**An evolutionary research lab for inventing spot-trading logic from raw market data.** The system does not select from RSI, MACD, EMA, or a fixed catalogue of named strategies. It evolves executable expression trees built from causal OHLCV-derived primitives, boolean composition, arithmetic operations, and independently inherited risk genes.

> Research software, not a promise of returns. It does not place live orders. A historical result cannot establish future profitability.

## What exists in v0.1

- Genome-based entry and exit programs, risk genes, lineage tracking, mutation, and crossover.
- A population evolution loop with elitism, tournament selection, and coarse genetic-species preservation to reduce premature convergence.
- Raw-price/volume features (returns, candle anatomy, path efficiency, range compression/expansion, relative volume pressure, rolling extremes, and time encoding). No conventional technical indicators are used.
- Long-only spot simulation with fee and slippage assumptions and conservative stop-first intrabar handling.
- Chronological 70/30 train/validation split; finalists are ranked on validation only after evolution.
- JSON and standalone HTML reports.
- Deterministic random seeds and a small test suite.

## Install

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Download historical Binance Spot data

The built-in downloader uses Binance's public **Spot** archive (not Futures), requires no API key, and converts the original 12-column ZIP files into the six-column CSV format used by OmarBotAI. It handles the Spot timestamp change from milliseconds to microseconds, merges archives, sorts candles, and removes duplicate open times. Network downloads use a 180-second per-archive timeout and retry transient failures up to five times with increasing delays. Progress is printed by month. Historical CSV files stay local and are excluded from Git.

```powershell
omarbotai download --symbol BTCUSDT --interval 1h --years 5
```

The default output is `data/BTCUSDT_1h.csv`. If your connection to Binance's archive is slow, increase the timeout or retry count, for example `--timeout 300 --retries 8`. You can choose another symbol, timeframe, period, or output path:

```powershell
omarbotai download --symbol ETHUSDT --interval 15m --years 3 --out data/ETHUSDT_15m.csv
```

After downloading, start the evolutionary run:

```powershell
omarbotai --data data/BTCUSDT_1h.csv --population 1000 --generations 20
```

The downloader uses completed UTC days; the most recent in-progress day is not included.

## Run

CSV requirements: `open,high,low,close,volume`; `timestamp` is optional. Data must be chronological and use one consistent timeframe and market.

```bash
omarbotai --data data/BTCUSDT_1h.csv --population 1000 --generations 20 --cash 1000 --fee 0.001 --slippage 0.0005
```

Synthetic-data smoke test (not a trading-performance test):

```bash
omarbotai --demo-data --population 30 --generations 3
```

PowerShell can also run without installing the console script:

```powershell
python -m omarbotai.cli --demo-data --population 30 --generations 3
```

Reports are written to `reports/evolution_results.json` and `reports/evolution_report.html`.

## Important research controls

1. Evolution sees only the first 70% of the supplied series. The final 30% is validation and must not be repeatedly used to tune the system.
2. Reserve a later, untouched chronological holdout (ideally a different market regime and more than one symbol) for final evaluation. This first release does not claim a fully untouched holdout protocol.
3. The simulator is intentionally simple: long-only, one position at a time, bar-based fills, stop-first if stop and target both occur in one candle. It does not model order-book depth, partial fills, or market impact.
4. Fitness rewards return while penalizing drawdown and insufficient trade count. The $1,000-to-$1,000,000 target is an aspiration, not a pass/fail gate. A strategy that hits it through catastrophic risk or overfit is rejected.
5. “Death” means removal from the current population. It does not erase reproducibility or lineage evidence.
6. Start with a smoke test, then scale to 1,000 brains and more generations on suitable hardware.

## Roadmap

- [ ] Stronger behavioral niching and explicit diversity constraints across market regimes.
- [ ] Multi-symbol and multi-timeframe evaluation.
- [ ] Nested walk-forward and untouched holdout protocol.
- [ ] Trade-level causal explanations and failure-memory dataset.
- [ ] Order-book/trade-flow primitives when historical data is available.
- [ ] Parallel evaluation, checkpoint/resume, and experiment tracking.
- [ ] Paper-trading adapter only after independent validation.

## Design principle

The search space is a small programming language, not a list of hand-written strategies. Evolution composes and mutates rules; it does not guarantee useful market structure exists in the supplied data. Avoid leakage, repeated holdout peeking, and uncorrected multiple testing.
