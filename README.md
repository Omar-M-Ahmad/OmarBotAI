# OmarBotAI

**An evolutionary research lab for inventing spot-trading logic from raw market data.** The system evolves executable expression trees and risk genes rather than selecting from a fixed catalogue of conventional indicators. It is research software, does not place live orders, and makes no promise of returns.

## Install

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -e ".[dev]"

NumPy is installed as a runtime dependency for vectorized strategy evaluation and backtesting.

## Download historical Binance Spot data

    omarbotai download --symbol BTCUSDT --interval 1h --years 5

The downloader uses Binance's public **Spot** archive, requires no API key, and writes data/BTCUSDT_1h.csv. It does not use Futures data.

## Run an evolutionary experiment

    omarbotai --data data/BTCUSDT_1h.csv --population 100 --generations 2

Scale up after confirming runtime and reviewing the report:

    omarbotai --data data/BTCUSDT_1h.csv --population 1000 --generations 20

The console reports generation and individual evaluation progress. A checkpoint is atomically saved after every completed generation to reports/evolution_checkpoint.json. To resume with the exact same CSV and settings:

    omarbotai --data data/BTCUSDT_1h.csv --population 1000 --generations 20 --resume

The checkpoint validates a SHA-256 fingerprint of all candles and the full experiment configuration. Resume is rejected if either differs. The --no-checkpoint option disables checkpoint creation; --checkpoint PATH chooses another checkpoint file.

## Backtest integrity

- The CSV must have at least 300 rows, finite OHLCV values, valid candle bounds, and strictly increasing timestamps when timestamps are supplied.
- Features use only the current completed candle and prior candles. UTC time features are derived from candle timestamps.
- The experiment is split chronologically into **70% training, 15% validation, and 15% final test**. Feature warm-up uses only prior candles across split boundaries.
- Genetic evolution ranks candidates using training only. Validation chooses one champion. The final test segment evaluates that champion once and is never used to rank candidates.
- Entry conditions are evaluated at a candle close and filled at the next candle open with slippage and entry fees.
- Stop-loss and take-profit are checked against OHLC. If both levels trade within one candle that opens between them, stop-loss is assumed first. An opening gap through a stop fills at the worse open; a gap above target is handled at the target price.
- Signal and max-hold exits execute at the next open. Any position still open at the dataset end is liquidated at the final close.
- Fees are applied on entry and exit. Trade win/loss classification includes both fees.
- The simulator does not model order-book depth, partial fills, market impact, exchange outages, or live execution latency. Do not repeatedly tune against the final test segment; use new unseen data for future confirmation.

## Reports

Each completed run overwrites:

- reports/evolution_results.json
- reports/evolution_report.html

The report includes training, validation, and untouched-test metrics, dataset fingerprint, and generation history.
