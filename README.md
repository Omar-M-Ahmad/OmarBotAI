# OmarBotAI

**An evolutionary research lab for inventing spot-trading logic from raw market data.** The system evolves executable expression trees and risk genes rather than selecting from a fixed catalogue of conventional indicators. It is research software, does not place live orders, and makes no promise of returns.

## Install

Install the development toolchain with uv (PowerShell and Unix shells):

    uv lock
    uv sync --all-extras

Activate the environment when needed:

    .venv\Scripts\Activate.ps1

The runtime dependency remains NumPy. The optional `dev` extra contains the test, lint, type-check, security and pre-commit tools. Commit the generated `uv.lock` file so local and CI installs resolve the same dependency versions.

NumPy is used for vectorized strategy evaluation and backtesting.

## Download historical Binance Spot data

    omarbotai download --symbol BTCUSDT --interval 1h --years 5

The downloader uses Binance's public **Spot** archive, requires no API key, and writes data/BTCUSDT_1h.csv. It does not use Futures data.

## Run an evolutionary experiment

    omarbotai --data data/BTCUSDT_1h.csv --population 100 --generations 2

Each genome is scored on three disjoint chronological windows inside the first 70% of the dataset. Adjust this with \`--training-folds\` (each window must contain at least 50 candles). The CLI displays progress for each generation and validation candidate.

Scale up only after reviewing candidate acceptance and the report:

    omarbotai --data data/BTCUSDT_1h.csv --population 1000 --generations 20

A generation checkpoint is atomically saved to reports/evolution_checkpoint.json. To resume with the exact same CSV, population, generations, seed, fees, slippage, training-fold and acceptance settings:

    omarbotai --data data/BTCUSDT_1h.csv --population 1000 --generations 20 --resume

The checkpoint validates a SHA-256 fingerprint of all candles and the full experiment configuration. Resume is rejected if either differs. Checkpoints from earlier evolution or genetic-operator versions are intentionally incompatible; start a fresh run after upgrading. The \`--no-checkpoint\` option disables checkpoint creation; \`--checkpoint PATH\` chooses another checkpoint file.


## Genetic programming

- Entry and exit logic are expression trees built from OHLCV-derived features, arithmetic expressions and boolean conditions.
- Mutation edits a selected node or replaces a selected subtree while preserving its numeric/boolean type. It does not routinely discard the complete entry or exit program.
- Crossover swaps compatible typed subtrees between parents and blends risk genes, allowing children to inherit partial logic from both parents.
- Tree growth is bounded to 8 levels and 127 nodes to limit code bloat and excessive evaluation cost.
- Risk genes mutate independently so useful stop, target, holding-time and risk settings can survive.
- The expression trees remain original program logic; this is not a catalogue of fixed trading strategies or a conventional indicator selector.

## Candidate acceptance gates

A candidate is not automatically called a usable strategy just because it ranks first. The default acceptance gates require:

- At least 2 profitable training windows out of 3.
- Positive mean return across training windows after fees and slippage.
- At least 8 closed trades in validation.
- Positive validation return and positive validation Sharpe ratio.
- Validation maximum drawdown no greater than 20%.

The gates are configurable with \`--min-profitable-folds\`, \`--min-validation-trades\`, \`--min-validation-return\`, and \`--max-validation-drawdown\`. They are conservative research filters, not proof of future profitability. A rejected candidate is reported as the best candidate found, not as a winning or deployable strategy.

**The final chronological 15% is withheld unless a candidate passes every training and validation gate.** This prevents repeatedly inspecting the final segment when the current candidate pool is clearly weak.

## Evaluation integrity

- The CSV must have at least 300 rows, finite OHLCV values, valid candle bounds, and strictly increasing timestamps when timestamps are supplied.
- Features use only the current completed candle and prior candles. UTC time features are derived from candle timestamps.
- Data is split chronologically into **70% training, 15% validation, and 15% final diagnostic test**.
- The 70% training segment is divided into non-overlapping chronological windows. Every genome is tested independently in each window from a fresh cash balance; robust fitness rewards a strong median result and penalizes instability and losing windows.
- Validation evaluates only the top 25 distinct training candidates. Every finalist is checked against all acceptance gates; the highest validation-ranked candidate that passes is selected. If none pass, the run is rejected.
- **The final 15% in the current BTC dataset has appeared in previous reports. It is therefore a diagnostic period, not a pristine unseen test.** Reserve genuinely new future data for final confirmation.
- A buy-and-hold BTC benchmark is included for training windows and validation. The final-period benchmark is calculated only when a candidate passes the acceptance gates.
- Entry conditions are evaluated at a candle close and filled at the next candle open with slippage and entry fees.
- Stop-loss and take-profit are checked against OHLC. If both levels trade within one candle that opens between them, stop-loss is assumed first. An opening gap through a stop fills at the worse open; a gap above target is handled at the target price.
- Signal and max-hold exits execute at the next open. Any position still open at a segment end is liquidated at the final close.
- Fees are applied on entry and exit. Trade win/loss classification includes both fees.
- The simulator does not model order-book depth, partial fills, market impact, exchange outages, or live execution latency.

## Reports

Each completed run overwrites:

- reports/evolution_results.json
- reports/evolution_report.html

The report includes the dataset fingerprint, chronological training windows, per-window strategy and buy-and-hold metrics, candidate acceptance decision, rejection reasons, distinct validation-candidate count, and generation history.


## Stage 08 — Behavioural evolution and learning memory

- Behavioural diversity is measured from observed returns by market regime, trade frequency, exposure and drawdown. Structurally different expression trees that trade alike share a behavioural niche.
- Elites are selected from distinct behavioural niches before the remaining elite slots are filled by fitness rank. Mutation probability adapts to behavioural diversity (30%, 45%, or 60%) to increase exploration when behaviour collapses.
- A bounded persistent memory records repeated behavioural outcomes, mean/best fitness, and failure frequency. Repeatedly weak behaviours receive a small selection penalty; unseen behaviours receive a small exploration bonus. The default base path is reports/behavior_memory.json. Each experiment writes to a separate scope-specific file derived from the dataset fingerprint, fee, slippage and training-fold count. Memory is embedded in checkpoints and restored on resume. Use --memory PATH to choose another base path.
- The report records regime labels, behavioural diversity, memory observation counts, and per-generation diversity. The memory is experimental selection guidance, not a learned causal explanation of market moves and not evidence of predictive skill.
- Market-regime labels are retrospective descriptors of each training window (trend and volatility). They are used only to group historical evaluation results; they are not future-known trading signals.


## Stage 09 — Dataset-scoped evolutionary memory

- Persistent behaviour memory is isolated by a deterministic scope containing the complete OHLCV dataset SHA-256, fee rate, slippage and training-fold count. A change in any of these creates a different memory file, preventing outcomes from one market or execution-cost model from biasing another.
- The `--memory` argument now specifies a **base path**. For example, `--memory reports/behavior_memory.json` creates files such as `reports/behavior_memory.<scope-id>.json`. Multiple datasets can safely share the same base path without overwriting one another.
- The on-disk memory envelope is version 2 and validates its scope before loading. Older unscoped version-1 memory files are not imported automatically because their market provenance is unknown; they remain untouched. Checkpoint-embedded memory remains authoritative when resuming an experiment.
- This isolation improves experimental integrity; it does not increase predictive skill or establish that a behaviour will remain profitable.


## Stage 10 — Cross-market and cross-timeframe transfer evaluation

Evolution on one market does not establish that a genome generalizes. Stage 10 adds a separate transfer evaluator that loads a source `evolution_results.json`, requires its candidate to have passed the source acceptance gates, freezes that genome, and evaluates it unchanged on one or more independent OHLCV datasets.

Example (after a source experiment has been accepted):

    omarbotai generalize --source reports/evolution_results.json --target ETHUSDT_1h=data/ETHUSDT_1h.csv --target BTCUSDT_4h=data/BTCUSDT_4h.csv

The command writes `reports/generalization/generalization_results.json` and `reports/generalization/generalization_report.html`. It compares the frozen strategy with buy-and-hold on each target, including fees and slippage, and records each target's SHA-256 fingerprint, candle count, period, return, drawdown, Sharpe ratio, trade count and excess return.

Important controls:

- The source candidate must have passed its original training and validation gates. Rejected candidates cannot be presented as transferable.
- The target dataset must have at least 300 candles and a different full-data fingerprint from the source.
- The report flags whether source and target calendar periods overlap. A cross-timeframe run on the same dates is a useful transfer diagnostic, but it is not an independent future-period test.
- The genome is not retrained, mutated, re-ranked or tuned on target data. Every target is a one-pass out-of-domain diagnostic.
- Use explicit labels to identify both symbol and timeframe (for example, `ETHUSDT_1h`). Labels are descriptive; the CSV remains the actual data source.
- A positive result on one target is not proof of generalization to all markets, future periods, or live execution. Do not tune against a target and continue calling that same target unseen.

This command evaluates transfer of an already selected genome; it does not yet evolve a single genome jointly across multiple markets. Multi-market co-evolution should only be considered after transfer results establish a repeatable baseline.

## Engineering quality

- **uv** manages the environment and reproducible dependency lock; **Ruff** handles linting and formatting; **Pyright** checks source types.
- **Pytest + Hypothesis** cover deterministic examples and generated numerical edge cases. **pytest-xdist** parallelizes the suite and **Coverage.py** reports line and branch coverage.
- **Bandit** scans source for common security issues. **Pre-commit** runs Ruff and repository hygiene hooks before commits.
- GitHub Actions runs the quality pipeline on pushes and pull requests for Python 3.10–3.12. Dependabot checks uv dependencies and GitHub Actions weekly.
- Run locally with `uv run pytest -n auto --cov=omarbotai --cov-branch`, `uv run ruff check src tests`, `uv run pyright src`, and `uv run bandit -r src -c pyproject.toml -ll`.
- Install hooks with `uv run pre-commit install`; run all hooks with `uv run pre-commit run --all-files`.

### Performance policy

The current backtester already uses NumPy arrays and vectorized expression evaluation. No Polars, DuckDB, Parquet, Numba or Optuna dependency is added until profiling identifies a concrete bottleneck and a benchmark demonstrates a measurable benefit without changing trade-level results. The current benchmark harness is:

    uv run python scripts/benchmark_backtest.py --data data/BTCUSDT_1h.csv --repeats 5

Record the JSON output before and after any optimization, and require numerical equivalence of final equity and trade metrics. The benchmark is a measurement tool, not evidence of a speedup until it has actually been run.
