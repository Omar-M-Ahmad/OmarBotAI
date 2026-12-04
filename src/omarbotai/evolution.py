"""Evolution engine with multi-window training, isolated selection, and resumable checkpoints."""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Callable

import numpy as np

from .backtest import MarketArrays, buy_and_hold, run_backtest, score
from .genetics import Genome, crossover, genome_signature, mutate, species_signature
from .market import Bar, build_features, features_to_arrays

ProgressCallback = Callable[[dict], None]
CHECKPOINT_VERSION = 5
DEFAULT_FINALIST_COUNT = 25


def _fingerprint(bars: list[Bar]) -> str:
    digest = hashlib.sha256()
    for bar in bars:
        row = "|".join((bar.timestamp, format(bar.open, ".17g"), format(bar.high, ".17g"),
                        format(bar.low, ".17g"), format(bar.close, ".17g"), format(bar.volume, ".17g")))
        digest.update(row.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _memory_scope(data_hash: str, fee: float, slippage: float, training_folds: int) -> dict:
    """Identify the market data and evaluation assumptions a memory can safely learn from."""
    return {
        "data_sha256": data_hash,
        "fee_rate": float(fee),
        "slippage": float(slippage),
        "training_folds": int(training_folds),
        "memory_algorithm_version": 1,
    }


def _scoped_memory_path(base_path: Path, scope: dict) -> tuple[Path, str]:
    """Give each dataset/evaluation scope an independent persistent memory file."""
    canonical = json.dumps(scope, sort_keys=True, separators=(",", ":"))
    scope_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    if base_path.suffix:
        path = base_path.with_name(f"{base_path.stem}.{scope_id}{base_path.suffix}")
    else:
        path = base_path.with_name(f"{base_path.name}.{scope_id}")
    return path, scope_id


def _nested_tuple(value):
    return tuple(_nested_tuple(item) for item in value) if isinstance(value, list) else value


def _write_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def _report_progress(callback: ProgressCallback | None, **event: object) -> None:
    if callback is not None:
        callback(dict(event))


def _evaluate(genome: Genome, bars: list[Bar], features: dict, market: MarketArrays,
              cash: float, fee: float, slippage: float) -> dict:
    result = run_backtest(bars, features, genome, cash, fee, slippage, market=market)
    result.fitness = score(result)
    return asdict(result)


def _slice_features(features: dict, start: int, end: int) -> dict:
    return {name: values[start:end] for name, values in features.items()}


def _build_training_windows(
    bars: list[Bar],
    features: dict,
    train_end: int,
    fold_count: int,
) -> list[tuple[int, int, list[Bar], dict, MarketArrays, str]]:
    if fold_count < 2:
        raise ValueError("training_folds must be at least 2")
    boundaries = [round(index * train_end / fold_count) for index in range(fold_count + 1)]
    provisional = []
    for index in range(fold_count):
        start, end = boundaries[index], boundaries[index + 1]
        window_bars = bars[start:end]
        if len(window_bars) < 50:
            raise ValueError("Each chronological training fold must contain at least 50 candles")
        closes = np.asarray([bar.close for bar in window_bars], dtype=float)
        returns = np.diff(closes) / np.maximum(closes[:-1], 1e-12)
        volatility = float(np.std(returns)) if len(returns) else 0.0
        trend_return = float((closes[-1] / closes[0] - 1.0) * 100.0)
        provisional.append((start, end, window_bars, _slice_features(features, start, end),
                            MarketArrays.from_bars(window_bars), trend_return, volatility))
    volatility_median = float(np.median([item[6] for item in provisional]))
    windows = []
    for start, end, window_bars, fold_features, market, trend_return, volatility in provisional:
        trend = "bull" if trend_return >= 2.0 else "bear" if trend_return <= -2.0 else "sideways"
        volatility_band = "high_volatility" if volatility > volatility_median else "low_volatility"
        windows.append((start, end, window_bars, fold_features, market, f"{trend}_{volatility_band}"))
    return windows


def _evaluate_training_windows(
    genome: Genome,
    windows: list[tuple[int, int, list[Bar], dict, MarketArrays, str]],
    cash: float,
    fee: float,
    slippage: float,
) -> dict:
    fold_results = []
    for fold_number, (start, end, bars, features, market, regime) in enumerate(windows, start=1):
        metrics = _evaluate(genome, bars, features, market, cash, fee, slippage)
        fold_results.append({
            "fold": fold_number,
            "regime": regime,
            "start_timestamp": bars[0].timestamp,
            "end_timestamp": bars[-1].timestamp,
            "metrics": metrics,
        })

    metrics_list = [item["metrics"] for item in fold_results]
    returns = [float(item["total_return_pct"]) for item in metrics_list]
    fitness_values = [float(item["fitness"]) for item in metrics_list]
    total_trades = sum(int(item["trades"]) for item in metrics_list)
    total_wins = sum(int(item["wins"]) for item in metrics_list)
    profitable_folds = sum(value > 0 for value in returns)
    # Score chronological consistency and consistency across classified regimes.
    robust_fitness = (
        median(fitness_values)
        - 0.50 * pstdev(fitness_values)
        - 2.0 * (len(returns) - profitable_folds)
    )
    grouped_regimes: dict[str, list[dict]] = {}
    for fold in fold_results:
        grouped_regimes.setdefault(fold["regime"], []).append(fold["metrics"])
    regime_summary = {}
    regime_fitness = []
    losing_regimes = 0
    for label, members in sorted(grouped_regimes.items()):
        regime_return = fmean(float(item["total_return_pct"]) for item in members)
        regime_score = median(float(item["fitness"]) for item in members)
        regime_fitness.append(regime_score)
        losing_regimes += regime_return <= 0
        regime_summary[label] = {
            "windows": len(members), "mean_return_pct": regime_return,
            "median_fitness": regime_score,
            "profitable_windows": sum(float(item["total_return_pct"]) > 0 for item in members),
        }
    regime_robust_fitness = median(regime_fitness) - 0.50 * pstdev(regime_fitness) - 2.0 * losing_regimes
    composite_fitness = 0.75 * robust_fitness + 0.25 * regime_robust_fitness
    mean_return = fmean(returns)

    return {
        "initial_cash": float(cash),
        "final_equity": float(cash * (1.0 + mean_return / 100.0)),
        "total_return_pct": mean_return,
        "median_return_pct": median(returns),
        "worst_fold_return_pct": min(returns),
        "best_fold_return_pct": max(returns),
        "max_drawdown_pct": max(float(item["max_drawdown_pct"]) for item in metrics_list),
        "sharpe_ratio": median(float(item["sharpe_ratio"]) for item in metrics_list),
        "trades": total_trades,
        "wins": total_wins,
        "win_rate_pct": total_wins / total_trades * 100.0 if total_trades else 0.0,
        "fees_paid": sum(float(item["fees_paid"]) for item in metrics_list),
        "exposure_pct": fmean(float(item["exposure_pct"]) for item in metrics_list),
        "fitness": composite_fitness,
        "chronological_fitness": robust_fitness,
        "regime_fitness": regime_robust_fitness,
        "regime_summary": regime_summary,
        "regime_count": len(regime_summary),
        "losing_regimes": losing_regimes,
        "fold_count": len(fold_results),
        "profitable_folds": profitable_folds,
        "mean_fold_fitness": fmean(fitness_values),
        "fold_fitness_dispersion": pstdev(fitness_values),
        "folds": fold_results,
    }


def _selection_rejection_reasons(
    train: dict,
    validation: dict,
    min_validation_trades: int,
    min_profitable_folds: int,
    min_validation_return_pct: float,
    max_validation_drawdown_pct: float,
) -> list[str]:
    """Return explicit reasons why a validation-selected candidate is not deployable."""
    reasons = []
    if int(train["profitable_folds"]) < min_profitable_folds:
        reasons.append(
            f"Only {train['profitable_folds']}/{train['fold_count']} training windows were profitable; "
            f"at least {min_profitable_folds} are required."
        )
    if float(train["total_return_pct"]) <= 0:
        reasons.append("Mean training-window return is not positive after costs.")
    if int(validation["trades"]) < min_validation_trades:
        reasons.append(
            f"Validation has {validation['trades']} trades; at least {min_validation_trades} are required."
        )
    if float(validation["total_return_pct"]) <= min_validation_return_pct:
        reasons.append(
            f"Validation return {validation['total_return_pct']:.2f}% does not exceed "
            f"the required {min_validation_return_pct:.2f}%."
        )
    if float(validation["sharpe_ratio"]) <= 0:
        reasons.append("Validation Sharpe ratio is not positive.")
    if float(validation["max_drawdown_pct"]) > max_validation_drawdown_pct:
        reasons.append(
            f"Validation drawdown {validation['max_drawdown_pct']:.2f}% exceeds "
            f"the {max_validation_drawdown_pct:.2f}% limit."
        )
    return reasons


def _select_validation_candidate(
    finalists: list[dict],
    min_validation_trades: int,
    min_profitable_folds: int,
    min_validation_return_pct: float,
    max_validation_drawdown_pct: float,
) -> tuple[dict, bool]:
    """Choose the highest-ranked candidate that passes every acceptance gate.

    Validation fitness determines ranking, but eligibility is checked for every
    finalist. A high-ranked candidate that fails a gate must not hide a lower-
    ranked candidate that satisfies all gates.
    """
    if not finalists:
        raise ValueError("At least one validation finalist is required")

    for candidate in finalists:
        reasons = _selection_rejection_reasons(
            candidate["train"], candidate["validation"], min_validation_trades,
            min_profitable_folds, min_validation_return_pct, max_validation_drawdown_pct,
        )
        candidate["selection"] = {"accepted": not reasons, "rejection_reasons": reasons}

    for candidate in finalists:  # finalists are already sorted by validation fitness
        if candidate["selection"]["accepted"]:
            return candidate, True
    return finalists[0], False


def _behavior_signature(metrics: dict) -> tuple:
    """Coarse phenotype fingerprint based on observed trading behaviour, not ancestry."""
    regimes = metrics.get("regime_summary", {})
    regime_bins = tuple(
        (label, round(float(item["mean_return_pct"]) * 2),
         int(item["profitable_windows"]))
        for label, item in sorted(regimes.items())
    )
    return (
        regime_bins,
        int(metrics.get("trades", 0)) // 3,
        round(float(metrics.get("exposure_pct", 0.0)) / 5.0),
        round(float(metrics.get("max_drawdown_pct", 0.0))),
    )


def _memory_adjustment(raw_fitness: float, memory_record: dict | None) -> float:
    """Apply a small, bounded repeat-outcome adjustment to selection fitness."""
    if not memory_record:
        return raw_fitness + 0.15
    average = float(memory_record.get("mean_fitness", 0.0))
    failure_rate = float(memory_record.get("failure_rate", 0.0))
    failure_penalty = min(0.60, max(0.0, -average) * 0.02 + failure_rate * 0.15)
    success_credit = min(0.10, max(0.0, average) * 0.005)
    return raw_fitness - failure_penalty + success_credit


def _update_behavior_memory(memory: dict, signature: tuple, metrics: dict) -> None:
    key = json.dumps(signature, separators=(",", ":"), sort_keys=True)
    record = memory.setdefault(key, {
        "samples": 0, "mean_fitness": 0.0, "best_fitness": float("-inf"),
        "profitable_samples": 0, "failure_samples": 0,
    })
    samples = int(record["samples"]) + 1
    fitness = float(metrics["fitness"])
    record["samples"] = samples
    record["mean_fitness"] += (fitness - float(record["mean_fitness"])) / samples
    record["best_fitness"] = max(float(record["best_fitness"]), fitness)
    failed = float(metrics["total_return_pct"]) <= 0 or int(metrics.get("losing_regimes", 0)) > 0
    record["failure_samples"] = int(record["failure_samples"]) + int(failed)
    record["profitable_samples"] = int(record["profitable_samples"]) + int(not failed)
    record["failure_rate"] = record["failure_samples"] / samples
    if len(memory) > 2048:
        memory.pop(next(iter(memory)))


def _behavior_diversity(ranked: list[tuple]) -> float:
    if not ranked:
        return 0.0
    return len({_behavior_signature(item[2]) for item in ranked}) / len(ranked)


def _benchmark_summary(
    windows: list[tuple[int, int, list[Bar], dict, MarketArrays, str]],
    validation: list[Bar],
    cash: float,
    fee: float,
    slippage: float,
) -> dict:
    training_folds = []
    for index, (_, _, fold_bars, _, _, regime) in enumerate(windows, start=1):
        training_folds.append({
            "fold": index,
            "regime": regime,
            "start_timestamp": fold_bars[0].timestamp,
            "end_timestamp": fold_bars[-1].timestamp,
            **asdict(buy_and_hold(fold_bars, cash, fee, slippage)),
        })
    return {
        "method": "Buy and hold BTC from the first candle open to the final candle close, including fees and slippage.",
        "training": {
            "folds": training_folds,
            "mean_return_pct": fmean(item["total_return_pct"] for item in training_folds),
            "profitable_folds": sum(item["total_return_pct"] > 0 for item in training_folds),
        },
        "validation": asdict(buy_and_hold(validation, cash, fee, slippage)),
    }


def evolve(
    bars: list[Bar],
    population_size: int = 1000,
    generations: int = 20,
    seed: int = 42,
    initial_cash: float = 1000.0,
    fee: float = .001,
    slippage: float = .0005,
    elite_fraction: float = .08,
    tournament_size: int = 5,
    checkpoint_path: str | Path | None = "reports/evolution_checkpoint.json",
    resume: bool = False,
    progress_callback: ProgressCallback | None = None,
    training_folds: int = 3,
    min_validation_trades: int = 8,
    min_profitable_folds: int = 2,
    min_validation_return_pct: float = 0.0,
    max_validation_drawdown_pct: float = 20.0,
    behavior_memory_path: str | Path | None = None,
) -> dict:
    if population_size < 10 or generations < 1:
        raise ValueError("population_size must be >=10 and generations >=1")
    if len(bars) < 300:
        raise ValueError("At least 300 bars are required")
    if initial_cash <= 0 or not (0 <= fee < 1) or not (0 <= slippage < 1):
        raise ValueError("Cash must be positive; fee and slippage must be in [0, 1)")
    if not (0 < elite_fraction < 1) or tournament_size < 1:
        raise ValueError("elite_fraction must be in (0, 1) and tournament_size must be positive")
    if training_folds < 2:
        raise ValueError("training_folds must be at least 2")
    if min_validation_trades < 1:
        raise ValueError("min_validation_trades must be positive")
    if not 1 <= min_profitable_folds <= training_folds:
        raise ValueError("min_profitable_folds must be between 1 and training_folds")
    if not np.isfinite(min_validation_return_pct):
        raise ValueError("min_validation_return_pct must be finite")
    if not np.isfinite(max_validation_drawdown_pct) or max_validation_drawdown_pct <= 0:
        raise ValueError("max_validation_drawdown_pct must be positive and finite")

    train_end = int(len(bars) * .70)
    validation_end = int(len(bars) * .85)
    train = bars[:train_end]
    validation = bars[train_end:validation_end]
    test = bars[validation_end:]
    if min(len(train), len(validation), len(test)) < 50:
        raise ValueError("The 70/15/15 split requires at least 50 candles in each segment")
    if train_end // training_folds < 50:
        raise ValueError("Each training fold must contain at least 50 candles; reduce --training-folds")

    config = {
        "population_size": population_size, "generations": generations, "seed": seed,
        "initial_cash": initial_cash, "fee_rate": fee, "slippage": slippage,
        "elite_fraction": elite_fraction, "tournament_size": tournament_size,
        "train_fraction": .70, "validation_fraction": .15, "test_fraction": .15,
        "training_folds": training_folds, "finalist_count": DEFAULT_FINALIST_COUNT,
        "min_validation_trades": min_validation_trades,
        "min_profitable_folds": min_profitable_folds,
        "min_validation_return_pct": min_validation_return_pct,
        "max_validation_drawdown_pct": max_validation_drawdown_pct,
    }
    data_hash = _fingerprint(bars)
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    rng = random.Random(seed)
    history: list[dict] = []
    behavior_memory: dict = {}
    memory_base_path = Path(behavior_memory_path) if behavior_memory_path is not None else None
    memory_scope = _memory_scope(data_hash, fee, slippage, training_folds)
    if memory_base_path is not None:
        memory_file, memory_scope_id = _scoped_memory_path(memory_base_path, memory_scope)
    else:
        memory_file, memory_scope_id = None, None
    next_id = population_size
    completed_generations = 0

    if resume:
        if checkpoint is None or not checkpoint.exists():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found at {checkpoint}")
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("Checkpoint version is incompatible with multi-window evolution; start a new run")
        if saved.get("data_sha256") != data_hash:
            raise ValueError("Checkpoint data fingerprint does not match this CSV; refusing an unsafe resume")
        if saved.get("config") != config:
            raise ValueError("Checkpoint settings differ from this run; reuse the original settings to resume")
        completed_generations = int(saved["completed_generations"])
        if completed_generations > generations:
            raise ValueError("Checkpoint has more completed generations than the requested run")
        population = [Genome.from_dict(item) for item in saved["population"]]
        if len(population) != population_size:
            raise ValueError("Checkpoint population size is invalid")
        history = list(saved.get("history", []))
        behavior_memory = dict(saved.get("behavior_memory", {}))
        next_id = int(saved["next_id"])
        rng.setstate(_nested_tuple(saved["rng_state"]))
        _report_progress(progress_callback, phase="resumed", completed=completed_generations,
                         generations=generations, checkpoint=str(checkpoint))
    else:
        if memory_file is not None and memory_file.exists():
            saved_memory = json.loads(memory_file.read_text(encoding="utf-8"))
            if (
                saved_memory.get("memory_version") != 2
                or saved_memory.get("scope") != memory_scope
                or not isinstance(saved_memory.get("entries"), dict)
            ):
                raise ValueError("Behaviour memory file has an unsupported format or mismatched scope")
            behavior_memory = dict(saved_memory["entries"])
        population = [Genome.random(rng, index) for index in range(population_size)]

    _report_progress(progress_callback, phase="features", total=len(bars))
    all_features = features_to_arrays(build_features(bars))
    training_windows = _build_training_windows(bars, all_features, train_end, training_folds)
    validation_features = _slice_features(all_features, train_end, validation_end)
    test_features = _slice_features(all_features, validation_end, len(bars))
    validation_market = MarketArrays.from_bars(validation)
    # The final-period benchmark is withheld until a candidate passes validation gates.
    benchmarks = _benchmark_summary(training_windows, validation, initial_cash, fee, slippage)

    final_ranked: list[tuple[float, Genome, dict]] | None = None
    for generation_index in range(completed_generations, generations):
        generation_number = generation_index + 1
        _report_progress(progress_callback, phase="generation_start", generation=generation_number,
                         generations=generations, population=population_size, training_folds=training_folds)
        started = time.monotonic()
        ranked: list[tuple[float, Genome, dict]] = []
        pending_memory: list[tuple[tuple, dict]] = []
        best_so_far = float("-inf")
        update_every = max(1, population_size // 20)
        for index, genome in enumerate(population, start=1):
            metrics = _evaluate_training_windows(genome, training_windows, initial_cash, fee, slippage)
            raw_fitness = float(metrics["fitness"])
            signature = _behavior_signature(metrics)
            key = json.dumps(signature, separators=(",", ":"), sort_keys=True)
            adjusted_fitness = _memory_adjustment(raw_fitness, behavior_memory.get(key))
            metrics["raw_fitness"] = raw_fitness
            metrics["memory_adjusted_fitness"] = adjusted_fitness
            metrics["behavior_signature"] = list(signature)
            pending_memory.append((signature, metrics))
            ranked.append((adjusted_fitness, genome, metrics))
            best_so_far = max(best_so_far, adjusted_fitness)
            if index == 1 or index % update_every == 0 or index == population_size:
                _report_progress(progress_callback, phase="evaluating", generation=generation_number,
                                 generations=generations, completed=index, total=population_size,
                                 best_fitness=best_so_far, elapsed_seconds=time.monotonic() - started)

        for signature, observed_metrics in pending_memory:
            _update_behavior_memory(behavior_memory, signature, observed_metrics)
        ranked.sort(key=lambda item: item[0], reverse=True)
        species: dict[tuple, list[tuple[float, Genome, dict]]] = {}
        behavior_niches: dict[tuple, list[tuple[float, Genome, dict]]] = {}
        for item in ranked:
            species.setdefault(species_signature(item[1]), []).append(item)
            behavior_niches.setdefault(_behavior_signature(item[2]), []).append(item)
        elite_count = max(2, int(population_size * elite_fraction))
        niche_champions = sorted((members[0] for members in behavior_niches.values()),
                                 key=lambda item: item[0], reverse=True)
        elites = niche_champions[:elite_count]
        if len(elites) < elite_count:
            elite_ids = {id(item[1]) for item in elites}
            elites.extend(item for item in ranked if id(item[1]) not in elite_ids and len(elites) < elite_count)

        history.append({
            "generation": generation_number,
            "best_fitness": ranked[0][0],
            "median_fitness": ranked[len(ranked) // 2][0],
            "mean_train_return_pct": ranked[0][2]["total_return_pct"],
            "worst_train_fold_return_pct": ranked[0][2]["worst_fold_return_pct"],
            "worst_fold_drawdown_pct": ranked[0][2]["max_drawdown_pct"],
            "profitable_folds": ranked[0][2]["profitable_folds"],
            "unique_genomes": len({genome_signature(item[1]) for item in ranked}),
            "species_count": len(species),
            "behavior_niches": len(behavior_niches),
            "unique_behaviors": len(behavior_niches),
            "behavior_diversity": len(behavior_niches) / len(ranked),
            "regime_count": ranked[0][2]["regime_count"],
            "elapsed_seconds": time.monotonic() - started,
        })

        if generation_index < generations - 1:
            pool = ranked[:max(elite_count, population_size // 2)]
            diversity = _behavior_diversity(ranked)
            mutation_probability = 0.30 if diversity >= 0.70 else 0.45 if diversity >= 0.40 else 0.60
            next_population = [item[1] for item in elites]
            while len(next_population) < population_size:
                parent_one = max(rng.sample(pool, min(tournament_size, len(pool))),
                                 key=lambda item: item[0])[1]
                if rng.random() >= mutation_probability:
                    parent_two = max(rng.sample(pool, min(tournament_size, len(pool))),
                                     key=lambda item: item[0])[1]
                    child = crossover(parent_one, parent_two, rng, next_id)
                else:
                    child = mutate(parent_one, rng, next_id)
                next_id += 1
                next_population.append(child)
            population = next_population
        else:
            population = [item[1] for item in ranked]
            final_ranked = ranked

        completed_generations = generation_number
        if memory_file is not None:
            _write_checkpoint(memory_file, {
                "memory_version": 2,
                "scope": memory_scope,
                "scope_id": memory_scope_id,
                "entries": behavior_memory,
            })
        if checkpoint is not None:
            _write_checkpoint(checkpoint, {
                "checkpoint_version": CHECKPOINT_VERSION,
                "data_sha256": data_hash,
                "config": config,
                "completed_generations": completed_generations,
                "next_id": next_id,
                "rng_state": rng.getstate(),
                "history": history,
                "behavior_memory": behavior_memory,
                "population": [genome.to_dict() for genome in population],
            })
        _report_progress(progress_callback, phase="generation_complete", generation=generation_number,
                         generations=generations, best_fitness=ranked[0][0],
                         mean_train_return_pct=ranked[0][2]["total_return_pct"],
                         worst_train_fold_return_pct=ranked[0][2]["worst_fold_return_pct"],
                         worst_fold_drawdown_pct=ranked[0][2]["max_drawdown_pct"],
                         profitable_folds=ranked[0][2]["profitable_folds"],
                         unique_genomes=history[-1]["unique_genomes"], species_count=len(species),
                         unique_behaviors=history[-1]["unique_behaviors"],
                         behavior_diversity=history[-1]["behavior_diversity"],
                         mutation_probability=(0.30 if history[-1]["behavior_diversity"] >= 0.70 else
                                               0.45 if history[-1]["behavior_diversity"] >= 0.40 else 0.60),
                         elapsed_seconds=history[-1]["elapsed_seconds"],
                         checkpoint=str(checkpoint) if checkpoint else None)

    if final_ranked is None:
        _report_progress(progress_callback, phase="final_ranking", total=len(population))
        final_ranked = []
        for genome in population:
            metrics = _evaluate_training_windows(genome, training_windows, initial_cash, fee, slippage)
            final_ranked.append((float(metrics["fitness"]), genome, metrics))
        final_ranked.sort(key=lambda item: item[0], reverse=True)

    # Avoid spending validation trials on duplicate genomes/ancestry variants.
    unique_candidates = []
    seen_signatures = set()
    for item in final_ranked:
        signature = genome_signature(item[1])
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        unique_candidates.append(item)
        if len(unique_candidates) >= DEFAULT_FINALIST_COUNT:
            break

    finalists = []
    total_candidates = len(unique_candidates)
    for candidate_index, (train_fitness, genome, train_metrics) in enumerate(unique_candidates, start=1):
        validation_metrics = _evaluate(genome, validation, validation_features, validation_market,
                                       initial_cash, fee, slippage)
        finalists.append({"genome": genome.to_dict(), "train_fitness": train_fitness,
                          "train": train_metrics, "validation": validation_metrics})
        _report_progress(progress_callback, phase="validating", completed=candidate_index,
                         total=total_candidates, best_validation_fitness=max(
                             item["validation"]["fitness"] for item in finalists))

    finalists.sort(key=lambda item: item["validation"]["fitness"], reverse=True)
    winner, accepted = _select_validation_candidate(
        finalists, min_validation_trades, min_profitable_folds,
        min_validation_return_pct, max_validation_drawdown_pct,
    )
    rejection_reasons = winner["selection"]["rejection_reasons"]
    winner["selection"]["criteria"] = {
        "min_validation_trades": min_validation_trades,
        "min_profitable_folds": min_profitable_folds,
        "min_validation_return_pct": min_validation_return_pct,
        "max_validation_drawdown_pct": max_validation_drawdown_pct,
        "validation_sharpe_must_be_positive": True,
        "mean_training_return_must_be_positive": True,
    }
    # Do not inspect the final period unless training and validation gates pass.
    winner["test"] = None
    if accepted:
        winner["test"] = _evaluate(
            Genome.from_dict(winner["genome"]), test, test_features,
            MarketArrays.from_bars(test), initial_cash, fee, slippage,
        )
        benchmarks["test"] = asdict(buy_and_hold(test, initial_cash, fee, slippage))

    _report_progress(progress_callback, phase="selection_decision",
                     accepted=accepted, reasons=rejection_reasons)

    return {
        "config": config,
        "data": {"sha256": data_hash, "first_timestamp": bars[0].timestamp, "last_timestamp": bars[-1].timestamp},
        "bars": {"total": len(bars), "train": len(train), "validation": len(validation), "test": len(test)},
        "history": history,
        "winner": winner,
        "finalists": finalists,
        "candidate_count": total_candidates,
        "behavior_memory": {
            "path": str(memory_file) if memory_file is not None else None,
            "base_path": str(memory_base_path) if memory_base_path is not None else None,
            "scope": memory_scope,
            "scope_id": memory_scope_id,
            "unique_behaviors_seen": len(behavior_memory),
            "total_observations": sum(int(item.get("samples", 0)) for item in behavior_memory.values()),
            "profitable_observations": sum(int(item.get("profitable_samples", 0)) for item in behavior_memory.values()),
            "failed_observations": sum(int(item.get("failure_samples", 0)) for item in behavior_memory.values()),
            "entries": behavior_memory,
        },
        "selection": winner["selection"],
        "benchmarks": benchmarks,
        "selection_protocol": (
            f"Evolution ranks candidates using {training_folds} disjoint chronological windows inside the first 70%; "
            f"the top {total_candidates} unique training candidates are ranked on the next 15%; "
            "each window is labelled by trend and volatility; fitness combines chronological and regime consistency; "
            "a candidate must pass explicit training/validation acceptance gates before the final 15% is evaluated."
        ),
        "warning": (
            "The final 15% has been exposed in earlier project reports and must be treated as a diagnostic holdout, "
            "not a pristine untouched test, during further tuning. The final period is withheld when no candidate "
            "passes the acceptance gates. Reserve genuinely new future data for final confirmation."
        ),
    }
