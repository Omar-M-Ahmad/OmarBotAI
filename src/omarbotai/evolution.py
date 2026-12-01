"""Evolution engine with chronological train/validation/test isolation and checkpoints."""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .backtest import MarketArrays, run_backtest, score
from .genetics import Genome, crossover, genome_signature, mutate, species_signature
from .market import Bar, build_features, features_to_arrays

ProgressCallback = Callable[[dict], None]
CHECKPOINT_VERSION = 1


def _fingerprint(bars: list[Bar]) -> str:
    digest = hashlib.sha256()
    for bar in bars:
        row = "|".join((bar.timestamp, format(bar.open, ".17g"), format(bar.high, ".17g"),
                        format(bar.low, ".17g"), format(bar.close, ".17g"), format(bar.volume, ".17g")))
        digest.update(row.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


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
) -> dict:
    if population_size < 10 or generations < 1:
        raise ValueError("population_size must be >=10 and generations >=1")
    if len(bars) < 300:
        raise ValueError("At least 300 bars are required")
    if initial_cash <= 0 or not (0 <= fee < 1) or not (0 <= slippage < 1):
        raise ValueError("Cash must be positive; fee and slippage must be in [0, 1)")
    if not (0 < elite_fraction < 1) or tournament_size < 1:
        raise ValueError("elite_fraction must be in (0, 1) and tournament_size must be positive")

    train_end = int(len(bars) * .70)
    validation_end = int(len(bars) * .85)
    train = bars[:train_end]
    validation = bars[train_end:validation_end]
    test = bars[validation_end:]
    if min(len(train), len(validation), len(test)) < 50:
        raise ValueError("The 70/15/15 split requires at least 50 candles in each segment")

    config = {
        "population_size": population_size, "generations": generations, "seed": seed,
        "initial_cash": initial_cash, "fee_rate": fee, "slippage": slippage,
        "elite_fraction": elite_fraction, "tournament_size": tournament_size,
        "train_fraction": .70, "validation_fraction": .15, "test_fraction": .15,
    }
    data_hash = _fingerprint(bars)
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    rng = random.Random(seed)
    history: list[dict] = []
    next_id = population_size
    completed_generations = 0

    if resume:
        if checkpoint is None or not checkpoint.exists():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found at {checkpoint}")
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("Checkpoint version is incompatible; start a new run")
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
        next_id = int(saved["next_id"])
        rng.setstate(_nested_tuple(saved["rng_state"]))
        _report_progress(progress_callback, phase="resumed", completed=completed_generations,
                         generations=generations, checkpoint=str(checkpoint))
    else:
        population = [Genome.random(rng, index) for index in range(population_size)]

    _report_progress(progress_callback, phase="features", total=len(bars))
    all_features = features_to_arrays(build_features(bars))
    train_features = _slice_features(all_features, 0, train_end)
    validation_features = _slice_features(all_features, train_end, validation_end)
    test_features = _slice_features(all_features, validation_end, len(bars))
    train_market = MarketArrays.from_bars(train)
    validation_market = MarketArrays.from_bars(validation)
    test_market = MarketArrays.from_bars(test)

    final_ranked: list[tuple[float, Genome, dict]] | None = None
    for generation_index in range(completed_generations, generations):
        generation_number = generation_index + 1
        _report_progress(progress_callback, phase="generation_start", generation=generation_number,
                         generations=generations, population=population_size)
        started = time.monotonic()
        ranked: list[tuple[float, Genome, dict]] = []
        best_so_far = float("-inf")
        update_every = max(1, population_size // 20)
        for index, genome in enumerate(population, start=1):
            metrics = _evaluate(genome, train, train_features, train_market, initial_cash, fee, slippage)
            fitness = float(metrics["fitness"])
            ranked.append((fitness, genome, metrics))
            best_so_far = max(best_so_far, fitness)
            if index == 1 or index % update_every == 0 or index == population_size:
                _report_progress(progress_callback, phase="evaluating", generation=generation_number,
                                 generations=generations, completed=index, total=population_size,
                                 best_fitness=best_so_far, elapsed_seconds=time.monotonic() - started)

        ranked.sort(key=lambda item: item[0], reverse=True)
        species: dict[tuple, list[tuple[float, Genome, dict]]] = {}
        for item in ranked:
            species.setdefault(species_signature(item[1]), []).append(item)
        elite_count = max(2, int(population_size * elite_fraction))
        niche_champions = sorted((members[0] for members in species.values()),
                                 key=lambda item: item[0], reverse=True)
        elites = niche_champions[:elite_count]
        if len(elites) < elite_count:
            elite_ids = {id(item[1]) for item in elites}
            elites.extend(item for item in ranked if id(item[1]) not in elite_ids and len(elites) < elite_count)

        history.append({
            "generation": generation_number,
            "best_fitness": ranked[0][0],
            "median_fitness": ranked[len(ranked) // 2][0],
            "best_train_return_pct": ranked[0][2]["total_return_pct"],
            "best_train_drawdown_pct": ranked[0][2]["max_drawdown_pct"],
            "unique_genomes": len({genome_signature(item[1]) for item in ranked}),
            "species_count": len(species),
            "elapsed_seconds": time.monotonic() - started,
        })

        if generation_index < generations - 1:
            pool = ranked[:max(elite_count, population_size // 2)]
            next_population = [item[1] for item in elites]
            while len(next_population) < population_size:
                parent_one = max(rng.sample(pool, min(tournament_size, len(pool))),
                                 key=lambda item: item[0])[1]
                if rng.random() < .7:
                    parent_two = max(rng.sample(pool, min(tournament_size, len(pool))),
                                     key=lambda item: item[0])[1]
                    child = crossover(parent_one, parent_two, rng, next_id)
                else:
                    child = mutate(parent_one, rng, next_id)
                next_id += 1
                next_population.append(child)
            population = next_population
        else:
            # Persist the final evaluated population, ordered by training fitness.
            population = [item[1] for item in ranked]
            final_ranked = ranked

        completed_generations = generation_number
        if checkpoint is not None:
            _write_checkpoint(checkpoint, {
                "checkpoint_version": CHECKPOINT_VERSION,
                "data_sha256": data_hash,
                "config": config,
                "completed_generations": completed_generations,
                "next_id": next_id,
                "rng_state": rng.getstate(),
                "history": history,
                "population": [genome.to_dict() for genome in population],
            })
        _report_progress(progress_callback, phase="generation_complete", generation=generation_number,
                         generations=generations, best_fitness=ranked[0][0],
                         best_train_return_pct=ranked[0][2]["total_return_pct"],
                         best_train_drawdown_pct=ranked[0][2]["max_drawdown_pct"],
                         unique_genomes=history[-1]["unique_genomes"], species_count=len(species),
                         elapsed_seconds=history[-1]["elapsed_seconds"],
                         checkpoint=str(checkpoint) if checkpoint else None)

    if final_ranked is None:
        # A completed checkpoint can regenerate a report without repeating evolution.
        _report_progress(progress_callback, phase="final_ranking", total=len(population))
        final_ranked = []
        for genome in population:
            metrics = _evaluate(genome, train, train_features, train_market, initial_cash, fee, slippage)
            final_ranked.append((float(metrics["fitness"]), genome, metrics))
        final_ranked.sort(key=lambda item: item[0], reverse=True)

    finalists = []
    for train_fitness, genome, train_metrics in final_ranked[:min(50, len(final_ranked))]:
        validation_metrics = _evaluate(genome, validation, validation_features, validation_market,
                                       initial_cash, fee, slippage)
        finalists.append({"genome": genome.to_dict(), "train_fitness": train_fitness,
                          "train": train_metrics, "validation": validation_metrics})
    finalists.sort(key=lambda item: item["validation"]["fitness"], reverse=True)
    winner = finalists[0]
    # The final 15% segment is evaluated once, after selection; it never ranks candidates.
    winner["test"] = _evaluate(Genome.from_dict(winner["genome"]), test, test_features, test_market,
                               initial_cash, fee, slippage)

    return {
        "config": config,
        "data": {"sha256": data_hash, "first_timestamp": bars[0].timestamp, "last_timestamp": bars[-1].timestamp},
        "bars": {"total": len(bars), "train": len(train), "validation": len(validation), "test": len(test)},
        "history": history,
        "winner": winner,
        "finalists": finalists,
        "selection_protocol": "Evolution uses training only; validation selects one champion; the final chronological test segment evaluates that champion once.",
        "warning": "The test segment is an estimate, not a guarantee. Do not tune repeatedly against it; reserve new unseen data for future confirmation.",
    }
