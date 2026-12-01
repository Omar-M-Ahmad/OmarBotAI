from datetime import datetime, timedelta, timezone

from omarbotai.evolution import evolve
from omarbotai.market import Bar


def _bars(count=400):
    output = []
    price = 100.0
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    for index in range(count):
        change = .001 if index % 3 else -.0007
        close = price * (1 + change)
        stamp = (start + timedelta(hours=index)).strftime("%Y-%m-%dT%H:%M:%SZ")
        output.append(Bar(stamp, price, max(price, close) * 1.001,
                          min(price, close) * .999, close, 100 + index % 20))
        price = close
    return output


def test_evolution_uses_three_chronological_segments_and_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    events = []
    result = evolve(_bars(), population_size=10, generations=2, seed=7,
                    checkpoint_path=checkpoint, progress_callback=events.append)
    assert result["bars"] == {"total": 400, "train": 280, "validation": 60, "test": 60}
    assert "train" in result["winner"] and "validation" in result["winner"] and "test" in result["winner"]
    assert checkpoint.exists()
    saved_checkpoint = __import__("json").loads(checkpoint.read_text(encoding="utf-8"))
    assert "behavior_memory" in saved_checkpoint
    assert any(event["phase"] == "evaluating" for event in events)
    assert any(event["phase"] == "generation_complete" for event in events)
    assert any(event["phase"] == "validating" for event in events)

    training = result["winner"]["train"]
    assert training["fold_count"] == 3
    assert training["regime_count"] >= 1
    assert all("regime" in fold for fold in training["folds"])
    assert result["behavior_memory"]["total_observations"] >= 10
    assert len(training["folds"]) == 3
    assert 0 <= training["profitable_folds"] <= 3
    fold_starts = [fold["start_timestamp"] for fold in training["folds"]]
    assert len(set(fold_starts)) == 3
    assert len(result["benchmarks"]["training"]["folds"]) == 3
    assert "diagnostic holdout" in result["warning"]
    if result["selection"]["accepted"]:
        assert result["winner"]["test"] is not None
        assert "test" in result["benchmarks"]
    else:
        assert result["winner"]["test"] is None
        assert "test" not in result["benchmarks"]
    assert result["candidate_count"] == len(result["finalists"])
    from omarbotai.genetics import Genome, genome_signature
    signatures = [genome_signature(Genome.from_dict(item["genome"])) for item in result["finalists"]]
    assert len(signatures) == len(set(signatures))

    resumed = evolve(_bars(), population_size=10, generations=2, seed=7,
                     checkpoint_path=checkpoint, resume=True)
    assert resumed["winner"]["genome"] == result["winner"]["genome"]
    assert resumed["winner"]["test"] == result["winner"]["test"]


def test_resume_rejects_changed_dataset(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    bars = _bars()
    evolve(bars, population_size=10, generations=1, seed=8, checkpoint_path=checkpoint)
    bars[0] = Bar(bars[0].timestamp, 101, 102, 100, 101, bars[0].volume)
    try:
        evolve(bars, population_size=10, generations=1, seed=8,
               checkpoint_path=checkpoint, resume=True)
    except ValueError as exc:
        assert "fingerprint" in str(exc)
    else:
        raise AssertionError("A checkpoint must not resume against different candle data")


def test_interrupted_run_resumes_deterministically(tmp_path):
    checkpoint = tmp_path / "resume.json"
    bars = _bars()
    baseline = evolve(bars, population_size=10, generations=2, seed=123, checkpoint_path=None)

    class StopAfterFirstGeneration(Exception):
        pass

    def interrupt_after_checkpoint(event):
        if event["phase"] == "generation_complete" and event["generation"] == 1:
            raise StopAfterFirstGeneration

    try:
        evolve(bars, population_size=10, generations=2, seed=123,
               checkpoint_path=checkpoint, progress_callback=interrupt_after_checkpoint)
    except StopAfterFirstGeneration:
        pass
    else:
        raise AssertionError("The test must interrupt after the first durable checkpoint")

    resumed = evolve(bars, population_size=10, generations=2, seed=123,
                     checkpoint_path=checkpoint, resume=True)
    assert resumed["winner"]["genome"] == baseline["winner"]["genome"]
    assert resumed["winner"]["test"] == baseline["winner"]["test"]
    for resumed_generation, baseline_generation in zip(resumed["history"], baseline["history"]):
        assert {key: value for key, value in resumed_generation.items() if key != "elapsed_seconds"} == {
            key: value for key, value in baseline_generation.items() if key != "elapsed_seconds"
        }


def test_rejected_candidate_does_not_evaluate_final_diagnostic_period(tmp_path):
    bars = _bars(600)
    events = []
    result = evolve(
        bars, population_size=10, generations=1, seed=17,
        checkpoint_path=tmp_path / "rejected.json", progress_callback=events.append,
        min_validation_trades=1000,
    )
    assert result["selection"]["accepted"] is False
    assert result["winner"]["test"] is None
    assert "test" not in result["benchmarks"]
    decision = [event for event in events if event["phase"] == "selection_decision"]
    assert len(decision) == 1
    assert decision[0]["accepted"] is False


def test_selection_checks_all_finalists_before_rejecting(tmp_path):
    from omarbotai.evolution import _select_validation_candidate

    def candidate(validation_fitness, train_return, profitable_folds, validation_return,
                  validation_sharpe, validation_trades, drawdown):
        return {
            "train": {"profitable_folds": profitable_folds, "fold_count": 3,
                      "total_return_pct": train_return},
            "validation": {"fitness": validation_fitness, "total_return_pct": validation_return,
                           "sharpe_ratio": validation_sharpe, "trades": validation_trades,
                           "max_drawdown_pct": drawdown},
        }

    # The highest-fitness candidate fails gates, but the second candidate passes.
    finalists = [
        candidate(12.0, 4.0, 3, -1.0, -0.5, 12, 8.0),
        candidate(8.0, 3.0, 2, 2.0, 1.1, 10, 12.0),
        candidate(4.0, 1.0, 1, 3.0, 1.4, 14, 10.0),
    ]
    winner, accepted = _select_validation_candidate(
        finalists, min_validation_trades=8, min_profitable_folds=2,
        min_validation_return_pct=0.0, max_validation_drawdown_pct=20.0,
    )

    assert accepted is True
    assert winner is finalists[1]
    assert finalists[0]["selection"]["accepted"] is False
    assert finalists[1]["selection"]["accepted"] is True
    assert finalists[2]["selection"]["accepted"] is False


def test_selection_rejects_only_when_every_finalist_fails():
    from omarbotai.evolution import _select_validation_candidate

    finalists = [{
        "train": {"profitable_folds": 0, "fold_count": 3, "total_return_pct": -1.0},
        "validation": {"fitness": 2.0, "total_return_pct": 1.0, "sharpe_ratio": 1.0,
                       "trades": 10, "max_drawdown_pct": 5.0},
    }]
    winner, accepted = _select_validation_candidate(
        finalists, min_validation_trades=8, min_profitable_folds=2,
        min_validation_return_pct=0.0, max_validation_drawdown_pct=20.0,
    )
    assert accepted is False
    assert winner["selection"]["accepted"] is False
    assert "training windows" in " ".join(winner["selection"]["rejection_reasons"])


def test_behavior_memory_rewards_new_patterns_and_penalizes_repeated_failures():
    from omarbotai.evolution import _behavior_signature, _memory_adjustment, _update_behavior_memory

    metrics = {
        "fitness": -4.0, "total_return_pct": -1.0, "losing_regimes": 2,
        "trades": 3, "exposure_pct": 10.0, "max_drawdown_pct": 4.0,
        "regime_summary": {"bear_high_volatility": {
            "mean_return_pct": -1.0, "profitable_windows": 0,
        }},
    }
    signature = _behavior_signature(metrics)
    memory = {}
    assert _memory_adjustment(-4.0, None) > -4.0
    _update_behavior_memory(memory, signature, metrics)
    key = __import__("json").dumps(signature, separators=(",", ":"), sort_keys=True)
    record = memory[key]
    assert record["failure_samples"] == 1
    assert record["failure_rate"] == 1.0
    assert _memory_adjustment(-4.0, record) < -4.0


def test_behavior_signature_groups_similar_outcomes():
    from omarbotai.evolution import _behavior_signature

    base = {
        "trades": 9, "exposure_pct": 21.0, "max_drawdown_pct": 5.1,
        "regime_summary": {"bull_low_volatility": {
            "mean_return_pct": 2.1, "profitable_windows": 2,
        }},
    }
    near = {
        "trades": 10, "exposure_pct": 22.0, "max_drawdown_pct": 5.2,
        "regime_summary": {"bull_low_volatility": {
            "mean_return_pct": 2.2, "profitable_windows": 2,
        }},
    }
    assert _behavior_signature(base) == _behavior_signature(near)


def test_behavior_memory_persists_between_fresh_experiments(tmp_path):
    import json

    memory_path = tmp_path / "behavior_memory.json"
    bars = _bars(600)
    first = evolve(
        bars, population_size=10, generations=1, seed=31,
        checkpoint_path=None, behavior_memory_path=memory_path,
    )
    first_memory_path = __import__("pathlib").Path(first["behavior_memory"]["path"])
    saved_first = json.loads(first_memory_path.read_text(encoding="utf-8"))
    first_observations = first["behavior_memory"]["total_observations"]
    assert saved_first["memory_version"] == 2
    assert saved_first["scope"] == first["behavior_memory"]["scope"]
    assert first_observations == 10
    assert first["behavior_memory"]["base_path"] == str(memory_path)

    second = evolve(
        bars, population_size=10, generations=1, seed=31,
        checkpoint_path=None, behavior_memory_path=memory_path,
    )
    assert second["behavior_memory"]["total_observations"] > first_observations
    assert second["behavior_memory"]["path"] == str(first_memory_path)


def test_behavior_memory_isolated_between_datasets_and_cost_models(tmp_path):
    import json
    from pathlib import Path

    memory_base = tmp_path / "shared_memory.json"
    original_bars = _bars(600)
    scaled_bars = [
        Bar(bar.timestamp, bar.open * 2, bar.high * 2, bar.low * 2,
            bar.close * 2, bar.volume)
        for bar in original_bars
    ]

    original = evolve(
        original_bars, population_size=10, generations=1, seed=51,
        checkpoint_path=None, behavior_memory_path=memory_base,
    )
    other_market = evolve(
        scaled_bars, population_size=10, generations=1, seed=51,
        checkpoint_path=None, behavior_memory_path=memory_base,
    )
    different_costs = evolve(
        original_bars, population_size=10, generations=1, seed=51,
        fee=.002, checkpoint_path=None, behavior_memory_path=memory_base,
    )

    original_path = Path(original["behavior_memory"]["path"])
    other_path = Path(other_market["behavior_memory"]["path"])
    costs_path = Path(different_costs["behavior_memory"]["path"])
    assert len({original_path, other_path, costs_path}) == 3

    original_store = json.loads(original_path.read_text(encoding="utf-8"))
    other_store = json.loads(other_path.read_text(encoding="utf-8"))
    costs_store = json.loads(costs_path.read_text(encoding="utf-8"))
    assert original_store["scope"]["data_sha256"] == original["data"]["sha256"]
    assert other_store["scope"]["data_sha256"] == other_market["data"]["sha256"]
    assert costs_store["scope"]["fee_rate"] == .002
    assert original_store["entries"] == original["behavior_memory"]["entries"]
    assert other_store["entries"] == other_market["behavior_memory"]["entries"]
    assert costs_store["entries"] == different_costs["behavior_memory"]["entries"]
    assert original_store["entries"] != {}
    assert other_store["entries"] != {}
    assert costs_store["entries"] != {}
