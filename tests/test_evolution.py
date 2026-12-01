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
    assert any(event["phase"] == "evaluating" for event in events)
    assert any(event["phase"] == "generation_complete" for event in events)
    assert any(event["phase"] == "validating" for event in events)

    training = result["winner"]["train"]
    assert training["fold_count"] == 3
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
