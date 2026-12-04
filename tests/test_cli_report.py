import json

import pytest

from omarbotai import cli
from omarbotai.report import write_report


def _report_result():
    fold_metrics = {
        "total_return_pct": -2.0,
        "max_drawdown_pct": 4.0,
        "trades": 3,
        "fitness": -8.0,
    }
    return {
        "selection": {
            "accepted": False,
            "rejection_reasons": ["<Validation return was not positive>"],
            "criteria": {
                "min_validation_trades": 8,
                "min_profitable_folds": 2,
                "min_validation_return_pct": 0.0,
                "max_validation_drawdown_pct": 20.0,
            },
        },
        "winner": {
            "selection": {
                "accepted": False,
                "rejection_reasons": ["<Validation return was not positive>"],
                "criteria": {
                    "min_validation_trades": 8,
                    "min_profitable_folds": 2,
                    "min_validation_return_pct": 0.0,
                    "max_validation_drawdown_pct": 20.0,
                },
            },
            "train": {
                "total_return_pct": -2.0,
                "median_return_pct": -2.0,
                "worst_fold_return_pct": -3.0,
                "max_drawdown_pct": 4.0,
                "profitable_folds": 1,
                "fold_count": 3,
                "trades": 9,
                "win_rate_pct": 33.3,
                "folds": [{
                    "fold": 1,
                    "regime": "range",
                    "start_timestamp": "2024-01-01",
                    "end_timestamp": "2024-02-01",
                    "metrics": fold_metrics,
                }],
            },
            "validation": {
                "total_return_pct": -1.0,
                "max_drawdown_pct": 2.0,
                "sharpe_ratio": -0.5,
                "trades": 4,
                "win_rate_pct": 25.0,
                "final_equity": 990.0,
                "fees_paid": 2.0,
            },
            "test": None,
        },
        "benchmarks": {
            "training": {
                "mean_return_pct": 4.0,
                "folds": [{"fold": 1, "total_return_pct": 5.0}],
            },
            "validation": {
                "total_return_pct": 2.0,
                "max_drawdown_pct": 6.0,
            },
        },
        "history": [{
            "generation": 1,
            "best_fitness": -2.0,
            "median_fitness": -5.0,
            "mean_train_return_pct": -2.0,
            "worst_train_fold_return_pct": -3.0,
            "worst_fold_drawdown_pct": 4.0,
            "profitable_folds": 1,
            "unique_genomes": 10,
            "unique_behaviors": 8,
            "behavior_diversity": 0.8,
            "elapsed_seconds": 1.2,
        }],
        "bars": {"total": 300, "train": 210, "validation": 45, "test": 45},
        "warning": "<unseen data is diagnostic only>",
        "selection_protocol": "Chronological training and validation gates.",
        "candidate_count": 25,
        "config": {"training_folds": 3},
        "data": {"sha256": "abc123"},
        "behavior_memory": {
            "unique_behaviors_seen": 8,
            "total_observations": 10,
            "profitable_observations": 2,
            "failed_observations": 8,
            "scope_id": "scope-a",
            "path": "reports/memory.json",
        },
    }


def test_synthetic_bars_are_deterministic_and_have_valid_ohlc():
    first = cli.synthetic_bars(100, seed=11)
    second = cli.synthetic_bars(100, seed=11)

    assert first == second
    assert len(first) == 100
    assert all(bar.low <= min(bar.open, bar.close) for bar in first)
    assert all(bar.high >= max(bar.open, bar.close) for bar in first)
    assert all(bar.volume > 0 for bar in first)


def test_write_report_escapes_untrusted_text_and_marks_rejection(tmp_path):
    result = _report_result()

    json_path, html_path = write_report(result, str(tmp_path))

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    page = html_path.read_text(encoding="utf-8")
    assert saved["selection_protocol"] == result["selection_protocol"]
    assert "Candidate acceptance:" in page
    assert "REJECTED" in page
    assert "Final diagnostic period withheld" in page
    assert "&lt;unseen data is diagnostic only&gt;" in page
    assert "&lt;<Validation return was not positive>&gt;" in page
    assert "<unseen data is diagnostic only>" not in page


def test_write_report_includes_final_test_when_present(tmp_path):
    result = _report_result()
    result["winner"]["selection"]["accepted"] = True
    result["winner"]["test"] = {
        "total_return_pct": 3.0,
        "max_drawdown_pct": 5.0,
        "sharpe_ratio": 1.1,
        "trades": 12,
        "win_rate_pct": 50.0,
        "final_equity": 1030.0,
        "fees_paid": 4.0,
    }

    _, html_path = write_report(result, str(tmp_path))
    page = html_path.read_text(encoding="utf-8")
    assert "Final chronological test" in page
    assert "Final diagnostic period withheld" not in page


def test_cli_main_reports_rejected_candidate_without_claiming_test_result(monkeypatch, capsys):
    fake_result = _report_result()
    calls = {}

    monkeypatch.setattr(
        "sys.argv",
        ["omarbotai", "--data", "sample.csv", "--population", "5", "--generations", "1", "--no-checkpoint"],
    )
    monkeypatch.setattr(cli, "load_csv", lambda path: [object()] * 300)

    def fake_evolve(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return fake_result

    monkeypatch.setattr(cli, "evolve", fake_evolve)
    monkeypatch.setattr(cli, "write_report", lambda result, out: ("result.json", "report.html"))

    cli.main()

    output = json.loads(capsys.readouterr().out.split("Evolution complete\n", 1)[1])
    assert output["selection"]["accepted"] is False
    assert output["winner_final_test"] is None
    assert output["benchmarks"]["test_buy_and_hold_return_pct"] is None
    assert calls["kwargs"]["checkpoint_path"] is None
    assert calls["kwargs"]["training_folds"] == 3


def test_cli_main_converts_evolution_errors_to_cli_exit(monkeypatch):
    monkeypatch.setattr("sys.argv", ["omarbotai", "--demo-data"])
    monkeypatch.setattr(cli, "evolve", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("bad config")))

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 1
