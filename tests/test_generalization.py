import json
import random
from datetime import datetime, timedelta, timezone

import pytest

from omarbotai.generalization import _fingerprint, evaluate_transfer, run_generalization
from omarbotai.genetics import Genome
from omarbotai.market import Bar


def _bars(count=320, scale=1.0, offset_hours=0):
    output = []
    price = 100.0 * scale
    start = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=offset_hours)
    for index in range(count):
        change = .001 if index % 3 else -.0007
        close = price * (1 + change)
        stamp = (start + timedelta(hours=index)).strftime("%Y-%m-%dT%H:%M:%SZ")
        output.append(Bar(stamp, price, max(price, close) * 1.001,
                          min(price, close) * .999, close, 100 + index % 20))
        price = close
    return output


def _source(bars):
    genome = Genome.random(random.Random(9), 9)
    return {
        "config": {"initial_cash": 1000.0, "fee_rate": .001, "slippage": .0005},
        "data": {
            "sha256": _fingerprint(bars),
            "first_timestamp": bars[0].timestamp,
            "last_timestamp": bars[-1].timestamp,
        },
        "selection": {"accepted": True, "rejection_reasons": []},
        "winner": {"genome": genome.to_dict()},
    }


def test_transfer_evaluates_frozen_genome_against_target_benchmark():
    source_bars = _bars()
    target_bars = _bars(scale=2.0, offset_hours=1000)
    result = evaluate_transfer(_source(source_bars), target_bars, "ETHUSDT_1h")

    assert result["label"] == "ETHUSDT_1h"
    assert result["data"]["bars"] == 320
    assert result["data"]["sha256"] == _fingerprint(target_bars)
    assert result["calendar_period_overlap_with_source"] is False
    assert result["execution"]["fee_rate"] == .001
    assert "total_return_pct" in result["strategy"]
    assert "total_return_pct" in result["buy_and_hold"]
    assert result["excess_return_pct"] == pytest.approx(
        result["strategy"]["total_return_pct"] - result["buy_and_hold"]["total_return_pct"]
    )
    assert isinstance(result["outperformed_buy_and_hold"], bool)


def test_transfer_flags_overlapping_calendar_periods():
    source_bars = _bars()
    target_bars = _bars(scale=1.8, offset_hours=100)
    result = evaluate_transfer(_source(source_bars), target_bars, "BTCUSDT_4h")
    assert result["calendar_period_overlap_with_source"] is True


def test_transfer_refuses_source_dataset_reuse():
    bars = _bars()
    with pytest.raises(ValueError, match="independent data"):
        evaluate_transfer(_source(bars), bars, "same-market")


def test_transfer_refuses_rejected_source_candidate():
    bars = _bars()
    source = _source(bars)
    source["selection"]["accepted"] = False
    with pytest.raises(ValueError, match="rejected"):
        evaluate_transfer(source, _bars(scale=1.5), "other-market")


def test_transfer_requires_sufficient_target_history():
    source = _source(_bars())
    with pytest.raises(ValueError, match="300 target candles"):
        evaluate_transfer(source, _bars(299, scale=1.5), "short-history")


def test_generalization_writes_json_and_html_reports(tmp_path):
    source_bars = _bars()
    target_bars = _bars(scale=1.7, offset_hours=5000)
    source_report = tmp_path / "source.json"
    source_report.write_text(json.dumps(_source(source_bars)), encoding="utf-8")

    target_csv = tmp_path / "target.csv"
    rows = ["timestamp,open,high,low,close,volume"]
    rows.extend(
        f"{bar.timestamp},{bar.open},{bar.high},{bar.low},{bar.close},{bar.volume}"
        for bar in target_bars
    )
    target_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    result, json_path, html_path = run_generalization(
        source_report, [("ETHUSDT_1h", target_csv)], tmp_path / "out",
    )
    assert json_path.exists() and html_path.exists()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["targets"][0]["label"] == "ETHUSDT_1h"
    assert "Frozen source genome" in saved["protocol"]
    assert "ETHUSDT_1h" in html_path.read_text(encoding="utf-8")
    assert len(result["targets"]) == 1
