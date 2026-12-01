import pytest

from omarbotai.market import Bar, build_features, load_csv


def test_load_csv_rejects_duplicate_or_out_of_order_timestamps(tmp_path):
    path = tmp_path / "bad.csv"
    rows = ["timestamp,open,high,low,close,volume"]
    for index in range(300):
        stamp = "2025-01-01T00:00:00Z" if index in (0, 1) else f"2025-01-01T{index:02d}:00:00Z"
        rows.append(f"{stamp},100,101,99,100,10")
    path.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_csv(str(path))


def test_features_are_finite_for_causal_candle_sequence():
    bars = [Bar(str(index), 100, 101, 99, 100 + index * .01, 10) for index in range(20)]
    for row in build_features(bars):
        assert all(value == value and abs(value) < float("inf") for value in row.values())
