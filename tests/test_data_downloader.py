import csv
import io
import zipfile
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from omarbotai.data_downloader import parse_kline_zip


def _zip_with_rows(rows):
    raw = io.StringIO()
    writer = csv.writer(raw)
    writer.writerows(rows)
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sample.csv", raw.getvalue())
    return payload.getvalue()


def test_parse_spot_zip_handles_milliseconds_and_microseconds():
    old_ms = int(datetime(2024, 12, 31, tzinfo=timezone.utc).timestamp() * 1000)
    new_us = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000)

    def row(timestamp, price):
        value = float(price)
        return [
            timestamp, str(value), str(value + 2), str(value - 2), str(value + 1),
            "10", timestamp, "100", "5", "4", "40", "0",
        ]

    parsed = parse_kline_zip(_zip_with_rows([row(new_us, "101"), row(old_ms, "100")]))
    assert [item[1] for item in parsed] == ["2024-12-31 00:00:00", "2025-01-01 00:00:00"]
    assert tuple(map(float, parsed[0][2:])) == (100.0, 102.0, 98.0, 101.0, 10.0)


def test_parse_spot_zip_deduplicates_open_times():
    ts = int(datetime(2025, 2, 1, tzinfo=timezone.utc).timestamp() * 1_000_000)
    row = [ts, "100", "102", "98", "101", "10", ts, "100", "5", "4", "40", "0"]
    parsed = parse_kline_zip(_zip_with_rows([row, row]))
    assert len(parsed) == 1


def test_download_zip_rejects_non_binance_hosts_before_network_access():
    import omarbotai.data_downloader as downloader

    with patch.object(downloader.urllib.request, "urlopen") as urlopen:
        with pytest.raises(ValueError, match="data.binance.vision"):
            downloader._download_zip("https://example.invalid/archive.zip")
        urlopen.assert_not_called()


@pytest.mark.parametrize(
    "url",
    [
        "http://data.binance.vision/archive.zip",
        "https://data.binance.vision.evil.example/archive.zip",
        "https://user@data.binance.vision/archive.zip",
        "https://data.binance.vision:444/archive.zip",
    ],
)
def test_download_zip_rejects_unsafe_url_variants(url):
    import omarbotai.data_downloader as downloader

    with pytest.raises(ValueError, match="HTTPS on data.binance.vision"):
        downloader._download_zip(url)


def test_download_zip_retries_after_timeout():
    import omarbotai.data_downloader as downloader

    payload = b"small test archive"
    with (
        patch.object(
            downloader.urllib.request,
            "urlopen",
            side_effect=[TimeoutError("slow network"), io.BytesIO(payload)],
        ),
        patch.object(downloader.time, "sleep"),
    ):
        assert downloader._download_zip(
            "https://data.binance.vision/archive.zip", timeout=1, retries=1
        ) == payload
