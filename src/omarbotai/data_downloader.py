"""Download and normalize Binance Spot historical klines (no API key required)."""
from __future__ import annotations

import argparse
import calendar
import csv
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit

BASE_URL = "https://data.binance.vision/data/spot"
CSV_FIELDS = ("timestamp", "open", "high", "low", "close", "volume")
KLINE_COLUMNS = 12
ALLOWED_DOWNLOAD_HOST = "data.binance.vision"


def _month_days(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def _iter_months(start: date, end: date) -> Iterable[tuple[int, int]]:
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        month += 1
        if month == 13:
            year, month = year + 1, 1


def _timestamp_to_iso(raw: str) -> str:
    value = int(raw)
    # Binance Spot archives switched from milliseconds to microseconds in 2025.
    seconds = value / (1_000_000 if value >= 100_000_000_000_000 else 1_000)
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def parse_kline_zip(payload: bytes) -> list[tuple[int, str, str, str, str, str, str]]:
    """Parse Binance's headerless 12-column kline ZIP into normalized OHLCV rows."""
    rows: dict[int, tuple[int, str, str, str, str, str, str]] = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("The downloaded ZIP contains no CSV file")
        with archive.open(csv_names[0]) as raw_file:
            text_file = io.TextIOWrapper(raw_file, encoding="utf-8-sig", newline="")
            for line_number, row in enumerate(csv.reader(text_file), start=1):
                if not row:
                    continue
                if len(row) < KLINE_COLUMNS:
                    raise ValueError(f"Malformed Binance kline row {line_number}: expected 12 columns")
                try:
                    open_time = int(row[0])
                    values = tuple(row[1:6])
                    op, high, low, close, volume = map(float, values)
                except ValueError:
                    # Ignore a possible header row, but not malformed numeric data.
                    if line_number == 1 and row[0].lower() in {"open_time", "open time"}:
                        continue
                    raise ValueError(f"Non-numeric Binance kline value on row {line_number}") from None
                if min(op, high, low, close) <= 0 or volume < 0:
                    raise ValueError(f"Invalid OHLCV values on row {line_number}")
                if high < max(op, low, close) or low > min(op, high, close):
                    raise ValueError(f"Invalid OHLC bounds on row {line_number}")
                rows[open_time] = (
                    open_time, _timestamp_to_iso(row[0]),
                    values[0], values[1], values[2], values[3], values[4],
                )
    return [rows[key] for key in sorted(rows)]


def _validate_download_url(url: str) -> None:
    """Reject non-HTTPS URLs and hosts other than Binance's public archive host."""
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != ALLOWED_DOWNLOAD_HOST
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
    ):
        raise ValueError("Download URL must use HTTPS on data.binance.vision")


def _download_zip(url: str, timeout: int = 180, retries: int = 5) -> bytes | None:
    """Download one archive with a generous timeout and exponential-backoff retries."""
    _validate_download_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "OmarBotAI/0.2"})
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            # The strict host/scheme allowlist above makes this archive fetch intentional.
            with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code not in {408, 425, 429, 500, 502, 503, 504}:
                raise RuntimeError(f"Binance archive request failed ({exc.code}): {url}") from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        if attempt < retries:
            delay = min(60, 2 ** attempt)
            print(
                f"  Connection interrupted; retry {attempt + 1}/{retries} in {delay}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(
        f"Could not download Binance archive after {retries + 1} attempts "
        f"(timeout={timeout}s): {last_error}. Check your connection or try a VPN/network "
        "that can reach data.binance.vision."
    ) from last_error


def download_spot_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    years: int = 5,
    output: str | Path = "data/BTCUSDT_1h.csv",
    timeout: int = 180,
    retries: int = 5,
) -> dict:
    """Download monthly Spot archives, falling back to daily files when needed."""
    symbol = symbol.strip().upper()
    if not symbol.isalnum():
        raise ValueError("Symbol must contain only letters and numbers (for example BTCUSDT)")
    if years < 1 or years > 20:
        raise ValueError("Years must be between 1 and 20")
    if not interval or "/" in interval or "\\" in interval:
        raise ValueError("Invalid interval")
    if timeout < 1 or retries < 0:
        raise ValueError("Timeout must be positive and retries cannot be negative")

    today = datetime.now(timezone.utc).date()
    end_date = today.fromordinal(today.toordinal() - 1)  # Archives publish completed UTC days.
    try:
        start_date = today.replace(year=today.year - years)
    except ValueError:
        start_date = today.replace(year=today.year - years, day=28)
    collected: dict[int, tuple[int, str, str, str, str, str, str]] = {}
    downloaded_archives = 0
    missing_archives = 0

    def add_archive(url: str) -> bool:
        nonlocal downloaded_archives, missing_archives
        payload = _download_zip(url, timeout=timeout, retries=retries)
        if payload is None:
            missing_archives += 1
            return False
        parsed = parse_kline_zip(payload)
        for row in parsed:
            collected[row[0]] = row
        downloaded_archives += 1
        return True

    for year, month in _iter_months(start_date, end_date):
        first = date(year, month, 1)
        last = date(year, month, _month_days(year, month))
        day_start = max(first, start_date)
        day_end = min(last, end_date)
        is_full_month = day_start == first and day_end == last
        monthly_url = (
            f"{BASE_URL}/monthly/klines/{symbol}/{interval}/"
            f"{symbol}-{interval}-{year}-{month:02d}.zip"
        )
        print(f"Downloading Spot {symbol} {interval}: {year}-{month:02d}", flush=True)
        if is_full_month and add_archive(monthly_url):
            continue

        # Partial months and not-yet-published monthly archives use daily Spot ZIPs.
        for day_number in range(day_start.day, day_end.day + 1):
            day = date(year, month, day_number)
            daily_url = (
                f"{BASE_URL}/daily/klines/{symbol}/{interval}/"
                f"{symbol}-{interval}-{day.isoformat()}.zip"
            )
            add_archive(daily_url)

    if not collected:
        raise RuntimeError(
            "No Spot candles were downloaded. Check the symbol/interval and try again later."
        )

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ordered = [collected[key] for key in sorted(collected)]
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_FIELDS)
        for _, timestamp, op, high, low, close, volume in ordered:
            writer.writerow((timestamp, op, high, low, close, volume))

    return {
        "market": "SPOT",
        "symbol": symbol,
        "interval": interval,
        "first_timestamp": ordered[0][1],
        "last_timestamp": ordered[-1][1],
        "candles": len(ordered),
        "archives_downloaded": downloaded_archives,
        "archives_missing": missing_archives,
        "output": str(destination),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="omarbotai download",
        description="Download historical Binance Spot OHLCV candles and save a project-ready CSV.",
    )
    parser.add_argument("--symbol", default="BTCUSDT", help="Spot symbol, e.g. BTCUSDT")
    parser.add_argument("--interval", default="1h", help="Kline interval, e.g. 1h, 15m, 1d")
    parser.add_argument("--years", type=int, default=5, help="Historical period in years (default: 5)")
    parser.add_argument("--out", default=None, help="Output CSV path")
    parser.add_argument("--timeout", type=int, default=180, help="Timeout per archive in seconds (default: 180)")
    parser.add_argument("--retries", type=int, default=5, help="Retries after network errors (default: 5)")
    args = parser.parse_args(argv)
    output = args.out or f"data/{args.symbol.upper()}_{args.interval}.csv"
    try:
        result = download_spot_klines(
            args.symbol, args.interval, args.years, output,
            timeout=args.timeout, retries=args.retries
        )
    except (ValueError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Download failed: {exc}\n")
    print("\n".join(f"{key}: {value}" for key, value in result.items()))


if __name__ == "__main__":
    main()
