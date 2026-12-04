"""Frozen-genome transfer evaluation on independent spot markets and timeframes."""
from __future__ import annotations

import hashlib
import html
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .backtest import MarketArrays, buy_and_hold, run_backtest
from .genetics import Genome
from .market import Bar, build_features, features_to_arrays, load_csv


def _fingerprint(bars: list[Bar]) -> str:
    digest = hashlib.sha256()
    for bar in bars:
        row = "|".join((bar.timestamp, format(bar.open, ".17g"), format(bar.high, ".17g"),
                        format(bar.low, ".17g"), format(bar.close, ".17g"), format(bar.volume, ".17g")))
        digest.update(row.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _parse_utc_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _calendar_overlap(source_data: dict, target_bars: list[Bar]) -> bool | None:
    source_start = _parse_utc_timestamp(source_data.get("first_timestamp"))
    source_end = _parse_utc_timestamp(source_data.get("last_timestamp"))
    target_start = _parse_utc_timestamp(target_bars[0].timestamp)
    target_end = _parse_utc_timestamp(target_bars[-1].timestamp)
    if (
        source_start is None
        or source_end is None
        or target_start is None
        or target_end is None
    ):
        return None
    return max(source_start, target_start) <= min(source_end, target_end)


def evaluate_transfer(
    source_result: dict,
    target_bars: list[Bar],
    target_label: str,
    initial_cash: float | None = None,
    fee: float | None = None,
    slippage: float | None = None,
) -> dict:
    """Evaluate a previously accepted, frozen source genome on a separate dataset.

    No target-market fitting, mutation, ranking, or parameter adjustment occurs.
    The complete target series is an out-of-domain evaluation set.
    """
    if not target_label.strip():
        raise ValueError("target_label must not be empty")
    if len(target_bars) < 300:
        raise ValueError("Transfer evaluation requires at least 300 target candles")
    if not source_result.get("selection", {}).get("accepted", False):
        raise ValueError("Source candidate was rejected; only accepted frozen candidates can be transfer-tested")
    source_hash = source_result.get("data", {}).get("sha256")
    if not source_hash:
        raise ValueError("Source report is missing its dataset fingerprint")
    target_hash = _fingerprint(target_bars)
    if target_hash == source_hash:
        raise ValueError("Target dataset matches the source dataset; transfer evaluation requires independent data")

    config = source_result.get("config", {})
    cash = float(initial_cash if initial_cash is not None else config.get("initial_cash", 1000.0))
    fee_rate = float(fee if fee is not None else config.get("fee_rate", .001))
    slip = float(slippage if slippage is not None else config.get("slippage", .0005))
    if cash <= 0 or not (0 <= fee_rate < 1) or not (0 <= slip < 1):
        raise ValueError("Cash must be positive; fee and slippage must be in [0, 1)")

    genome = Genome.from_dict(source_result["winner"]["genome"])
    feature_arrays = features_to_arrays(build_features(target_bars))
    market = MarketArrays.from_bars(target_bars)
    strategy = asdict(run_backtest(target_bars, feature_arrays, genome, cash, fee_rate, slip, market))
    benchmark = asdict(buy_and_hold(target_bars, cash, fee_rate, slip))
    return {
        "label": target_label.strip(),
        "calendar_period_overlap_with_source": _calendar_overlap(source_result["data"], target_bars),
        "source_period": {
            "first_timestamp": source_result["data"].get("first_timestamp"),
            "last_timestamp": source_result["data"].get("last_timestamp"),
        },
        "data": {
            "sha256": target_hash,
            "bars": len(target_bars),
            "first_timestamp": target_bars[0].timestamp,
            "last_timestamp": target_bars[-1].timestamp,
        },
        "execution": {"initial_cash": cash, "fee_rate": fee_rate, "slippage": slip},
        "strategy": strategy,
        "buy_and_hold": benchmark,
        "excess_return_pct": strategy["total_return_pct"] - benchmark["total_return_pct"],
        "outperformed_buy_and_hold": strategy["total_return_pct"] > benchmark["total_return_pct"],
    }


def run_generalization(
    source_report_path: str | Path,
    targets: list[tuple[str, str | Path]],
    out_dir: str | Path = "reports/generalization",
    initial_cash: float | None = None,
    fee: float | None = None,
    slippage: float | None = None,
) -> tuple[dict, Path, Path]:
    """Load one accepted source report and evaluate its unchanged genome on each target."""
    source_path = Path(source_report_path)
    source_result = json.loads(source_path.read_text(encoding="utf-8"))
    if not targets:
        raise ValueError("At least one --target LABEL=CSV target is required")
    labels = [label.strip() for label, _ in targets]
    if any(not label for label in labels) or len(set(labels)) != len(labels):
        raise ValueError("Target labels must be non-empty and unique")

    evaluations = []
    for label, csv_path in targets:
        bars = load_csv(str(csv_path))
        evaluations.append(evaluate_transfer(source_result, bars, label, initial_cash, fee, slippage))

    result = {
        "protocol": (
            "Frozen source genome evaluated once on each independent target dataset. "
            "No target fitting, evolution, candidate selection, or parameter tuning is performed."
        ),
        "source": {
            "report": str(source_path),
            "data_sha256": source_result["data"]["sha256"],
            "candidate_accepted": source_result["selection"]["accepted"],
        },
        "targets": evaluations,
        "warning": (
            "Transfer results are out-of-domain historical diagnostics, not proof of future profitability. "
            "A different dataset fingerprint does not guarantee statistical independence; cross-timeframe datasets "
            "may cover overlapping calendar periods. Calendar overlap is reported explicitly. Markets and timeframes "
            "may also have different liquidity, fee tiers, and execution conditions. "
            "Do not tune the genome on these target results and then describe the same targets as unseen."
        ),
    }

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "generalization_results.json"
    html_path = directory / "generalization_report.html"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    rows = []
    for item in evaluations:
        strategy = item["strategy"]
        benchmark = item["buy_and_hold"]
        rows.append(
            "<tr>"
            f"<td>{html.escape(item['label'])}</td>"
            f"<td>{item['data']['bars']:,}</td>"
            f"<td>{strategy['total_return_pct']:.2f}%</td>"
            f"<td>{benchmark['total_return_pct']:.2f}%</td>"
            f"<td>{item['excess_return_pct']:+.2f}%</td>"
            f"<td>{'yes' if item['calendar_period_overlap_with_source'] is True else 'no' if item['calendar_period_overlap_with_source'] is False else 'unknown'}</td>"
            f"<td>{strategy['max_drawdown_pct']:.2f}%</td>"
            f"<td>{strategy['sharpe_ratio']:.2f}</td>"
            f"<td>{strategy['trades']}</td>"
            "</tr>"
        )
    warning = html.escape(result["warning"])
    protocol = html.escape(result["protocol"])
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OmarBotAI · Cross-market generalization</title>
<style>
:root{{color-scheme:dark}}body{{font:15px system-ui;background:#0b1220;color:#e5eefb;margin:0;padding:32px}}
main{{max-width:1100px;margin:auto}}section{{background:#121e31;border:1px solid #263a56;border-radius:14px;padding:20px;margin:16px 0}}
.note{{color:#cad7e7;line-height:1.6}}.muted{{color:#a8bbd2}}table{{width:100%;border-collapse:collapse}}
td,th{{padding:11px;border-bottom:1px solid #263a56;text-align:left;white-space:nowrap}}
</style></head><body><main><h1>OmarBotAI · Transfer evaluation</h1>
<p class="muted">Frozen genome · independent target data · spot buy-and-hold benchmark · fees and slippage included</p>
<section><h2>Protocol</h2><p class="note">{protocol}</p>
<p class="note">Source data SHA-256: <code>{html.escape(result["source"]["data_sha256"])}</code></p>
<p class="note">The source candidate passed its own acceptance gates before transfer evaluation.</p></section>
<section><h2>Cross-market and cross-timeframe results</h2><div style="overflow-x:auto"><table>
<thead><tr><th>Target</th><th>Candles</th><th>Frozen strategy</th><th>Buy &amp; hold</th><th>Excess return</th><th>Calendar overlap</th><th>Max DD</th><th>Sharpe</th><th>Trades</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></section>
<section><h2>Interpretation limits</h2><p class="note">{warning}</p></section>
</main></body></html>"""
    html_path.write_text(document, encoding="utf-8")
    return result, json_path, html_path


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="omarbotai generalize",
        description="Evaluate an accepted frozen genome on independent markets or timeframes",
    )
    parser.add_argument("--source", required=True, help="Accepted evolution_results.json source report")
    parser.add_argument("--target", action="append", required=True, metavar="LABEL=CSV",
                        help="Independent target dataset; repeat for multiple markets/timeframes")
    parser.add_argument("--cash", type=float, default=None)
    parser.add_argument("--fee", type=float, default=None)
    parser.add_argument("--slippage", type=float, default=None)
    parser.add_argument("--out", default="reports/generalization")
    args = parser.parse_args(argv)

    targets = []
    for item in args.target:
        if "=" not in item:
            parser.error(f"Invalid --target {item!r}; expected LABEL=CSV")
        label, path = item.split("=", 1)
        if not label.strip() or not path.strip():
            parser.error(f"Invalid --target {item!r}; expected LABEL=CSV")
        targets.append((label.strip(), path.strip()))

    try:
        result, json_path, html_path = run_generalization(
            args.source, targets, args.out, args.cash, args.fee, args.slippage,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Generalization failed: {exc}\\n")
    print(json.dumps({
        "source": result["source"],
        "targets": [{
            "label": item["label"],
            "strategy_return_pct": item["strategy"]["total_return_pct"],
            "buy_and_hold_return_pct": item["buy_and_hold"]["total_return_pct"],
            "excess_return_pct": item["excess_return_pct"],
            "max_drawdown_pct": item["strategy"]["max_drawdown_pct"],
            "trades": item["strategy"]["trades"],
        } for item in result["targets"]],
        "json_report": str(json_path),
        "html_report": str(html_path),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
