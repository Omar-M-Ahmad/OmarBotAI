from __future__ import annotations

import html
import json
from pathlib import Path


def _metric_card(label: str, value: str) -> str:
    return f'<div><small>{html.escape(label)}</small><div class="metric">{html.escape(value)}</div></div>'


def _benchmark_text(benchmark: dict | None) -> str:
    if not benchmark:
        return ""
    return (
        f'<p class="note">Buy-and-hold BTC benchmark, including fees and slippage: '
        f'<strong>{benchmark["total_return_pct"]:.2f}%</strong> return · '
        f'{benchmark["max_drawdown_pct"]:.2f}% max drawdown.</p>'
    )


def write_report(result: dict, out_dir: str = "reports") -> tuple[Path, Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "evolution_results.json"
    html_path = directory / "evolution_report.html"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    candidate = result["winner"]
    benchmarks = result.get("benchmarks", {})
    selection = candidate.get("selection", {"accepted": True, "rejection_reasons": [], "criteria": {}})
    sections = []

    section_specs = [
        ("train", "Training · 70% · multi-window", None),
        ("validation", "Selection validation · 15%", "validation"),
    ]
    if candidate.get("test") is not None:
        section_specs.append(("test", "Final chronological test · diagnostic only", "test"))

    for key, title, benchmark_key in section_specs:
        metrics = candidate[key]
        if key == "train":
            cards = "".join((
                _metric_card("Mean fold return", f'{metrics["total_return_pct"]:.2f}%'),
                _metric_card("Median fold return", f'{metrics["median_return_pct"]:.2f}%'),
                _metric_card("Worst fold return", f'{metrics["worst_fold_return_pct"]:.2f}%'),
                _metric_card("Worst fold drawdown", f'{metrics["max_drawdown_pct"]:.2f}%'),
                _metric_card("Profitable folds", f'{metrics["profitable_folds"]}/{metrics["fold_count"]}'),
                _metric_card("Total closed trades", str(metrics["trades"])),
                _metric_card("Win rate", f'{metrics["win_rate_pct"]:.1f}%'),
            ))
            train_benchmark = benchmarks.get("training", {})
            benchmark_text = (
                f'<p class="note">Buy-and-hold BTC mean fold return: '
                f'{train_benchmark.get("mean_return_pct", 0.0):.2f}%.</p>'
            )
        else:
            cards = "".join((
                _metric_card("Return", f'{metrics["total_return_pct"]:.2f}%'),
                _metric_card("Max drawdown", f'{metrics["max_drawdown_pct"]:.2f}%'),
                _metric_card("Sharpe (approx.)", f'{metrics["sharpe_ratio"]:.2f}'),
                _metric_card("Closed trades", str(metrics["trades"])),
                _metric_card("Win rate", f'{metrics["win_rate_pct"]:.1f}%'),
                _metric_card("Final equity", f'USD {metrics["final_equity"]:.2f}'),
                _metric_card("Fees paid", f'USD {metrics["fees_paid"]:.2f}'),
            ))
            benchmark_text = _benchmark_text(benchmarks.get(benchmark_key))
        sections.append(
            f'<section class="card"><h2>{title}</h2><div class="grid">{cards}</div>{benchmark_text}</section>'
        )

    if candidate.get("test") is None:
        reasons = "".join(
            f'<li>{html.escape(reason)}</li>' for reason in selection.get("rejection_reasons", [])
        )
        sections.append(
            '<section class="card"><h2>Final diagnostic period withheld</h2>'
            '<p class="note warning">No candidate passed the training and validation acceptance gates. '
            'The final chronological period and its buy-and-hold benchmark were not evaluated.</p>'
            f'<ul>{reasons}</ul></section>'
        )

    fold_rows = ""
    benchmark_folds = {item["fold"]: item for item in benchmarks.get("training", {}).get("folds", [])}
    for fold in candidate["train"].get("folds", []):
        metrics = fold["metrics"]
        benchmark = benchmark_folds.get(fold["fold"], {})
        fold_rows += (
            f'<tr><td>{fold["fold"]}</td><td>{html.escape(fold.get("regime", "n/a"))}</td><td>{html.escape(fold["start_timestamp"])} → '
            f'{html.escape(fold["end_timestamp"])}</td><td>{metrics["total_return_pct"]:.2f}%</td>'
            f'<td>{benchmark.get("total_return_pct", 0.0):.2f}%</td>'
            f'<td>{metrics["max_drawdown_pct"]:.2f}%</td><td>{metrics["trades"]}</td>'
            f'<td>{metrics["fitness"]:.2f}</td></tr>'
        )

    history_rows = "".join(
        f'<tr><td>{item["generation"]}</td><td>{item["best_fitness"]:.3f}</td>'
        f'<td>{item["median_fitness"]:.3f}</td><td>{item["mean_train_return_pct"]:.2f}%</td>'
        f'<td>{item["worst_train_fold_return_pct"]:.2f}%</td>'
        f'<td>{item["worst_fold_drawdown_pct"]:.2f}%</td>'
        f'<td>{item["profitable_folds"]}</td><td>{item["unique_genomes"]}</td>'
        f'<td>{item.get("unique_behaviors", 0)}</td><td>{item.get("behavior_diversity", 0.0):.1%}</td>'
        f'<td>{item["elapsed_seconds"]:.1f}s</td></tr>'
        for item in result["history"]
    )
    bars = result["bars"]
    memory = result.get("behavior_memory", {})
    memory_summary = (
        f'<p class="note">Behaviour memory: {memory.get("unique_behaviors_seen", 0)} distinct behaviour patterns · '
        f'{memory.get("total_observations", 0)} observations · '
        f'{memory.get("profitable_observations", 0)} profitable-pattern observations · '
        f'{memory.get("failed_observations", 0)} failed-pattern observations.</p>'
        f'<p class="note">Memory scope: <code>{html.escape(str(memory.get("scope_id") or "disabled"))}</code> · '
        f'store: <code>{html.escape(str(memory.get("path") or "disabled"))}</code></p>'
    )
    warning = html.escape(result["warning"])
    protocol = html.escape(result["selection_protocol"])
    gate_label = "ACCEPTED" if selection.get("accepted") else "REJECTED"
    gate_class = "accepted" if selection.get("accepted") else "warning"
    rejection_items = "".join(
        f'<li>{html.escape(reason)}</li>' for reason in selection.get("rejection_reasons", [])
    )
    criteria = selection.get("criteria", {})
    criteria_text = (
        f'Minimum validation trades: {criteria.get("min_validation_trades", "n/a")} · '
        f'Minimum profitable training folds: {criteria.get("min_profitable_folds", "n/a")} · '
        f'Minimum validation return: {criteria.get("min_validation_return_pct", "n/a")}% · '
        f'Maximum validation drawdown: {criteria.get("max_validation_drawdown_pct", "n/a")}%'
    )
    doc = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OmarBotAI Evolution Report</title>
<style>
:root{{color-scheme:dark}}body{{font:15px system-ui;background:#0b1220;color:#e5eefb;margin:0;padding:32px}}
main{{max-width:1100px;margin:auto}}.card{{background:#121e31;border:1px solid #263a56;border-radius:14px;padding:20px;margin:16px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:14px}}.metric{{font-size:24px;font-weight:700;color:#65b8ff;margin-top:4px}}
small,.muted{{color:#a8bbd2}}table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #263a56;text-align:left;white-space:nowrap}}
.note{{line-height:1.6;color:#cad7e7}}code{{overflow-wrap:anywhere}}.warning{{color:#ffd28a}}.accepted{{color:#7bdba6}}
</style></head><body><main><h1>OmarBotAI · Evolution Report</h1>
<p class="muted">Causal next-open execution · long-only spot · fees and slippage included · vectorized evaluation</p>
<section class="card"><h2>Dataset and protocol</h2>
<p class="note">{bars["total"]:,} candles: {bars["train"]:,} training, {bars["validation"]:,} validation, {bars["test"]:,} final diagnostic period.</p>
<p class="note">{protocol}</p>
<p class="note">Distinct validation candidates: {result["candidate_count"]} · training folds: {result["config"]["training_folds"]}</p>
{memory_summary}
<p class="note">SHA-256: <code>{html.escape(result["data"]["sha256"])}</code></p>
<p class="note warning">{warning}</p></section>
<section class="card"><h2>Candidate acceptance: <span class="{gate_class}">{gate_label}</span></h2>
<p class="note">{html.escape(criteria_text)}</p>
<ul>{rejection_items}</ul></section>
{''.join(sections)}
<section class="card"><h2>Training window consistency</h2><div style="overflow-x:auto"><table><thead><tr><th>Fold</th><th>Market regime</th><th>Period</th><th>Strategy return</th><th>BTC buy-hold return</th><th>Max DD</th><th>Trades</th><th>Fitness</th></tr></thead><tbody>{fold_rows}</tbody></table></div></section>
<section class="card"><h2>Evolution by generation</h2><div style="overflow-x:auto"><table><thead><tr><th>Generation</th><th>Best robust fitness</th><th>Median fitness</th><th>Mean fold return</th><th>Worst fold return</th><th>Worst fold DD</th><th>Profitable folds</th><th>Unique genomes</th><th>Unique behaviours</th><th>Behaviour diversity</th><th>Elapsed</th></tr></thead><tbody>{history_rows}</tbody></table></div></section>
<section class="card"><h2>Execution assumptions and limitations</h2>
<p class="note">Signals are computed from completed candles and entries execute at the following candle open. Stop-loss and take-profit are checked against OHLC; when both levels trade within one candle that opens between them, stop-loss is assumed first. Stop gaps fill at the worse opening price. Signal and max-hold exits execute at the next open. Open positions at a segment end are liquidated at the final close.</p>
<p class="note">Fees apply on entry and exit. Slippage applies to both sides. Buy-and-hold benchmark invests at the first candle open and liquidates at the final close.</p>
<p class="note">This simulator does not model order-book depth, partial fills, market impact, exchange outages or live execution latency. Historical periods shown in previous reports are diagnostic only; future confirmation requires genuinely new data and paper trading.</p></section>
</main></body></html>'''
    html_path.write_text(doc, encoding="utf-8")
    return json_path, html_path
