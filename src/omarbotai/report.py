from __future__ import annotations

import html
import json
from pathlib import Path


def _metric_card(label: str, value: str) -> str:
    return f'<div><small>{html.escape(label)}</small><div class="metric">{html.escape(value)}</div></div>'


def write_report(result: dict, out_dir: str = "reports") -> tuple[Path, Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "evolution_results.json"
    html_path = directory / "evolution_report.html"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    winner = result["winner"]
    sections = []
    for key, title in (("train", "Training · 70%"), ("validation", "Selection validation · 15%"),
                       ("test", "Untouched final test · 15%")):
        metrics = winner[key]
        cards = "".join((
            _metric_card("Return", f'{metrics["total_return_pct"]:.2f}%'),
            _metric_card("Max drawdown", f'{metrics["max_drawdown_pct"]:.2f}%'),
            _metric_card("Sharpe (approx.)", f'{metrics["sharpe_ratio"]:.2f}'),
            _metric_card("Closed trades", str(metrics["trades"])),
            _metric_card("Win rate", f'{metrics["win_rate_pct"]:.1f}%'),
            _metric_card("Final equity", f'USD {metrics["final_equity"]:.2f}'),
            _metric_card("Fees paid", f'USD {metrics["fees_paid"]:.2f}'),
        ))
        sections.append(f'<section class="card"><h2>{title}</h2><div class="grid">{cards}</div></section>')

    history_rows = "".join(
        f'<tr><td>{item["generation"]}</td><td>{item["best_fitness"]:.3f}</td>'
        f'<td>{item["median_fitness"]:.3f}</td><td>{item["best_train_return_pct"]:.2f}%</td>'
        f'<td>{item["best_train_drawdown_pct"]:.2f}%</td><td>{item["unique_genomes"]}</td>'
        f'<td>{item["elapsed_seconds"]:.1f}s</td></tr>' for item in result["history"]
    )
    bars = result["bars"]
    doc = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OmarBotAI Evolution Report</title>
<style>
:root{{color-scheme:dark}}body{{font:15px system-ui;background:#0b1220;color:#e5eefb;margin:0;padding:32px}}
main{{max-width:1100px;margin:auto}}.card{{background:#121e31;border:1px solid #263a56;border-radius:14px;padding:20px;margin:16px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:14px}}.metric{{font-size:24px;font-weight:700;color:#65b8ff;margin-top:4px}}
small,.muted{{color:#a8bbd2}}table{{width:100%;border-collapse:collapse;overflow:auto}}td,th{{padding:10px;border-bottom:1px solid #263a56;text-align:left}}
.note{{line-height:1.6;color:#cad7e7}}code{{overflow-wrap:anywhere}}
</style></head><body><main><h1>OmarBotAI · Evolution Report</h1>
<p class="muted">Causal next-open execution · long-only spot · fees and slippage included · NumPy vectorized evaluation</p>
<section class="card"><h2>Dataset and protocol</h2><p class="note">{bars["total"]:,} candles: {bars["train"]:,} training, {bars["validation"]:,} validation, {bars["test"]:,} untouched test.</p>
<p class="note">Champion is selected using validation only. The final test segment is evaluated once and does not rank candidates.</p>
<p class="note">SHA-256: <code>{html.escape(result["data"]["sha256"])}</code></p></section>
{''.join(sections)}
<section class="card"><h2>Evolution by generation</h2><div style="overflow-x:auto"><table><thead><tr><th>Generation</th><th>Best fitness</th><th>Median fitness</th><th>Best train return</th><th>Best train DD</th><th>Unique genomes</th><th>Elapsed</th></tr></thead><tbody>{history_rows}</tbody></table></div></section>
<section class="card"><h2>Execution assumptions and limitations</h2>
<p class="note">Signals are computed from completed candles and entries execute at the following candle open. Stop-loss and take-profit are checked against OHLC; when both levels are touched in one candle that opens between them, stop-loss is assumed first. Stop gaps fill at the worse opening price. Signal and max-hold exits execute at the next open. Open positions at the dataset end are liquidated at the final close.</p>
<p class="note">Fees apply on entry and exit. Slippage is applied to both sides, including conservative target fills. The test segment is an estimate, not a guarantee. The simulator does not model order-book depth, partial fills, or market impact.</p>
<p class="note">{html.escape(result["warning"])}</p></section>
</main></body></html>'''
    html_path.write_text(doc, encoding="utf-8")
    return json_path, html_path
