from __future__ import annotations
import json,html
from pathlib import Path

def write_report(result:dict,out_dir:str="reports")->tuple[Path,Path]:
    p=Path(out_dir); p.mkdir(parents=True,exist_ok=True)
    jp=p/"evolution_results.json"; hp=p/"evolution_report.html"
    jp.write_text(json.dumps(result,indent=2),encoding="utf-8")
    v=result["winner"]["validation"]
    rows="".join(f"<tr><td>{g['generation']}</td><td>{g['best_fitness']:.3f}</td><td>{g['median_fitness']:.3f}</td><td>{g['best_train_return_pct']:.2f}%</td><td>{g['best_train_drawdown_pct']:.2f}%</td></tr>" for g in result["history"])
    doc=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OmarBotAI Evolution Report</title><style>body{{font:15px system-ui;background:#0b1220;color:#e5eefb;margin:0;padding:32px}}main{{max-width:1050px;margin:auto}}.card{{background:#121e31;border:1px solid #263a56;border-radius:14px;padding:20px;margin:16px 0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}}.metric{{font-size:25px;font-weight:700;color:#65b8ff}}small{{color:#a8bbd2}}table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #263a56;text-align:left}}</style></head><body><main><h1>OmarBotAI · Evolution Report</h1><p><small>Research output · long-only spot · fees and slippage included</small></p><section class="card"><h2>Best validation candidate</h2><div class="grid"><div><small>Validation return</small><div class="metric">{v['total_return_pct']:.2f}%</div></div><div><small>Max drawdown</small><div class="metric">{v['max_drawdown_pct']:.2f}%</div></div><div><small>Approx. Sharpe</small><div class="metric">{v['sharpe_ratio']:.2f}</div></div><div><small>Closed trades</small><div class="metric">{v['trades']}</div></div><div><small>Win rate</small><div class="metric">{v['win_rate_pct']:.1f}%</div></div><div><small>Final equity</small><div class="metric">&#36;{v['final_equity']:.2f}</div></div></div></section><section class="card"><h2>Evolution by generation</h2><table><thead><tr><th>Generation</th><th>Best fitness</th><th>Median fitness</th><th>Train return</th><th>Train drawdown</th></tr></thead><tbody>{rows}</tbody></table></section><section class="card"><h2>Research limitations</h2><p>{html.escape(result['warning'])}</p><p>Not evidence of live profitability. A separate untouched holdout and paper-trading phase are mandatory.</p></section></main></body></html>'''
    hp.write_text(doc,encoding="utf-8")
    return jp,hp
