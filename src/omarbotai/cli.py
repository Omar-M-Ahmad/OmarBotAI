from __future__ import annotations

import argparse
import json
import random
import sys
import time

from .evolution import evolve
from .market import Bar, load_csv
from .report import write_report


def synthetic_bars(n: int = 1800, seed: int = 7) -> list[Bar]:
    rng = random.Random(seed)
    price = 100.0
    output = []
    for index in range(n):
        regime = .00025 if (index // 180) % 2 == 0 else -.00012
        shock = rng.gauss(regime, .008)
        open_price = price
        close = max(1, open_price * (1 + shock))
        high = max(open_price, close) * (1 + rng.random() * .004)
        low = min(open_price, close) * (1 - rng.random() * .004)
        volume = max(1, rng.lognormvariate(5, .5) * (1 + abs(shock) * 30))
        output.append(Bar(f"index:{index}", open_price, high, low, close, volume))
        price = close
    return output


def _elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _progress(event: dict) -> None:
    phase = event["phase"]
    if phase == "features":
        print(f"Preparing causal features for {event['total']:,} candles...", flush=True)
    elif phase == "resumed":
        print(f"Resuming from checkpoint: {event['completed']}/{event['generations']} generations complete.", flush=True)
    elif phase == "generation_start":
        print(
            f"\nGeneration {event['generation']}/{event['generations']} — "
            f"evaluating {event['population']:,} brains across {event['training_folds']} training windows",
            flush=True,
        )
    elif phase == "evaluating":
        percent = event["completed"] / event["total"] * 100
        line = (f"  {event['completed']:,}/{event['total']:,} brains ({percent:5.1f}%)"
                f" | best robust fitness {event['best_fitness']:.3f}"
                f" | elapsed {_elapsed(event['elapsed_seconds'])}")
        print("\r" + line.ljust(110), end="", flush=True)
    elif phase == "generation_complete":
        print(
            f"\n  Completed in {_elapsed(event['elapsed_seconds'])}"
            f" | mean fold return {event['mean_train_return_pct']:.2f}%"
            f" | worst fold {event['worst_train_fold_return_pct']:.2f}%"
            f" | worst DD {event['worst_fold_drawdown_pct']:.2f}%"
            f" | profitable folds {event['profitable_folds']}"
            f" | unique genomes {event['unique_genomes']}"
            f" | unique behaviours {event.get('unique_behaviors', 0)} ({event.get('behavior_diversity', 0.0):.0%})"
            f" | species {event['species_count']}", flush=True
        )
        if event.get("checkpoint"):
            print(f"  Checkpoint saved: {event['checkpoint']}", flush=True)
    elif phase == "validating":
        line = (f"  Validation: {event['completed']}/{event['total']} unique candidates"
                f" | best validation fitness {event['best_validation_fitness']:.3f}")
        print("\r" + line.ljust(110), end="", flush=True)
    elif phase == "selection_decision":
        if event["accepted"]:
            print("\nSelection gate: ACCEPTED — final diagnostic period will now be evaluated.", flush=True)
        else:
            print("\nSelection gate: REJECTED — final diagnostic period was not evaluated.", flush=True)
            for reason in event["reasons"]:
                print(f"  - {reason}", flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        from .data_downloader import main as download_main
        download_main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "generalize":
        from .generalization import main as generalize_main
        generalize_main(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(prog="omarbotai", description="Evolve original spot-trading logic from raw OHLCV data")
    parser.add_argument("--data", help="CSV with timestamp (optional), open, high, low, close, volume")
    parser.add_argument("--population", type=int, default=1000)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--training-folds", type=int, default=3,
                        help="Disjoint chronological windows used to score each genome during evolution")
    parser.add_argument("--min-validation-trades", type=int, default=8,
                        help="Minimum completed trades required in the validation segment")
    parser.add_argument("--min-profitable-folds", type=int, default=2,
                        help="Minimum profitable training windows required for candidate acceptance")
    parser.add_argument("--min-validation-return", type=float, default=0.0,
                        help="Minimum validation return percent; candidates must exceed this value")
    parser.add_argument("--max-validation-drawdown", type=float, default=20.0,
                        help="Maximum validation drawdown percent allowed for candidate acceptance")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cash", type=float, default=1000.0)
    parser.add_argument("--fee", type=float, default=.001)
    parser.add_argument("--slippage", type=float, default=.0005)
    parser.add_argument("--out", default="reports")
    parser.add_argument("--checkpoint", default="reports/evolution_checkpoint.json")
    parser.add_argument("--memory", default="reports/behavior_memory.json",
                        help="Base path for persistent memory; separate scoped files are created per dataset and cost model")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint using identical data and settings")
    parser.add_argument("--no-checkpoint", action="store_true", help="Disable generation checkpoints")
    parser.add_argument("--demo-data", action="store_true", help="Synthetic data smoke test only")
    args = parser.parse_args()

    if args.resume and args.no_checkpoint:
        parser.error("--resume cannot be combined with --no-checkpoint")
    bars = load_csv(args.data) if args.data else synthetic_bars() if args.demo_data else None
    if bars is None:
        parser.error("Provide --data path/to/ohlcv.csv or --demo-data for a synthetic smoke test")

    checkpoint_path = None if args.no_checkpoint else args.checkpoint
    print(f"Loaded {len(bars):,} candles | initial cash {args.cash:,.2f} USDT", flush=True)
    print("Chronological split: 70% training / 15% validation / 15% final diagnostic test", flush=True)
    print(f"Training fitness: {args.training_folds} disjoint chronological windows", flush=True)
    print("Execution model: close signal -> next open fill | stop-first intrabar policy", flush=True)
    started = time.monotonic()
    try:
        result = evolve(
            bars, args.population, args.generations, args.seed, args.cash, args.fee, args.slippage,
            checkpoint_path=checkpoint_path, resume=args.resume, progress_callback=_progress,
            training_folds=args.training_folds,
            min_validation_trades=args.min_validation_trades,
            min_profitable_folds=args.min_profitable_folds,
            min_validation_return_pct=args.min_validation_return,
            max_validation_drawdown_pct=args.max_validation_drawdown,
            behavior_memory_path=args.memory,
        )
    except KeyboardInterrupt:
        print("\nInterrupted. The last completed generation remains in the checkpoint.", file=sys.stderr, flush=True)
        raise SystemExit(130)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Evolution failed: {exc}\n")

    json_path, html_path = write_report(result, args.out)
    print("\nEvolution complete", flush=True)
    print(json.dumps({
        "selection": result["selection"],
        "winner_validation": result["winner"]["validation"],
        "winner_final_test": result["winner"]["test"],
        "training_summary": {
            "fold_count": result["winner"]["train"]["fold_count"],
            "profitable_folds": result["winner"]["train"]["profitable_folds"],
            "mean_return_pct": result["winner"]["train"]["total_return_pct"],
            "worst_fold_return_pct": result["winner"]["train"]["worst_fold_return_pct"],
        },
        "benchmarks": {
            "training_mean_buy_and_hold_return_pct": result["benchmarks"]["training"]["mean_return_pct"],
            "validation_buy_and_hold_return_pct": result["benchmarks"]["validation"]["total_return_pct"],
            "test_buy_and_hold_return_pct": (
                result["benchmarks"]["test"]["total_return_pct"]
                if "test" in result["benchmarks"] else None
            ),
        },
        "cli_module": __file__,
        "candidate_count": result["candidate_count"],
        "behavior_memory": {key: value for key, value in result.get("behavior_memory", {}).items() if key != "entries"},
        "bars": result["bars"],
        "elapsed": _elapsed(time.monotonic() - started),
        "json_report": str(json_path),
        "html_report": str(html_path),
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
