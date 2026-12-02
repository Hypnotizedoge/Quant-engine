"""CLI entry point for the Multi-Asset & Factor Tilt Quant Agent toolkit.

Examples:
  python run_research.py briefing --demo
  python run_research.py backtest --demo --rebalance monthly
  python run_research.py critic --demo --oos-start 2022-01-01
  python run_research.py briefing --refresh   # fetches live data using paid API keys in .env
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from typing import Dict

from backtest.critic import run_risk_critic
from backtest.engine import run_backtest
from backtest.portfolio import build_tilted_portfolio
from data.loader import load_market_and_macro_data, load_universe_config
from signals.library import compute_all_signals_at_date


def _print_table(title: str, rows: list[tuple[str, str]]) -> None:
    print(f"\n=== {title} ===")
    width = max((len(k) for k, _ in rows), default=12) + 2
    for k, v in rows:
        print(f"  {k:<{width}} {v}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Asset & Factor Tilt Quant Research CLI")
    parser.add_argument(
        "command",
        choices=["signals", "backtest", "critic", "briefing"],
        help="Workflow stage to execute",
    )
    parser.add_argument("--demo", action="store_true", help="Use deterministic offline multi-asset regime dataset")
    parser.add_argument("--refresh", action="store_true", help="Bypass CSV cache and fetch fresh API data")
    parser.add_argument("--start", default="2015-01-02", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=dt.date.today().isoformat(), help="End date YYYY-MM-DD")
    parser.add_argument("--rebalance", choices=["monthly", "weekly"], default="monthly")
    parser.add_argument("--tilt-strength", type=float, default=0.12, help="Max tilt per asset (e.g. 0.12 = +/-12%)")
    parser.add_argument("--oos-start", default="2022-01-01", help="Out-of-sample split date for critic")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Output machine-readable JSON")
    args = parser.parse_args()

    cfg = load_universe_config()
    dates, prices, macro, sources = load_market_and_macro_data(
        start=args.start,
        end=args.end,
        demo=args.demo,
        refresh=args.refresh,
    )
    latest_idx = len(dates) - 1
    latest_signals = compute_all_signals_at_date(dates, prices, macro, cfg, latest_idx)
    latest_weights = build_tilted_portfolio(latest_signals, cfg, tilt_strength=args.tilt_strength)

    if args.command == "signals":
        output = {"sources": sources, "signals": latest_signals, "target_weights": latest_weights}
        if args.as_json:
            print(json.dumps(output, indent=2))
            return
        _print_table("Macro Regime", [
            ("Date", str(latest_signals["date"])),
            ("Regime", str(latest_signals["regime"]["label"])),
            ("Risk Score", str(latest_signals["regime"]["risk_score"])),
            ("Inflation Pressure", str(latest_signals["regime"]["inflation_pressure"])),
            ("Diagnostics", json.dumps(latest_signals["regime"]["diagnostics"])),
        ])
        _print_table("Composite Asset Scores [-1 to +1]", [
            (k, f"{v:+.3f}") for k, v in sorted(latest_signals["composite_scores"].items(), key=lambda kv: -kv[1])
        ])
        _print_table("Equity Factor Relative Tilts", [
            (k, f"{v:+.3f}") for k, v in sorted(latest_signals["factor_tilts"].items(), key=lambda kv: -kv[1])
        ])
        _print_table("Regional Relative Tilts", [
            (k, f"{v:+.3f}") for k, v in sorted(latest_signals["regional_tilts"].items(), key=lambda kv: -kv[1])
        ])
        return

    bt = run_backtest(
        dates,
        prices,
        macro,
        cfg,
        rebalance_frequency=args.rebalance,
        tilt_strength=args.tilt_strength,
    )

    if args.command == "backtest":
        out = {k: v for k, v in bt.items() if k != "series"}
        if args.as_json:
            print(json.dumps(out, indent=2))
            return
        _print_table(f"Backtest ({bt['start_date']} to {bt['end_date']}, {bt['rebalance_frequency']})", [
            ("Strategy Metrics", json.dumps(bt["strategy_metrics"])),
            ("Benchmark Metrics", json.dumps(bt["benchmark_metrics"])),
        ])
        return

    critic = run_risk_critic(dates, prices, macro, cfg, oos_split_date=args.oos_start, base_result=bt)

    if args.command == "critic":
        if args.as_json:
            print(json.dumps(critic, indent=2))
            return
        _print_table("Devil's Advocate Risk Audit", [
            ("Verdict", str(critic["verdict"])),
            ("In-Sample", json.dumps(critic["in_sample"])),
            ("Out-of-Sample", json.dumps(critic["out_of_sample"])),
            ("Red Flags", "; ".join(critic["red_flags"]) if critic["red_flags"] else "None"),
        ])
        _print_table("Parameter Sensitivity", [
            (row["variant"], f"Sharpe={row['sharpe']}  CAGR={row['cagr_pct']}%  MaxDD={row['max_dd_pct']}%  IR={row['info_ratio']}")
            for row in critic["parameter_sensitivity"]
        ])
        return

    # Full briefing
    bench_w: Dict[str, float] = cfg["benchmark"]["weights"]
    tilt_rows = []
    for t in sorted(set(bench_w) | set(latest_weights), key=lambda k: -latest_weights.get(k, 0.0)):
        tw = latest_weights.get(t, 0.0)
        bw = bench_w.get(t, 0.0)
        diff = tw - bw
        tilt_rows.append((t, f"Target {tw*100:5.1f}%  |  Base {bw*100:5.1f}%  |  Tilt {diff*100:+5.1f}%"))

    briefing = {
        "as_of": latest_signals["date"],
        "data_mode": "synthetic_demo" if args.demo else "live_or_cached",
        "regime": latest_signals["regime"],
        "target_weights": latest_weights,
        "benchmark_weights": bench_w,
        "factor_tilts": latest_signals["factor_tilts"],
        "regional_tilts": latest_signals["regional_tilts"],
        "backtest_summary": {
            "strategy": bt["strategy_metrics"],
            "benchmark": bt["benchmark_metrics"],
        },
        "critic_verdict": critic["verdict"],
        "critic_red_flags": critic["red_flags"],
    }
    if args.as_json:
        print(json.dumps(briefing, indent=2))
        return

    _print_table(f"Weekly/Monthly Tilt Briefing (as of {briefing['as_of']})", [
        ("Macro Regime", f"{latest_signals['regime']['label']} (risk={latest_signals['regime']['risk_score']}, infl={latest_signals['regime']['inflation_pressure']})"),
        ("Macro Readings", json.dumps(latest_signals["regime"]["diagnostics"])),
        ("Critic Verdict", str(critic["verdict"])),
        ("Strategy vs Base", f"Sharpe {bt['strategy_metrics']['sharpe']} vs {bt['benchmark_metrics']['sharpe']} | CAGR {bt['strategy_metrics']['cagr_pct']}% vs {bt['benchmark_metrics']['cagr_pct']}% | MaxDD {bt['strategy_metrics']['max_drawdown_pct']}% vs {bt['benchmark_metrics']['max_drawdown_pct']}%"),
    ])
    _print_table("Recommended Asset Class & Tilt Allocations", tilt_rows)
    _print_table("Top Equity Factor & Regional Tilts", [
        ("Factors", ", ".join(f"{k}:{v:+.2f}" for k, v in sorted(latest_signals["factor_tilts"].items(), key=lambda kv: -kv[1]))),
        ("Regions", ", ".join(f"{k}:{v:+.2f}" for k, v in sorted(latest_signals["regional_tilts"].items(), key=lambda kv: -kv[1]))),
    ])


if __name__ == "__main__":
    main()
