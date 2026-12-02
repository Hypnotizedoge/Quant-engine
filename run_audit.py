"""Run institutional Data Integrity, Lookahead-Bias, and 4-Filter Backtest Audits."""

from __future__ import annotations

import datetime as dt
import json

from backtest.audit import compute_deflated_sharpe, run_data_integrity_audit, run_lookahead_audit
from backtest.engine import compute_performance_metrics, run_backtest
from data.loader import load_market_and_macro_data, load_universe_config
from signals.library import build_empirical_estimator


def main() -> None:
    cfg = load_universe_config()
    dates, prices, macro, _ = load_market_and_macro_data(
        start="2000-01-03",
        end=dt.date.today().isoformat(),
        demo=False,
    )

    data_audit = run_data_integrity_audit(cfg, dates)
    lookahead_audit = run_lookahead_audit(dates, prices, macro, cfg)

    print("=== 1. DATA INTEGRITY & ANTI-HALLUCINATION AUDIT ===")
    print(f"  Status:   {data_audit['status']} ({data_audit['etf_count']} ETFs, {data_audit['macro_count']} FRED series, {data_audit['calendar_days']} trading days)")
    print(f"  Issues:   {data_audit['issues'] or 'None'}")
    print(f"  Warnings: {data_audit['warnings'] or 'None'}")

    print("\n=== 2. MATHEMATICAL LOOKAHEAD-BIAS AUDIT ===")
    print(f"  Status:          {lookahead_audit['status']}")
    print(f"  Max Weight Diff: {lookahead_audit['max_weight_diff']}")
    print(f"  Execution Lag:   {lookahead_audit['execution_lag']}")
    print(f"  FRED Lags (d):   {json.dumps(lookahead_audit['fred_lags_enforced'])}")

    configs = [
        ("Macro / FRED", ("macro",)),
        ("Vol & Corr", ("vol_corr",)),
        ("Stage 1 Core", ("macro", "vol_corr")),
        ("Stage 1 + Sector", ("macro", "vol_corr", "sector")),
        ("Stage 1 + Style", ("macro", "vol_corr", "style")),
    ]

    est = build_empirical_estimator(dates, prices, macro)
    sig_cache: dict = {}

    print("\n=== 3. SEPARATE FILTER BACKTESTS (2001–2026, Monthly + Regime-Shift, 10 bps) ===")
    header = f"  {'Filter':<18} {'CAGR':>7} {'Sharpe':>7} {'MaxDD':>8} {'TO':>7} | {'OOS Sh':>7} {'OOS DD':>8} {'OOS IR':>7} | {'DSR':>6} {'t-stat':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    # Print 60/40 benchmark row first
    base_bt = run_backtest(
        dates, prices, macro, cfg,
        active_filters=("macro", "vol_corr"),
        eval_start_date="2001-01-02",
        empirical_estimator=est,
        signal_cache=sig_cache,
    )
    bm = base_bt["benchmark_metrics"]
    bm_oos_r = [r for d, r in zip(base_bt["series"]["dates"], base_bt["series"]["benchmark_returns"]) if d >= "2022-01-01"]
    bm_oos = compute_performance_metrics(bm_oos_r)
    bm_dsr = compute_deflated_sharpe(base_bt["series"]["benchmark_returns"], n_trials=1)
    print(
        f"  {'60/40 Benchmark':<18} {bm['cagr_pct']:>6.2f}% {bm['sharpe']:>7.3f} {bm['max_drawdown_pct']:>7.2f}% {'0.0%':>7} | "
        f"{bm_oos['sharpe']:>7.3f} {bm_oos['max_drawdown_pct']:>7.2f}% {'0.000':>7} | {bm_dsr['dsr_pct']:>5.1f}% {bm_dsr['sharpe_t_stat']:>6.2f}"
    )

    for name, flt in configs:
        bt = base_bt if flt == ("macro", "vol_corr") else run_backtest(
            dates, prices, macro, cfg,
            active_filters=flt,
            eval_start_date="2001-01-02",
            empirical_estimator=est,
            signal_cache=sig_cache,
        )
        sm = bt["strategy_metrics"]
        oos_s = [r for d, r in zip(bt["series"]["dates"], bt["series"]["strategy_returns"]) if d >= "2022-01-01"]
        oos_b = [r for d, r in zip(bt["series"]["dates"], bt["series"]["benchmark_returns"]) if d >= "2022-01-01"]
        oos = compute_performance_metrics(oos_s, oos_b)
        dsr = compute_deflated_sharpe(bt["series"]["strategy_returns"], n_trials=10)
        print(
            f"  {name:<18} {sm['cagr_pct']:>6.2f}% {sm['sharpe']:>7.3f} {sm['max_drawdown_pct']:>7.2f}% {sm['annual_turnover_pct']:>6.1f}% | "
            f"{oos['sharpe']:>7.3f} {oos['max_drawdown_pct']:>7.2f}% {oos['information_ratio']:>7.3f} | {dsr['dsr_pct']:>5.1f}% {dsr['sharpe_t_stat']:>6.2f}"
        )


if __name__ == "__main__":
    main()
