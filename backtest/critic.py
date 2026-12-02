"""Devil's Advocate / Risk Critic module.

Automatically stress-tests a tilt strategy for:
  1. In-sample vs. out-of-sample Sharpe degradation
  2. Regime-by-regime performance attribution
  3. Parameter sensitivity (trend lookbacks & tilt strength)
  4. Turnover & concentration red flags
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from backtest.engine import compute_performance_metrics, run_backtest


def run_risk_critic(
    dates: List[str],
    prices: Dict[str, Dict[str, float]],
    macro: Dict[str, Dict[str, float]],
    cfg: dict,
    oos_split_date: str = "2022-01-01",
    base_result: dict | None = None,
    empirical_estimator: object | None = None,
    signal_cache: dict | None = None,
) -> Dict[str, object]:
    """Run adversarial robustness checks on the tilt strategy."""
    base = base_result or run_backtest(
        dates, prices, macro, cfg,
        empirical_estimator=empirical_estimator,
        signal_cache=signal_cache,
    )
    series = base["series"]
    eval_dates: List[str] = series["dates"]
    s_rets: List[float] = series["strategy_returns"]
    b_rets: List[float] = series["benchmark_returns"]
    regimes: List[str] = series["regimes"]

    # 1. In-Sample vs Out-of-Sample Split
    is_s, is_b, oos_s, oos_b = [], [], [], []
    for d, sr, br in zip(eval_dates, s_rets, b_rets):
        if d < oos_split_date:
            is_s.append(sr)
            is_b.append(br)
        else:
            oos_s.append(sr)
            oos_b.append(br)

    is_metrics = compute_performance_metrics(is_s, is_b)
    oos_metrics = compute_performance_metrics(oos_s, oos_b)

    # 2. Regime-by-Regime Attribution
    by_regime_s: Dict[str, List[float]] = defaultdict(list)
    by_regime_b: Dict[str, List[float]] = defaultdict(list)
    for reg, sr, br in zip(regimes, s_rets, b_rets):
        by_regime_s[reg].append(sr)
        by_regime_b[reg].append(br)

    regime_breakdown: Dict[str, dict] = {}
    for reg in sorted(by_regime_s):
        if len(by_regime_s[reg]) >= 20:
            regime_breakdown[reg] = {
                "days": len(by_regime_s[reg]),
                "strategy": compute_performance_metrics(by_regime_s[reg], by_regime_b[reg]),
                "benchmark": compute_performance_metrics(by_regime_b[reg]),
            }

    # 3. Parameter Sensitivity Sweep
    sensitivity = []
    variants = [
        ("short_trend_3m_6m", (42, 126), 0.12),
        ("base_trend_3m_6m_12m", (63, 126, 252), 0.12),
        ("slow_trend_6m_12m", (126, 252), 0.12),
        ("conservative_tilt_8pct", (63, 126, 252), 0.08),
        ("aggressive_tilt_15pct", (63, 126, 252), 0.15),
    ]
    for label, windows, strength in variants:
        if label == "base_trend_3m_6m_12m" and base_result is not None:
            res = base
        else:
            res = run_backtest(
                dates, prices, macro, cfg,
                tilt_strength=strength,
                trend_windows=windows,
                empirical_estimator=empirical_estimator,
                signal_cache=signal_cache,
            )
        sm = res["strategy_metrics"]
        sensitivity.append({
            "variant": label,
            "sharpe": sm.get("sharpe"),
            "cagr_pct": sm.get("cagr_pct"),
            "max_dd_pct": sm.get("max_drawdown_pct"),
            "info_ratio": sm.get("information_ratio"),
        })

    # 4. Automated Red-Flag Audit (aligned to Downside-Protection & Tilt Allocation mandate)
    flags: List[str] = []
    is_sortino = is_metrics.get("sortino", 0.0)
    oos_sortino = oos_metrics.get("sortino", 0.0)
    if is_sortino > 0 and oos_sortino < 0.45 * is_sortino:
        flags.append(
            f"OOS Sortino degradation: IS={is_sortino:.2f} vs OOS={oos_sortino:.2f} (>55% drop)."
        )
    if base["strategy_metrics"].get("annual_turnover_pct", 0.0) > 250.0:
        flags.append("High annual turnover (>250%): sensitive to slippage and tax drag.")
    if base["strategy_metrics"].get("downside_capture_pct", 100.0) > 85.0:
        flags.append(
            f"Weak downside protection: Downside Capture={base['strategy_metrics'].get('downside_capture_pct')}% (>85% target)."
        )
    if base["strategy_metrics"].get("dd_reduction_pct", 0.0) < 2.0:
        flags.append("Insufficient Max Drawdown reduction (<2.0% better than 60/40 benchmark).")

    sharpes = [v["sharpe"] for v in sensitivity if v["sharpe"] is not None]
    if sharpes and (max(sharpes) - min(sharpes)) > 0.35:
        flags.append(
            f"Parameter instability: Sharpe varies by {max(sharpes) - min(sharpes):.2f} across neighboring lookbacks/tilts."
        )

    verdict = "PASS_WITH_CAUTION" if flags else "PASS_ROBUST"
    if len(flags) >= 3:
        verdict = "FAIL_OVERFIT_OR_WEAK"

    return {
        "oos_split_date": oos_split_date,
        "verdict": verdict,
        "red_flags": flags,
        "in_sample": is_metrics,
        "out_of_sample": oos_metrics,
        "regime_breakdown": regime_breakdown,
        "parameter_sensitivity": sensitivity,
    }
