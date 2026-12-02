"""Walk-forward multi-asset backtest engine with explicit no-lookahead execution lag."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from backtest.portfolio import build_tilted_portfolio
from signals.library import build_empirical_estimator, compute_all_signals_at_date


def _is_rebalance_day(dates: List[str], idx: int, frequency: str) -> bool:
    if idx == 0:
        return True
    if frequency == "weekly":
        # Rebalance every 5 trading days
        return (idx % 5) == 0
    # Default: monthly (first trading day of a new YYYY-MM)
    return dates[idx][:7] != dates[idx - 1][:7]


def compute_performance_metrics(
    daily_returns: List[float],
    benchmark_returns: Optional[List[float]] = None,
    annual_turnover: float = 0.0,
) -> Dict[str, float]:
    """Compute standard institutional tear-sheet metrics."""
    n = len(daily_returns)
    if n < 2:
        return {}

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in daily_returns:
        equity *= 1.0 + r
        if equity > peak:
            peak = equity
        dd = (equity / peak) - 1.0
        if dd < max_dd:
            max_dd = dd

    years = n / 252.0
    cagr = (equity ** (1.0 / years)) - 1.0 if years > 0 and equity > 0 else 0.0
    mean_r = sum(daily_returns) / n
    var_r = sum((r - mean_r) ** 2 for r in daily_returns) / max(1, n - 1)
    ann_vol = math.sqrt(var_r * 252.0)
    sharpe = (mean_r * 252.0) / ann_vol if ann_vol > 1e-9 else 0.0

    downside = [min(0.0, r) for r in daily_returns]
    down_var = sum(r * r for r in downside) / max(1, n - 1)
    down_vol = math.sqrt(down_var * 252.0)
    sortino = (mean_r * 252.0) / down_vol if down_vol > 1e-9 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < -1e-9 else 0.0

    # 95% Daily CVaR (Expected Shortfall — average of worst 5% daily returns)
    sorted_rets = sorted(daily_returns)
    tail_n = max(1, int(0.05 * n))
    cvar_95 = sum(sorted_rets[:tail_n]) / tail_n

    metrics = {
        "total_return_pct": round((equity - 1.0) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "cvar_95_pct": round(cvar_95 * 100.0, 2),
        "annual_turnover_pct": round(annual_turnover * 100.0, 1),
    }

    if benchmark_returns and len(benchmark_returns) == n:
        active = [r - b for r, b in zip(daily_returns, benchmark_returns)]
        mean_a = sum(active) / n
        var_a = sum((a - mean_a) ** 2 for a in active) / max(1, n - 1)
        te = math.sqrt(var_a * 252.0)
        ir = (mean_a * 252.0) / te if te > 1e-9 else 0.0

        # Upside & Downside Capture vs Benchmark (daily return capture)
        up_s = [r for r, b in zip(daily_returns, benchmark_returns) if b > 0]
        up_b = [b for b in benchmark_returns if b > 0]
        dn_s = [r for r, b in zip(daily_returns, benchmark_returns) if b < 0]
        dn_b = [b for b in benchmark_returns if b < 0]
        up_cap = (sum(up_s) / sum(up_b) * 100.0) if up_b and abs(sum(up_b)) > 1e-9 else 100.0
        dn_cap = (sum(dn_s) / sum(dn_b) * 100.0) if dn_b and abs(sum(dn_b)) > 1e-9 else 100.0

        # Benchmark MaxDD for drawdown reduction calculation
        b_eq, b_pk, b_mdd = 1.0, 1.0, 0.0
        for b in benchmark_returns:
            b_eq *= 1.0 + b
            b_pk = max(b_pk, b_eq)
            b_mdd = min(b_mdd, (b_eq / b_pk) - 1.0)

        metrics["upside_capture_pct"] = round(up_cap, 1)
        metrics["downside_capture_pct"] = round(dn_cap, 1)
        metrics["dd_reduction_pct"] = round((max_dd - b_mdd) * 100.0, 2)  # positive = smaller drawdown than bench
        metrics["active_cagr_diff_pct"] = round(mean_a * 252.0 * 100.0, 2)
        metrics["tracking_error_pct"] = round(te * 100.0, 2)
        metrics["information_ratio"] = round(ir, 3)

    return metrics


def run_backtest(
    dates: List[str],
    prices: Dict[str, Dict[str, float]],
    macro: Dict[str, Dict[str, float]],
    cfg: dict,
    rebalance_frequency: Optional[str] = None,
    tilt_strength: float = 0.12,
    trend_windows: Tuple[int, ...] = (63, 126, 252),
    cost_bps: Optional[float] = None,
    warmup_days: int = 255,
    active_filters: Tuple[str, ...] = ("macro", "vol_corr"),
    eval_start_date: Optional[str] = None,
    regime_shift_rebalance: bool = True,
    empirical_estimator: Optional[object] = None,
    signal_cache: Optional[Dict[Tuple[int, Tuple[int, ...]], dict]] = None,
) -> Dict[str, object]:
    """Run a strict no-lookahead backtest (defaulting to exact past 10 years when eval_start_date set).

    Execution convention:
      - Signals are computed at the close of day `t-1`.
      - Target weights take effect for day `t`'s return (1-day lag / shift(1)).
      - Rebalances on calendar cadence (monthly/weekly) OR mid-month when a structural
        macro/vol/correlation regime flip occurs (with a 10-trading-day cooldown).
      - One-way turnover is charged `cost_bps` on rebalance days.
    """
    freq = rebalance_frequency or cfg["tilt_constraints"].get("rebalance_frequency", "monthly")
    bps = float(cost_bps if cost_bps is not None else cfg["tilt_constraints"].get("transaction_cost_bps", 10.0))
    bench_weights: Dict[str, float] = dict(cfg["benchmark"]["weights"])

    # Resolve evaluation start index (ensuring at least warmup_days prior history)
    start_idx = warmup_days
    if eval_start_date:
        found = next((i for i, d in enumerate(dates) if d >= eval_start_date), warmup_days)
        start_idx = max(warmup_days, found)

    cur_weights: Dict[str, float] = dict(bench_weights)
    strat_returns: List[float] = []
    bench_returns: List[float] = []
    eval_dates: List[str] = []
    regime_labels: List[str] = []
    allocation_history: List[Dict[str, object]] = []
    total_turnover = 0.0
    rebalance_count = 0
    regime_shift_count = 0
    last_rebalance_idx = -999
    prev_regime_key: Optional[Tuple[str, bool, bool]] = None

    bond_tickers = {"IEF", "TLT", "LQD", "HYG"}
    real_tickers = {"GLD", "DBC"}
    cash_tickers = {"SHY", "CASH"}
    constraints = cfg["tilt_constraints"]
    horizon_days = int(constraints.get("empirical_horizon_days", 63))
    cooldown_days = int(constraints.get("regime_cooldown_days", 20))
    band = float(constraints.get("no_trade_band", 0.03))
    smooth_alpha = float(constraints.get("weight_smoothing_alpha", 0.65))
    tipp_delta = float(constraints.get("tipp_drawdown_floor", 0.12))
    tipp_mult = float(constraints.get("tipp_multiplier", 1.5))
    tipp_min_risky = float(constraints.get("tipp_min_risky", 0.20))

    empirical_est = empirical_estimator or build_empirical_estimator(dates, prices, macro, horizon_days=horizon_days)
    nav_history: List[float] = [1.0]

    for idx in range(start_idx, len(dates)):
        d_prev = dates[idx - 1]
        d_now = dates[idx]

        # Rebalance decision uses strictly data up to d_prev (idx - 1)
        tc_drag = 0.0
        cal_rebal = _is_rebalance_day(dates, idx, freq) or idx == start_idx

        # Check for structural regime shift mid-month (with configurable cooldown, default 20d)
        should_check_regime = (
            regime_shift_rebalance
            and (not cal_rebal)
            and ((idx - last_rebalance_idx) >= cooldown_days)
            and ((idx % 5) == 0)
        )
        triggered_by_regime = False
        snap = None

        if cal_rebal or should_check_regime:
            cache_key = (idx - 1, trend_windows)
            if signal_cache is not None and cache_key in signal_cache:
                snap = signal_cache[cache_key]
            else:
                snap = compute_all_signals_at_date(
                    dates, prices, macro, cfg, idx - 1,
                    trend_windows=trend_windows,
                    empirical_estimator=empirical_est,
                    include_diagnostics=False,
                )
                if signal_cache is not None:
                    signal_cache[cache_key] = snap
            vc = snap["filters"]["vol_corr"]
            reg_key = (
                str(snap["regime"]["label"]),
                bool(snap["regime"].get("rate_shock_score", 0.0) > 0.0),
                bool(vc.get("vol_ratio_21_126", 1.0) > 1.45),
            )
            if should_check_regime and prev_regime_key is not None and reg_key != prev_regime_key:
                triggered_by_regime = True
            current_regime = reg_key[0]
        else:
            current_regime = regime_labels[-1] if regime_labels else "Neutral / Mixed"

        if (cal_rebal or triggered_by_regime) and snap is not None:
            raw_target = build_tilted_portfolio(
                snap,
                cfg,
                tilt_strength=tilt_strength,
                active_filters=active_filters,
            )

            # Rolling 252-day High-Water Mark TIPP Drawdown Governor (Estep & Kritzman 1988)
            if tipp_delta > 0.0 and len(nav_history) > 1:
                cur_nav = nav_history[-1]
                hwm_252 = max(nav_history[-252:])
                dd_from_hwm = max(0.0, 1.0 - (cur_nav / hwm_252))
                cushion = max(0.0, tipp_delta - dd_from_hwm)
                risky_mult = min(1.0, max(tipp_min_risky, (tipp_mult * cushion) / tipp_delta))
                if risky_mult < 0.999:
                    cash_key = "SHY" if "SHY" in snap.get("available_tickers", []) else "CASH"
                    adjusted: Dict[str, float] = {}
                    freed_tipp = 0.0
                    for k, v in raw_target.items():
                        if k in ("SHY", "CASH"):
                            adjusted[k] = adjusted.get(k, 0.0) + v
                        else:
                            nv = v * risky_mult
                            adjusted[k] = nv
                            freed_tipp += (v - nv)
                    adjusted[cash_key] = adjusted.get(cash_key, 0.0) + freed_tipp
                    raw_target = adjusted

            # Partial weight smoothing to reduce whipsaw & turnover (after initial warmup rebalance)
            if idx > start_idx and smooth_alpha < 1.0:
                all_k = set(cur_weights) | set(raw_target)
                new_weights = {
                    k: smooth_alpha * raw_target.get(k, 0.0) + (1.0 - smooth_alpha) * cur_weights.get(k, 0.0)
                    for k in all_k
                }
                w_sum = sum(new_weights.values()) or 1.0
                new_weights = {k: v / w_sum for k, v in new_weights.items() if (v / w_sum) >= 0.005}
                w_sum2 = sum(new_weights.values()) or 1.0
                new_weights = {k: round(v / w_sum2, 4) for k, v in new_weights.items()}
            else:
                new_weights = raw_target

            all_keys = set(cur_weights) | set(new_weights)
            max_diff = max((abs(new_weights.get(k, 0.0) - cur_weights.get(k, 0.0)) for k in all_keys), default=0.0)
            if idx == start_idx or max_diff >= band:
                one_way_to = 0.5 * sum(abs(new_weights.get(k, 0.0) - cur_weights.get(k, 0.0)) for k in all_keys)
                tc_drag = one_way_to * (bps / 10000.0)
                total_turnover += one_way_to
                cur_weights = new_weights
                rebalance_count += 1
                last_rebalance_idx = idx
                if triggered_by_regime:
                    regime_shift_count += 1
            prev_regime_key = (
                str(snap["regime"]["label"]),
                bool(snap["regime"].get("rate_shock_score", 0.0) > 0.0),
                bool(snap["filters"]["vol_corr"].get("vol_ratio_21_126", 1.0) > 1.45),
            )

        # Apply weights to return from d_prev -> d_now (CASH = 0% return pre-SHY launch)
        s_ret = 0.0
        for ticker, w in cur_weights.items():
            if ticker == "CASH":
                continue
            p0 = prices.get(ticker, {}).get(d_prev)
            p1 = prices.get(ticker, {}).get(d_now)
            if p0 and p1 and p0 > 0:
                s_ret += w * ((p1 / p0) - 1.0)
        s_ret -= tc_drag

        # Point-in-time investable benchmark return (re-normalized across live tickers)
        b_ret = 0.0
        b_w_live = 0.0
        for ticker, w in bench_weights.items():
            p0 = prices.get(ticker, {}).get(d_prev)
            p1 = prices.get(ticker, {}).get(d_now)
            if p0 and p1 and p0 > 0:
                b_ret += w * ((p1 / p0) - 1.0)
                b_w_live += w
        if b_w_live > 1e-9:
            b_ret /= b_w_live

        strat_returns.append(s_ret)
        bench_returns.append(b_ret)
        eval_dates.append(d_now)
        regime_labels.append(current_regime)
        nav_history.append(nav_history[-1] * (1.0 + s_ret))

        # Record monthly / rebalance snapshot of top-level asset-class buckets for historical chart
        if cal_rebal or triggered_by_regime or idx == len(dates) - 1:
            b_w = sum(w for t, w in cur_weights.items() if t in bond_tickers)
            r_w = sum(w for t, w in cur_weights.items() if t in real_tickers)
            c_w = sum(w for t, w in cur_weights.items() if t in cash_tickers)
            e_w = max(0.0, 1.0 - b_w - r_w - c_w)
            allocation_history.append({
                "date": d_now,
                "equities": round(e_w * 100.0, 1),
                "bonds": round(b_w * 100.0, 1),
                "real_assets": round(r_w * 100.0, 1),
                "cash": round(c_w * 100.0, 1),
                "regime": current_regime,
            })

    years = max(1e-6, len(strat_returns) / 252.0)
    ann_turnover = total_turnover / years

    return {
        "start_date": eval_dates[0] if eval_dates else None,
        "end_date": eval_dates[-1] if eval_dates else None,
        "rebalance_frequency": freq,
        "rebalance_count": rebalance_count,
        "regime_shift_rebalances": regime_shift_count,
        "cost_bps": bps,
        "strategy_metrics": compute_performance_metrics(strat_returns, bench_returns, annual_turnover=ann_turnover),
        "benchmark_metrics": compute_performance_metrics(bench_returns),
        "series": {
            "dates": eval_dates,
            "strategy_returns": strat_returns,
            "benchmark_returns": bench_returns,
            "regimes": regime_labels,
            "allocation_history": allocation_history,
        },
        "final_weights": cur_weights,
    }
