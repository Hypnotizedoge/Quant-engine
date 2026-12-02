"""Live Quant Signal & Multi-Filter Tilt Dashboard Server (zero external dependencies).

Run:
  python dashboard/server.py --port 8765
Open:
  http://localhost:8765
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backtest.audit import compute_deflated_sharpe, run_data_integrity_audit, run_lookahead_audit
from backtest.critic import run_risk_critic
from backtest.engine import compute_performance_metrics, run_backtest
from backtest.portfolio import build_tilted_portfolio, build_top_down_breakdown
from data.loader import load_market_and_macro_data, load_universe_config
from signals.library import (
    build_empirical_estimator,
    compute_all_signals_at_date,
    compute_cash_hurdle_excess,
    compute_macro_regime,
    downside_semi_volatility,
    kaufman_efficiency_ratio,
    realized_volatility,
    sector_pairwise_correlation_21d,
)

INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"
SNAPSHOT_CACHE_PATH = ROOT_DIR / "data" / "cache" / "dashboard_snapshot.json"
_LOCK = threading.Lock()
_CACHED_PAYLOAD: Dict[str, Any] | None = None


def _build_equity_and_dd(dates: List[str], strat_rets: List[float], bench_rets: List[float]) -> List[dict]:
    """Compute cumulative equity (base 100) and drawdown curves, downsampled to weekly points."""
    s_eq, b_eq = 100.0, 100.0
    s_peak, b_peak = 100.0, 100.0
    points: List[dict] = []
    n = len(dates)
    for i, (d, sr, br) in enumerate(zip(dates, strat_rets, bench_rets)):
        s_eq *= 1.0 + sr
        b_eq *= 1.0 + br
        s_peak = max(s_peak, s_eq)
        b_peak = max(b_peak, b_eq)
        if i % 5 == 0 or i == n - 1:
            points.append({
                "date": d,
                "strat": round(s_eq, 2),
                "bench": round(b_eq, 2),
                "strat_dd": round(((s_eq / s_peak) - 1.0) * 100.0, 2),
                "bench_dd": round(((b_eq / b_peak) - 1.0) * 100.0, 2),
            })
    return points


def build_dashboard_payload(refresh: bool = False) -> Dict[str, Any]:
    cfg = load_universe_config()
    today = dt.date.today().isoformat()
    dates, prices, macro, sources = load_market_and_macro_data(
        start="2000-01-03",
        end=today,
        demo=False,
        refresh=refresh,
    )
    latest_idx = len(dates) - 1
    horizon_days = int(cfg["tilt_constraints"].get("empirical_horizon_days", 63))
    shared_est = build_empirical_estimator(dates, prices, macro, horizon_days=horizon_days)
    sig_cache: Dict[tuple, dict] = {}
    latest_signals = compute_all_signals_at_date(
        dates, prices, macro, cfg, latest_idx, empirical_estimator=shared_est
    )
    sig_cache[(latest_idx, (63, 126, 252))] = latest_signals
    top_down = build_top_down_breakdown(latest_signals, cfg, tilt_strength=0.12)
    target_weights = top_down["final_weights"]
    bench_weights = cfg["benchmark"]["weights"]

    # Independent Specialist Models (Committee View: 3 Separate Radars + Combined Consensus)
    def _bucketize(w: Dict[str, float]) -> Dict[str, float]:
        eq_set = set(cfg["sleeves"]["regional_tilts"]) | set(cfg["sleeves"]["sectors"]) | set(cfg["sleeves"]["equity_factors"])
        bd_set = {"IEF", "TLT", "TIP", "HYG", "LQD"}
        ra_set = {"GLD", "DBC", "VNQ", "XLRE"}
        ca_set = {"SHY", "CASH"}
        eq_w = sum(v for k, v in w.items() if k in eq_set)
        bd_w = sum(v for k, v in w.items() if k in bd_set)
        ra_w = sum(v for k, v in w.items() if k in ra_set)
        ca_w = sum(v for k, v in w.items() if k in ca_set)
        # Ensure exact 100.0% sum (any unclassified sleeve routes to equities/bonds cleanly)
        tot = eq_w + bd_w + ra_w + ca_w
        if tot > 1e-9:
            eq_w, bd_w, ra_w, ca_w = eq_w / tot, bd_w / tot, ra_w / tot, ca_w / tot
        return {
            "Equities": round(eq_w * 100.0, 1),
            "Sovereign Bonds": round(bd_w * 100.0, 1),
            "Real Assets (Gold/Comm)": round(ra_w * 100.0, 1),
            "Defensive Cash (SHY)": round(ca_w * 100.0, 1),
        }

    w_vol_only = build_tilted_portfolio(latest_signals, cfg, tilt_strength=0.12, active_filters=("vol_corr",))
    w_macro_only = build_tilted_portfolio(latest_signals, cfg, tilt_strength=0.12, active_filters=("macro_kernel_only",))
    w_trend_only = build_tilted_portfolio(latest_signals, cfg, tilt_strength=0.12, active_filters=("trend_only",))

    # Equal-weight 1/3 average of the 3 pure, unmixed specialist models
    b_m1, b_m2, b_m3 = _bucketize(w_vol_only), _bucketize(w_macro_only), _bucketize(w_trend_only)
    avg3_buckets = {
        k: round((b_m1[k] + b_m2[k] + b_m3[k]) / 3.0, 1)
        for k in ("Equities", "Sovereign Bonds", "Real Assets (Gold/Comm)", "Defensive Cash (SHY)")
    }

    standalone_models = [
        {
            "id": "vol_only",
            "name": "Model 1 · 100% Pure Downside Vol Overlay",
            "role": "Asset-specific 63d bad-vol + daily HF-FCI & Rate Shock (0% trend, 0% macro kernel)",
            "buckets": b_m1,
            "top_tickers": {k: round(v * 100.0, 1) for k, v in sorted(w_vol_only.items(), key=lambda kv: -kv[1]) if v > 0.01},
        },
        {
            "id": "macro_only",
            "name": "Model 2 · 100% Pure Macro Kernel (0% Trend)",
            "role": "Historical 4D macro-regime analogs (NW Kernel Sortino only — ignores price trend)",
            "buckets": b_m2,
            "top_tickers": {k: round(v * 100.0, 1) for k, v in sorted(w_macro_only.items(), key=lambda kv: -kv[1]) if v > 0.01},
        },
        {
            "id": "trend_only",
            "name": "Model 3 · 100% Pure Price Trend (0% Macro)",
            "role": "Live 63/126/252d vol-adjusted trend + Cash-Hurdle vs SHY (ignores macro history)",
            "buckets": b_m3,
            "top_tickers": {k: round(v * 100.0, 1) for k, v in sorted(w_trend_only.items(), key=lambda kv: -kv[1]) if v > 0.01},
        },
        {
            "id": "avg3",
            "name": "Equal-Weight Average of 3 Models (⅓ + ⅓ + ⅓)",
            "role": "Simple arithmetic mean of Models 1, 2, and 3",
            "buckets": avg3_buckets,
            "top_tickers": {"Blend": 100.0},
        },
        {
            "id": "combined",
            "name": "Systematic Cascade Consensus (Macro × Downside Vol)",
            "role": "Multiplicative cascade: Macro tilt + Cash-Hurdle → scaled by Downside Vol",
            "buckets": top_down["stage1_macro_buckets"],
            "top_tickers": {k: round(v * 100.0, 1) for k, v in sorted(target_weights.items(), key=lambda kv: -kv[1]) if v > 0.01},
        },
    ]

    # Run institutional audits (across full 2000–2026 history)
    data_audit = run_data_integrity_audit(cfg, dates)
    lookahead_audit = run_lookahead_audit(dates, prices, macro, cfg)

    # Full 25+ year evaluation window (2001-01-02 to present, using 2000 for 1Y lookback warmup)
    eval_start = "2001-01-02"

    # Combined Stage 1 Core Macro + Vol/Corr + TIPP (pure asset-class model; Sector & Style are mutually exclusive studies)
    bt = run_backtest(
        dates, prices, macro, cfg,
        rebalance_frequency="monthly",
        tilt_strength=0.12,
        active_filters=("macro", "vol_corr"),
        eval_start_date=eval_start,
        regime_shift_rebalance=True,
        empirical_estimator=shared_est,
        signal_cache=sig_cache,
    )
    critic = run_risk_critic(
        dates, prices, macro, cfg,
        oos_split_date="2022-01-01",
        base_result=bt,
        empirical_estimator=shared_est,
        signal_cache=sig_cache,
    )
    dsr_full = compute_deflated_sharpe(bt["series"]["strategy_returns"], n_trials=10)

    # Mutually exclusive filter comparison (full 25Y eval_start sharing signal_cache so dashboard matches run_audit.py)
    filter_comparison = []
    for label, flt in [
        ("Macro / FRED", ("macro",)),
        ("Vol & Corr", ("vol_corr",)),
        ("Stage 1 Core (Macro + Vol/Corr)", ("macro", "vol_corr")),
        ("Stage 1 + 100% Sector Equity", ("macro", "vol_corr", "sector")),
        ("Stage 1 + 100% Style Equity", ("macro", "vol_corr", "style")),
    ]:
        f_bt = bt if label == "Stage 1 Core (Macro + Vol/Corr)" else run_backtest(
            dates, prices, macro, cfg,
            active_filters=flt,
            eval_start_date=eval_start,
            regime_shift_rebalance=True,
            empirical_estimator=shared_est,
            signal_cache=sig_cache,
        )
        sm = f_bt["strategy_metrics"]
        oos_s = [r for d, r in zip(f_bt["series"]["dates"], f_bt["series"]["strategy_returns"]) if d >= "2022-01-01"]
        oos_b = [r for d, r in zip(f_bt["series"]["dates"], f_bt["series"]["benchmark_returns"]) if d >= "2022-01-01"]
        oos = compute_performance_metrics(oos_s, oos_b)
        dsr = compute_deflated_sharpe(f_bt["series"]["strategy_returns"], n_trials=10)
        filter_comparison.append({
            "name": label,
            "cagr_pct": sm["cagr_pct"],
            "sharpe": sm["sharpe"],
            "max_dd_pct": sm["max_drawdown_pct"],
            "turnover_pct": sm["annual_turnover_pct"],
            "oos_sharpe": oos["sharpe"],
            "oos_dd_pct": oos["max_drawdown_pct"],
            "oos_ir": oos["information_ratio"],
            "dsr_pct": dsr["dsr_pct"],
            "t_stat": dsr["sharpe_t_stat"],
        })

    # Ticker metadata map
    ticker_names: Dict[str, str] = {}
    for sleeve in cfg["sleeves"].values():
        for t, desc in sleeve.items():
            ticker_names[t] = desc

    # Allocation rows
    alloc_rows = []
    all_alloc_tickers = sorted(
        set(bench_weights) | set(target_weights),
        key=lambda k: -target_weights.get(k, 0.0),
    )
    for t in all_alloc_tickers:
        tw = target_weights.get(t, 0.0)
        bw = bench_weights.get(t, 0.0)
        alloc_rows.append({
            "ticker": t,
            "name": ticker_names.get(t, t),
            "target_pct": round(tw * 100.0, 2),
            "base_pct": round(bw * 100.0, 2),
            "tilt_pct": round((tw - bw) * 100.0, 2),
            "composite": latest_signals["composite_scores"].get(t, 0.0),
            "vol_pct": round(latest_signals["realized_vol_63d"].get(t, 0.0) * 100.0, 1),
        })

    hurdle_rows = []
    for t, ex in sorted(latest_signals["cash_hurdle_excess"].items(), key=lambda kv: -kv[1]):
        if t == "SHY":
            continue
        hurdle_rows.append({
            "ticker": t,
            "name": ticker_names.get(t, t),
            "excess_pct": round(ex * 100.0, 2),
            "status": "PASS" if ex > 0.0 else "FAIL",
        })

    series = bt["series"]
    curve_points = _build_equity_and_dd(
        series["dates"],
        series["strategy_returns"],
        series["benchmark_returns"],
    )

    # Annotate Step 3 Equity Curve with 5-Red-Flag severity bands (5/5 Red, 4/5 Amber, 3/5 Yellow)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    spy_ser_rf = prices.get("SPY", {})
    shy_ser_rf = prices.get("SHY", {})
    vix_ser_rf = macro.get("VIXCLS", {})

    def _eval_5_flags(idx_f: int) -> tuple[int, List[str]]:
        if idx_f < 255:
            return 0, []
        d_f = dates[idx_f]
        p_f = spy_ser_rf.get(d_f)
        if p_f is None:
            return 0, []
        reg_f = compute_macro_regime(macro, dates, idx_f, prices=prices)
        v21 = downside_semi_volatility(spy_ser_rf, dates, idx_f, lookback=21)
        v126 = downside_semi_volatility(spy_ser_rf, dates, idx_f, lookback=126)
        rv21 = realized_volatility(spy_ser_rf, dates, idx_f, lookback=21)
        v_now = vix_ser_rf.get(d_f)
        vr = (v21 / v126) if (v21 and v126 and v126 > 1e-6) else 1.0
        hf = float(reg_f["hf_fci_stress"])
        rs = float(reg_f["rate_shock_score"])
        infl = float(reg_f["inflation_pressure"])
        hyg_ief = reg_f["diagnostics"].get("HYG_IEF_63D_PCT")
        cred_h = max(-1.0, min(1.0, hyg_ief / 4.0)) if hyg_ief is not None else 0.0
        dq = (max(-1.0, min(1.0, -hf)) + max(-1.0, min(1.0, -0.5 * (infl + rs))) + cred_h) / 3.0
        w200 = [spy_ser_rf.get(dates[j]) for j in range(idx_f - 199, idx_f + 1)]
        w200_v = [v for v in w200 if v is not None]
        ma200 = (sum(w200_v) / len(w200_v)) if len(w200_v) >= 150 else p_f
        vrp = ((v_now ** 2) - ((rv21 * 100.0) ** 2)) if (v_now is not None and rv21 is not None) else 0.0
        ch = compute_cash_hurdle_excess(spy_ser_rf, shy_ser_rf, dates, idx_f, windows=(63, 126, 252))
        active: List[str] = []
        if vr >= 1.35:
            active.append("Vol Spike")
        if hf >= 0.35:
            active.append("HF-FCI")
        if rs >= 0.50:
            active.append("Rate Shock")
        if (vrp < 0.0) and (p_f < ma200) and (dq <= -0.20):
            active.append("Breakdown/Inv-VRP")
        if (ch is not None) and (ch <= 0.0):
            active.append("Cash Fail")
        return len(active), active

    for pt in curve_points:
        i_end = date_to_idx.get(pt["date"])
        if i_end is None:
            pt["flags"] = 0
            pt["flag_names"] = []
            continue
        # Peak flag severity across the 5-day bucket so brief 5/5 spikes aren't missed
        best_n, best_lbls = 0, []
        for j in range(max(255, i_end - 4), i_end + 1):
            nf, lbls = _eval_5_flags(j)
            if nf >= best_n:
                best_n, best_lbls = nf, lbls
        pt["flags"] = best_n
        pt["flag_names"] = best_lbls

    # Historical regime episodes across 2001–2026 (Dot-Com, GFC, Euro Crisis, COVID, Inflation Shock)
    episode_defs = [
        ("2001–2002 Dot-Com Bear Market", "2001-01-02", "2002-12-31"),
        ("2008–2009 Global Financial Crisis", "2008-01-01", "2009-03-31"),
        ("2011 Euro Debt & US Downgrade", "2011-05-01", "2011-10-31"),
        ("2018 Q4 Fed Tightening", "2018-09-20", "2018-12-31"),
        ("2020 COVID Crash & Rebound", "2020-02-01", "2020-06-30"),
        ("2022 Inflation & Rate Shock", "2022-01-01", "2022-12-31"),
        ("2023–2026 Higher-for-Longer", "2023-01-01", dates[-1]),
    ]
    episodes = []
    for ep_name, ep_s, ep_e in episode_defs:
        sr_ep = [r for d, r in zip(series["dates"], series["strategy_returns"]) if ep_s <= d <= ep_e]
        br_ep = [r for d, r in zip(series["dates"], series["benchmark_returns"]) if ep_s <= d <= ep_e]
        if len(sr_ep) >= 10:
            sm_ep = compute_performance_metrics(sr_ep, br_ep)
            bm_ep = compute_performance_metrics(br_ep)
            episodes.append({
                "name": ep_name,
                "window": f"{ep_s[:7]} → {ep_e[:7]}",
                "strat_ret_pct": sm_ep["total_return_pct"],
                "bench_ret_pct": bm_ep["total_return_pct"],
                "strat_dd_pct": sm_ep["max_drawdown_pct"],
                "bench_dd_pct": bm_ep["max_drawdown_pct"],
                "strat_sharpe": sm_ep["sharpe"],
                "bench_sharpe": bm_ep["sharpe"],
            })

    regime_table = []
    for reg_name, payload in critic["regime_breakdown"].items():
        regime_table.append({
            "regime": reg_name,
            "days": payload["days"],
            "strat_cagr": payload["strategy"]["cagr_pct"],
            "bench_cagr": payload["benchmark"]["cagr_pct"],
            "strat_sharpe": payload["strategy"]["sharpe"],
            "bench_sharpe": payload["benchmark"]["sharpe"],
            "strat_dd": payload["strategy"]["max_drawdown_pct"],
            "bench_dd": payload["benchmark"]["max_drawdown_pct"],
        })

    # Stage 2 Historical Recommendations (By Region / By Style / By Sector — each 100% of Equities)
    reg_tickers = list(cfg["sleeves"]["regional_tilts"].keys())
    sty_tickers = list(cfg["sleeves"]["equity_factors"].keys())
    sec_tickers = list(cfg["sleeves"]["sectors"].keys())

    def _norm_s2(w: Dict[str, float], tickers: List[str]) -> Dict[str, float]:
        sub = {t: w.get(t, 0.0) for t in tickers if w.get(t, 0.0) > 0.001}
        tot = sum(sub.values())
        if tot <= 1e-6:
            return {"CASH": 100.0}
        return {t: round((v / tot) * 100.0, 1) for t, v in sorted(sub.items(), key=lambda kv: -kv[1])}

    def _standalone_sleeve_weights(sig_snap: dict, filter_key: str, region_key: str | None = None) -> Dict[str, float]:
        """Standalone 100% inverse-downside-vol weights for passing Style/Sector ETFs.

        When region_key is provided ('us', 'ca', 'au', 'intl'), ranks strictly inside
        that region's independent group. Returns 100% CASH only when no ETF in that
        regional group beats the Cash Hurdle.
        """
        available = set(sig_snap.get("available_tickers") or [])
        filt = sig_snap.get("filters", {}).get(filter_key, {})
        if region_key is not None and "by_region" in filt:
            raw_picks = filt["by_region"].get(region_key, {}).get("top_picks", [])
        else:
            raw_picks = filt.get("top_picks", [])
        picks = [t for t in raw_picks if t in available]
        if not picks:
            return {"CASH": 100.0}
        vols = sig_snap.get("realized_vol_63d", {})
        emp_stats = sig_snap.get("empirical_macro_stats", {})
        inv_r = {}
        for t in picks:
            emp_dn = float(emp_stats.get(t, {}).get("downside_vol_ann_pct", 0.0)) / 100.0
            risk = emp_dn if emp_dn > 0.02 else float(vols.get(t, 0.15))
            inv_r[t] = 1.0 / max(0.05, risk)
        tot = sum(inv_r.values())
        if tot <= 1e-9:
            return {"CASH": 100.0}
        return {t: round((v / tot) * 100.0, 1) for t, v in sorted(inv_r.items(), key=lambda kv: -kv[1])}

    style_reg_keys = list((cfg.get("style_groups") or {"us": sty_tickers}).keys())
    sector_reg_keys = list((cfg.get("sector_groups") or {"us": sec_tickers}).keys())

    stage2_history = []
    unsmoothed_alloc_history = []
    bt_alloc_hist = series.get("allocation_history", [])
    bt_ptr = 0
    model_histories = {"vol_only": [], "macro_only": [], "trend_only": []}
    s2_indices = [i for i in range(255, len(dates), 42) if dates[i] >= eval_start]
    if not s2_indices or s2_indices[-1] != latest_idx:
        s2_indices.append(latest_idx)
    for i_s2 in s2_indices:
        ck = (i_s2, (63, 126, 252))
        sig_i = sig_cache.get(ck)
        if sig_i is None:
            sig_i = compute_all_signals_at_date(
                dates, prices, macro, cfg, i_s2,
                empirical_estimator=shared_est,
                include_diagnostics=False,
            )
            sig_cache[ck] = sig_i
        w_r = build_tilted_portfolio(sig_i, cfg, active_filters=("macro", "vol_corr"), tilt_strength=0.12)
        sty_by_reg = {rk: _standalone_sleeve_weights(sig_i, "style", rk) for rk in style_reg_keys}
        sec_by_reg = {rk: _standalone_sleeve_weights(sig_i, "sector", rk) for rk in sector_reg_keys}
        stage2_history.append({
            "date": dates[i_s2][:7],
            "regime": sig_i["regime"]["label"],
            "region": _norm_s2(w_r, reg_tickers),
            "style": sty_by_reg.get("us", {"CASH": 100.0}),
            "sector": sec_by_reg.get("us", {"CASH": 100.0}),
            "style_by_region": sty_by_reg,
            "sector_by_region": sec_by_reg,
        })

        # Unsmoothed Stage 1 target paired with nearest smoothed/executed backtest allocation
        bk_u = _bucketize(w_r)
        cur_dt = dates[i_s2]
        while bt_ptr + 1 < len(bt_alloc_hist) and bt_alloc_hist[bt_ptr + 1]["date"] <= cur_dt:
            bt_ptr += 1
        sm_pt = bt_alloc_hist[bt_ptr] if bt_alloc_hist else {}
        unsmoothed_alloc_history.append({
            "date": cur_dt,
            "regime": sig_i["regime"]["label"],
            "equities": bk_u["Equities"],
            "bonds": bk_u["Sovereign Bonds"],
            "real_assets": bk_u["Real Assets (Gold/Comm)"],
            "cash": bk_u["Defensive Cash (SHY)"],
            "sm_equities": round(float(sm_pt.get("equities", bk_u["Equities"])), 1),
            "sm_bonds": round(float(sm_pt.get("bonds", bk_u["Sovereign Bonds"])), 1),
            "sm_real_assets": round(float(sm_pt.get("real_assets", bk_u["Real Assets (Gold/Comm)"])), 1),
            "sm_cash": round(float(sm_pt.get("cash", bk_u["Defensive Cash (SHY)"])), 1),
        })

        # Compute standalone 3-model Stage 1 histories on the same bi-monthly grid (100% pure unmixed lenses)
        w_v_i = build_tilted_portfolio(sig_i, cfg, active_filters=("vol_corr",), tilt_strength=0.12)
        w_m_i = build_tilted_portfolio(sig_i, cfg, active_filters=("macro_kernel_only",), tilt_strength=0.12)
        w_t_i = build_tilted_portfolio(sig_i, cfg, active_filters=("trend_only",), tilt_strength=0.12)

        for mkey, wm in (("vol_only", w_v_i), ("macro_only", w_m_i), ("trend_only", w_t_i)):
            bk = _bucketize(wm)
            model_histories[mkey].append({
                "date": dates[i_s2][:7],
                "regime": sig_i["regime"]["label"],
                "equities": bk["Equities"],
                "bonds": bk["Sovereign Bonds"],
                "real_assets": bk["Real Assets (Gold/Comm)"],
                "cash": bk["Defensive Cash (SHY)"],
            })

    # Build multi-window historical context (All/25Y, 10Y, 5Y, 3Y) for every Step 2 signal
    start_eval_idx = next((i for i, d in enumerate(dates) if d >= eval_start), 255)
    c_10y = max(start_eval_idx, latest_idx - 2520)
    ctx_indices = sorted(set(
        list(range(start_eval_idx, c_10y, 21))
        + list(range(c_10y, latest_idx + 1, 10))
        + [latest_idx]
    ))

    ctx_keys = (
        "HF_FCI_STRESS", "VIX", "VIXI", "AXVI", "GVZ", "OVX", "MOVE", "HYG_IEF_63D_PCT", "USD_63D_PCT",
        "TLT_VOL_21D_PCT", "DFII10_63D_CHG", "WAGE_YOY_PCT",
        "PPI_SQUEEZE_PCT", "SUPERCORE_ACCEL_PCT", "ENERGY_WEDGE_PCT",
        "SPY_DNVOL_63", "SPY_DNVOL_21", "VOL_RATIO", "ER_63D", "RATE_SHOCK", "RISK_SCALAR", "SECTOR_CORR_21",
        "CA_FCI", "BOC_10Y_63D", "BOC_CURVE", "BOC_CPI_TRIM", "STATCAN_UNRATE", "USDCAD_63D",
        "AU_FCI", "RBA_10Y_6M", "RBA_CURVE", "ABS_UNRATE", "AUDUSD_63D",
    )
    ts_samples: Dict[str, List[tuple]] = {k: [] for k in ctx_keys}
    spy_ser = prices.get("SPY", {})
    ewc_ser = prices.get("EWC", {})
    ewa_ser = prices.get("EWA", {})
    gvz_ser = macro.get("GVZCLS", {})
    ovx_ser = macro.get("OVXCLS", {})
    move_ser = macro.get("MOVE", {})
    vixi_ser = macro.get("VIXI", {})
    axvi_ser = macro.get("AXVI", {})
    boc10_ser = macro.get("BOC_10Y", {})
    boc2_ser = macro.get("BOC_2Y", {})
    boccpi_ser = macro.get("BOC_CPI_TRIM", {})
    cau_ser = macro.get("STATCAN_UNRATE", {})
    usdcad_ser = macro.get("USDCAD", {})
    rba10_ser = macro.get("RBA_10Y", {})
    rba3m_ser = macro.get("RBA_3M", {})
    auu_ser = macro.get("ABS_UNRATE", {})
    audusd_ser = macro.get("AUDUSD", {})

    def _intl_snap(ci_i: int) -> Dict[str, Optional[float]]:
        d_c = dates[ci_i]
        # Canada
        b10 = boc10_ser.get(d_c)
        b2 = boc2_ser.get(d_c)
        b10_63 = boc10_ser.get(dates[ci_i - 63]) if ci_i >= 63 else None
        b10_chg = round(b10 - b10_63, 2) if (b10 is not None and b10_63 is not None) else None
        b_crv = round(b10 - b2, 2) if (b10 is not None and b2 is not None) else None
        bcpi = round(float(boccpi_ser[d_c]), 2) if d_c in boccpi_ser else None
        cu = round(float(cau_ser[d_c]), 2) if d_c in cau_ser else None
        cu_126 = cau_ser.get(dates[ci_i - 126]) if ci_i >= 126 else None
        cu_chg = (cu - cu_126) if (cu is not None and cu_126 is not None) else 0.0
        uc1, uc0 = usdcad_ser.get(d_c), (usdcad_ser.get(dates[ci_i - 63]) if ci_i >= 63 else None)
        uc63 = round(((uc1 / uc0) - 1.0) * 100.0, 2) if (uc1 and uc0 and uc0 > 0) else None
        ewc_v21 = downside_semi_volatility(ewc_ser, dates, ci_i, lookback=21) or 0.14
        ca_fci_v = round(max(-1.5, min(2.0, (
            0.40 * ((ewc_v21 - 0.12) / 0.10)
            + 0.30 * ((uc63 or 0.0) / 4.0)
            + 0.15 * (max(0.0, b10_chg or 0.0) / 0.50)
            + 0.15 * (max(0.0, cu_chg) / 0.80)
        ))), 2)
        # Australia
        r10 = rba10_ser.get(d_c)
        r3m = rba3m_ser.get(d_c)
        r10_126 = rba10_ser.get(dates[ci_i - 126]) if ci_i >= 126 else None
        r10_chg = round(r10 - r10_126, 2) if (r10 is not None and r10_126 is not None) else None
        r_crv = round(r10 - r3m, 2) if (r10 is not None and r3m is not None) else None
        auu = round(float(auu_ser[d_c]), 2) if d_c in auu_ser else None
        auu_126 = auu_ser.get(dates[ci_i - 126]) if ci_i >= 126 else None
        auu_chg = (auu - auu_126) if (auu is not None and auu_126 is not None) else 0.0
        au1, au0 = audusd_ser.get(d_c), (audusd_ser.get(dates[ci_i - 63]) if ci_i >= 63 else None)
        au63 = round(((au1 / au0) - 1.0) * 100.0, 2) if (au1 and au0 and au0 > 0) else None
        ewa_v21 = downside_semi_volatility(ewa_ser, dates, ci_i, lookback=21) or 0.14
        axv = axvi_ser.get(d_c)
        au_vc = ((axv - 14.5) / 8.0) if axv is not None else ((ewa_v21 - 0.12) / 0.08)
        au_fci_v = round(max(-1.5, min(2.0, (
            0.45 * au_vc
            + 0.25 * (-(au63 or 0.0) / 5.0)
            + 0.15 * (max(0.0, r10_chg or 0.0) / 0.60)
            + 0.15 * (max(0.0, auu_chg) / 0.70)
        ))), 2)
        return {
            "CA_FCI": ca_fci_v, "BOC_10Y_63D": b10_chg, "BOC_CURVE": b_crv,
            "BOC_CPI_TRIM": bcpi, "STATCAN_UNRATE": cu, "USDCAD_63D": uc63,
            "AU_FCI": au_fci_v, "RBA_10Y_6M": r10_chg, "RBA_CURVE": r_crv,
            "ABS_UNRATE": auu, "AUDUSD_63D": au63,
        }

    for ci in ctx_indices:
        reg_c = compute_macro_regime(macro, dates, ci, prices=prices)
        di_c = reg_c["diagnostics"]
        for dk in ("HF_FCI_STRESS", "VIX", "HYG_IEF_63D_PCT", "USD_63D_PCT", "TLT_VOL_21D_PCT", "DFII10_63D_CHG", "WAGE_YOY_PCT", "PPI_SQUEEZE_PCT", "SUPERCORE_ACCEL_PCT", "ENERGY_WEDGE_PCT"):
            if di_c.get(dk) is not None:
                ts_samples[dk].append((ci, float(di_c[dk])))
        d_ci = dates[ci]
        if d_ci in gvz_ser:
            ts_samples["GVZ"].append((ci, round(float(gvz_ser[d_ci]), 2)))
        if d_ci in ovx_ser:
            ts_samples["OVX"].append((ci, round(float(ovx_ser[d_ci]), 2)))
        if d_ci in move_ser:
            ts_samples["MOVE"].append((ci, round(float(move_ser[d_ci]), 2)))
        if d_ci in vixi_ser:
            ts_samples["VIXI"].append((ci, round(float(vixi_ser[d_ci]), 2)))
        if d_ci in axvi_ser:
            ts_samples["AXVI"].append((ci, round(float(axvi_ser[d_ci]), 2)))
        intl_ci = _intl_snap(ci)
        for ik, iv in intl_ci.items():
            if iv is not None:
                ts_samples[ik].append((ci, float(iv)))
        v21 = reg_c.get("_spy_dn_21")
        v126 = reg_c.get("_spy_dn_126")
        v63 = downside_semi_volatility(spy_ser, dates, ci, lookback=63)
        vr = (v21 / v126) if (v21 and v126 and v126 > 1e-6) else 1.0
        er = kaufman_efficiency_ratio(spy_ser, dates, ci, lookback=63)
        rs = float(reg_c["rate_shock_score"])
        hf = float(reg_c["hf_fci_stress"])
        lv = v63 or 0.15
        er_pen = 0.0
        if er is not None and ci >= 63:
            p1, p0 = spy_ser.get(dates[ci]), spy_ser.get(dates[ci - 63])
            if p1 and p0 and p0 > 0 and ((p1 / p0) - 1.0) > 0.0 and er > 0.30 and lv < 0.18:
                er_pen = min(0.15, ((er - 0.30) / 0.35) * 0.15)
        raw_vs = min(1.0, max(0.0, 0.15 / max(0.01, lv)))
        r_sc = max(0.0, raw_vs - max(0.0, hf) * 0.35 - max(0.0, rs - 0.35) * 0.45 - er_pen)
        if v63 is not None:
            ts_samples["SPY_DNVOL_63"].append((ci, round(v63 * 100.0, 2)))
        if v21 is not None:
            ts_samples["SPY_DNVOL_21"].append((ci, round(v21 * 100.0, 2)))
        ts_samples["VOL_RATIO"].append((ci, round(vr, 3)))
        if er is not None:
            ts_samples["ER_63D"].append((ci, round(er, 3)))
        ts_samples["RATE_SHOCK"].append((ci, round(rs, 3)))
        ts_samples["RISK_SCALAR"].append((ci, round(r_sc, 3)))
        us_sec_tickers = list((cfg.get("sector_groups") or {}).get("us") or sec_tickers)
        sc21 = sector_pairwise_correlation_21d(prices, us_sec_tickers, dates, ci, lookback=21)
        if sc21 is not None:
            ts_samples["SECTOR_CORR_21"].append((ci, round(sc21, 3)))

    ld = latest_signals["regime"]["diagnostics"]
    lvc = latest_signals["filters"]["vol_corr"]
    intl_now = _intl_snap(latest_idx)
    intl_now["AXVI"] = round(float(axvi_ser[dates[latest_idx]]), 2) if dates[latest_idx] in axvi_ser else None
    intl_now["VIXI"] = round(float(vixi_ser[dates[latest_idx]]), 2) if dates[latest_idx] in vixi_ser else None
    cur_vals = {
        "HF_FCI_STRESS": ld.get("HF_FCI_STRESS"),
        "VIX": ld.get("VIX"),
        "VIXI": intl_now["VIXI"],
        "AXVI": intl_now["AXVI"],
        "GVZ": round(float(gvz_ser[dates[latest_idx]]), 2) if dates[latest_idx] in gvz_ser else None,
        "OVX": round(float(ovx_ser[dates[latest_idx]]), 2) if dates[latest_idx] in ovx_ser else None,
        "MOVE": round(float(move_ser[dates[latest_idx]]), 2) if dates[latest_idx] in move_ser else None,
        "HYG_IEF_63D_PCT": ld.get("HYG_IEF_63D_PCT"),
        "USD_63D_PCT": ld.get("USD_63D_PCT"),
        "TLT_VOL_21D_PCT": ld.get("TLT_VOL_21D_PCT"),
        "DFII10_63D_CHG": ld.get("DFII10_63D_CHG"),
        "WAGE_YOY_PCT": ld.get("WAGE_YOY_PCT"),
        "PPI_SQUEEZE_PCT": ld.get("PPI_SQUEEZE_PCT"),
        "SUPERCORE_ACCEL_PCT": ld.get("SUPERCORE_ACCEL_PCT"),
        "ENERGY_WEDGE_PCT": ld.get("ENERGY_WEDGE_PCT"),
        "SPY_DNVOL_63": lvc.get("spy_dn_vol_63d_pct"),
        "SPY_DNVOL_21": lvc.get("spy_vol_21d_pct"),
        "VOL_RATIO": lvc.get("vol_ratio_21_126"),
        "ER_63D": lvc.get("er_63d"),
        "RATE_SHOCK": lvc.get("rate_shock_score"),
        "RISK_SCALAR": lvc.get("risk_budget_scalar"),
        "SECTOR_CORR_21": lvc.get("sector_corr_21d"),
        **{k: intl_now[k] for k in ("CA_FCI", "BOC_10Y_63D", "BOC_CURVE", "BOC_CPI_TRIM", "STATCAN_UNRATE", "USDCAD_63D", "AU_FCI", "RBA_10Y_6M", "RBA_CURVE", "ABS_UNRATE", "AUDUSD_63D")},
    }

    def _hist_ctx_win(key: str, cur_val: Any, min_idx: int) -> Dict[str, Any]:
        arr = sorted(val for ci, val in ts_samples.get(key, []) if ci >= min_idx)
        if cur_val is None or len(arr) < 5:
            return {"pct": 50, "med": None, "p10": None, "p90": None}
        cv = float(cur_val)
        n = len(arr)
        below = sum(1 for x in arr if x <= cv)
        pct = int(round((below / n) * 100.0))
        return {
            "pct": max(1, min(99, pct)),
            "med": round(arr[n // 2], 2),
            "p10": round(arr[int(0.10 * (n - 1))], 2),
            "p90": round(arr[int(0.90 * (n - 1))], 2),
        }

    window_cutoffs = {
        "all": 0,
        "10y": max(0, latest_idx - 2520),
        "5y": max(0, latest_idx - 1260),
        "3y": max(0, latest_idx - 756),
    }
    signal_context_by_window: Dict[str, Dict[str, Any]] = {
        wkey: {k: _hist_ctx_win(k, cur_vals[k], min_i) for k in cur_vals}
        for wkey, min_i in window_cutoffs.items()
    }
    signal_context = signal_context_by_window["all"]

    return {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": latest_signals["date"],
        "sources": sorted(set(sources.values())),
        "regime": latest_signals["regime"],
        "intl_macro": intl_now,
        "signal_context": signal_context,
        "signal_context_by_window": signal_context_by_window,
        "top_down": top_down,
        "standalone_models": standalone_models,
        "model_histories": model_histories,
        "stage2_history": stage2_history,
        "filters": latest_signals["filters"],
        "allocations": alloc_rows,
        "cash_hurdle": hurdle_rows,
        "factor_tilts": [
            {"ticker": k, "name": ticker_names.get(k, k), "score": v}
            for k, v in sorted(latest_signals["factor_tilts"].items(), key=lambda kv: -kv[1])
        ],
        "sector_tilts": [
            {"ticker": k, "name": ticker_names.get(k, k), "score": v}
            for k, v in sorted(latest_signals["sector_tilts"].items(), key=lambda kv: -kv[1])
        ],
        "regional_tilts": [
            {"ticker": k, "name": ticker_names.get(k, k), "score": v}
            for k, v in sorted(latest_signals["regional_tilts"].items(), key=lambda kv: -kv[1])
        ],
        "audits": {
            "data_status": data_audit["status"],
            "etf_count": data_audit["etf_count"],
            "macro_count": data_audit["macro_count"],
            "data_issues": data_audit["issues"],
            "data_warnings": data_audit["warnings"],
            "lookahead_status": lookahead_audit["status"],
            "lookahead_max_diff": lookahead_audit["max_weight_diff"],
            "fred_lags": lookahead_audit["fred_lags_enforced"],
            "dsr": dsr_full,
        },
        "filter_comparison": filter_comparison,
        "regime_attribution": regime_table,
        "episodes": episodes,
        "backtest": {
            "start_date": bt["start_date"],
            "end_date": bt["end_date"],
            "rebalance_count": bt["rebalance_count"],
            "regime_shift_rebalances": bt.get("regime_shift_rebalances", 0),
            "strategy": bt["strategy_metrics"],
            "benchmark": bt["benchmark_metrics"],
            "in_sample": critic["in_sample"],
            "out_of_sample": critic["out_of_sample"],
            "verdict": critic["verdict"],
            "red_flags": critic["red_flags"],
            "curve": curve_points,
            "allocation_history": series.get("allocation_history", []),
            "unsmoothed_allocation_history": unsmoothed_alloc_history,
        },
    }


def get_payload(refresh: bool = False) -> Dict[str, Any]:
    global _CACHED_PAYLOAD
    with _LOCK:
        if not refresh and _CACHED_PAYLOAD is None and SNAPSHOT_CACHE_PATH.exists():
            try:
                _CACHED_PAYLOAD = json.loads(SNAPSHOT_CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                _CACHED_PAYLOAD = None
        if refresh or _CACHED_PAYLOAD is None:
            _CACHED_PAYLOAD = build_dashboard_payload(refresh=refresh)
            SNAPSHOT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            SNAPSHOT_CACHE_PATH.write_text(json.dumps(_CACHED_PAYLOAD), encoding="utf-8")
        return _CACHED_PAYLOAD


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = INDEX_HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/dashboard":
            try:
                self._send_json(get_payload(refresh=False))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        if self.path == "/api/refresh":
            try:
                self._send_json(get_payload(refresh=True))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Quant Tilt Dashboard Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    if sys.stdout is not None:
        print(f"Quant Tilt Live Dashboard running at http://{args.host}:{args.port}", flush=True)
    # Warm cache in background thread so port 8765 responds immediately
    threading.Thread(target=get_payload, args=(False,), daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
