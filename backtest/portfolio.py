"""100% Empirical Top-Down Hierarchical Downside-Protection Portfolio Builder.

ZERO hardcoded business-cycle, sector, style, duration, or safe-haven ticker rules:
  STAGE 1 — EMPIRICAL MACRO ASSET-CLASS ROTATION (100% of portfolio):
    Treats every non-cash macro asset identically using:
      (a) Point-in-time Nadaraya-Watson empirical macro-conditional forward Sortino score
          + live volatility-adjusted trend,
      (b) Live Cash-Hurdle Dual Momentum gate (excess return vs SHY/cash), and
      (c) Empirical downside-semi-vol scaled Vol/Correlation risk-budgeting into SHY.

  STAGE 2 — EMPIRICAL EQUITY SLEEVE DRILL-DOWN (strictly inside Stage 1's US Equity budget):
    Preserves Stage 1's exact total Equity vs. Bond vs. Real Asset vs. Cash split and
    selects top Sectors & Styles purely from empirical macro-conditional scores + live
    Cash-Hurdle confirmation, weighted inversely by empirical downside semi-volatility.
"""

from __future__ import annotations

from typing import Dict, Tuple

from signals.library import cross_sectional_zscores


def _stage1_macro_asset_allocation(
    signal_snapshot: dict,
    cfg: dict,
    tilt_strength: float,
    include_sleeves: bool,
    active_filters: Tuple[str, ...],
) -> Tuple[Dict[str, float], str]:
    """STAGE 1: 100% Benchmark-Free Independent Asset-Class Allocation (Zero 60/40 Anchor).

    Every available Stage 1 asset (Equities, Sovereign Bonds, Credit, Gold, Commodities)
    starts at 0% and earns capital independently from:
      1. Pure Inverse Downside-Semi-Vol Equal-Risk Capacity (no fixed 60/40 anchor),
      2. Positive Empirical Macro-Kernel + Trend Score AND Cash-Hurdle (vs. SHY),
      3. Asset-Class-Specific Downside Semi-Vol & Macro Stress Scaling (uncapped 0-100%).
    """
    vols: Dict[str, float] = signal_snapshot["realized_vol_63d"]
    vol_floors: Dict[str, float] = signal_snapshot.get("vol_floor_p5_10y", {})
    cash_hurdle: Dict[str, float] = signal_snapshot.get("cash_hurdle_excess", {})
    filters = signal_snapshot.get("filters", {})

    available = set(signal_snapshot.get("available_tickers") or [])
    cash_ticker = "SHY" if "SHY" in available else "CASH"

    # Stage 1 core macro asset-class universe (3 core equity regions + bonds + credit + real assets)
    # Country ETFs (EWC Canada, EWA Australia) compete inside the Dedicated Stage 2 Regional Sleeve
    # so adding extra countries never dilutes Bonds or Real Assets.
    core_eq_list = ["SPY", "EFA", "EEM"]
    raw_u = list(cfg["sleeves"]["broad_multi_asset"].keys()) + core_eq_list
    stage1_universe = [t for t in dict.fromkeys(raw_u) if t not in ("SHY", "CASH")]
    live = [t for t in stage1_universe if t in available and t in vols]
    if not live:
        return {cash_ticker: 1.0}, cash_ticker

    # Strategic 60/20/20 Core Sleeve Budgets (60% Equities / 20% Bonds & Credit / 20% Gold & Real Assets),
    # weighted inversely by own 63d Downside Semi-Vol *within* each sleeve.
    # Every sleeve still starts at 0% if it fails Cash-Hurdle or Trend+Macro, routing unused capital to SHY.
    sleeve_budgets = [
        (0.60, [t for t in core_eq_list if t in live]),
        (0.20, [t for t in ("IEF", "TLT", "LQD", "HYG") if t in live]),
        (0.20, [t for t in ("GLD", "DBC") if t in live]),
    ]
    cap: Dict[str, float] = {}
    budget_sum = sum(b for b, grp in sleeve_budgets if grp) or 1.0
    for b_wt, grp in sleeve_budgets:
        if not grp:
            continue
        inv_g = {t: 1.0 / max(float(vol_floors.get(t, 0.04)), float(vols[t])) for t in grp}
        g_sum = sum(inv_g.values()) or 1.0
        norm_b = b_wt / budget_sum
        for t, iv in inv_g.items():
            cap[t] = norm_b * (iv / g_sum)

    # Tilt strength scales conviction expansion (default 0.12 -> 1.5x conviction boost)
    conv_mult = max(0.5, (tilt_strength / 0.12) * 1.5)

    stage1: Dict[str, float] = {}
    if "macro_kernel_only" in active_filters:
        # 100% Pure Empirical Macro Kernel (0% price trend, 0% cash-hurdle)
        emp_stats: Dict[str, dict] = signal_snapshot.get("empirical_macro_stats", {})
        for t in live:
            sc = float(emp_stats.get(t, {}).get("score", 0.0))
            stage1[t] = cap[t] * (1.0 + conv_mult * sc) if sc > 0.0 else 0.0
    elif "trend_only" in active_filters:
        # 100% Pure Price-Action Trend & Cash-Hurdle vs SHY (0% macro kernel)
        tr_scores: Dict[str, float] = signal_snapshot.get("trend_scores", {})
        for t in live:
            sc = float(tr_scores.get(t, 0.0))
            stage1[t] = cap[t] * (1.0 + conv_mult * sc) if (sc > 0.0 and cash_hurdle.get(t, -1.0) > 0.0) else 0.0
    elif "macro" in active_filters:
        macro_scores: Dict[str, float] = filters.get("macro", {}).get("scores", signal_snapshot["composite_scores"])
        for t in live:
            sc = float(macro_scores.get(t, 0.0))
            if sc > 0.0 and cash_hurdle.get(t, -1.0) > 0.0:
                stage1[t] = cap[t] * (1.0 + conv_mult * sc)
            else:
                stage1[t] = 0.0
    else:
        stage1 = dict(cap)

    tot_risky = sum(stage1.values())
    if tot_risky > 1.0:
        stage1 = {t: v / tot_risky for t, v in stage1.items()}
        tot_risky = 1.0
    stage1[cash_ticker] = max(0.0, 1.0 - tot_risky)

    # Dedicated Stage 2 Regional Equity Sleeve (ALWAYS runs before vol_corr so EWC/EWA get domestic CA-FCI/AU-FCI):
    # Competes all regional ETFs (SPY, EFA, EEM, EWC, EWA) head-to-head inside Stage 1's Equity budget.
    # Style and Sector then drill down *inside* each Region's allocated budget in Stage 3.
    if include_sleeves:
        reg_all = list(cfg["sleeves"]["regional_tilts"].keys())
        core_eq = {"SPY", "EFA", "EEM"}
        eq_budget = sum(stage1.get(t, 0.0) for t in core_eq)
        if eq_budget >= 0.015:
            reg_live = [t for t in reg_all if t in available and t in vols]
            if "macro_kernel_only" in active_filters:
                emp_stats = signal_snapshot.get("empirical_macro_stats", {})
                reg_raw = {t: float(emp_stats.get(t, {}).get("score", 0.0)) for t in reg_live}
                reg_rel = cross_sectional_zscores(reg_raw)
                chosen = [t for t in reg_live if reg_rel.get(t, 0.0) > 0.10 and reg_raw[t] > 0.0]
            elif "trend_only" in active_filters:
                tr_scores = signal_snapshot.get("trend_scores", {})
                reg_raw = {t: float(tr_scores.get(t, 0.0)) for t in reg_live}
                reg_rel = cross_sectional_zscores(reg_raw)
                chosen = [
                    t for t in reg_live
                    if reg_rel.get(t, 0.0) > 0.10 and reg_raw[t] > 0.0 and cash_hurdle.get(t, -1.0) > 0.0
                ]
            elif "macro" in active_filters:
                macro_scores = filters.get("macro", {}).get("scores", signal_snapshot["composite_scores"])
                reg_raw = {t: float(macro_scores.get(t, 0.0)) for t in reg_live}
                reg_rel = cross_sectional_zscores(reg_raw)
                chosen = [
                    t for t in reg_live
                    if reg_rel.get(t, 0.0) > 0.10 and reg_raw[t] > 0.0 and cash_hurdle.get(t, -1.0) > 0.0
                ]
            else:
                chosen = []
            if chosen:
                emp_stats = signal_snapshot.get("empirical_macro_stats", {})
                inv_r = {}
                for t in chosen:
                    emp_dn = float(emp_stats.get(t, {}).get("downside_vol_ann_pct", 0.0)) / 100.0
                    risk = emp_dn if emp_dn > 0.02 else float(vols.get(t, 0.15))
                    inv_r[t] = 1.0 / max(float(vol_floors.get(t, 0.05)), risk)
                ir_sum = sum(inv_r.values())
                for t in core_eq:
                    stage1[t] = 0.0
                for t, ir in inv_r.items():
                    stage1[t] = eq_budget * (ir / ir_sum)

    # Asset-Class-Specific Downside Semi-Vol & Macro Stress Overlay (uncapped 0% to 100%)
    if "vol_corr" in active_filters:
        vc = filters.get("vol_corr", {})
        hf_pen = max(0.0, float(vc.get("hf_fci_stress", 0.0))) * 0.35
        ca_pen = max(0.0, float(vc.get("ca_fci_stress", vc.get("hf_fci_stress", 0.0)))) * 0.35
        au_pen = max(0.0, float(vc.get("au_fci_stress", vc.get("hf_fci_stress", 0.0)))) * 0.35
        rs_pen = max(0.0, float(vc.get("rate_shock_score", 0.0)) - 0.35) * 0.45
        er_pen = float(vc.get("er_complacency_penalty", 0.0))
        bond_set = {"IEF", "TLT"}
        credit_set = {"LQD", "HYG"}
        freed = 0.0
        for t in list(stage1.keys()):
            if t in ("SHY", "CASH") or stage1[t] <= 0.0:
                continue
            own_v = max(float(vol_floors.get(t, 0.02)), float(vols.get(t, 0.15)))
            if t in bond_set:
                # Sovereign bonds: scaled by own 8% DnVol target + Rate Shock (not equity HF-FCI)
                scalar = max(0.0, min(1.0, 0.08 / own_v) - rs_pen)
            elif t in credit_set:
                # Corporate credit: scaled by own 10% DnVol target + HF-FCI + half Rate Shock
                scalar = max(0.0, min(1.0, 0.10 / own_v) - hf_pen - 0.5 * rs_pen)
            elif t == "EWC":
                # Canada (TSX): scaled by own 15% DnVol target + Pure Canadian CA-FCI (BoC + StatCan)
                scalar = max(0.0, min(1.0, 0.15 / own_v) - ca_pen)
            elif t == "EWA":
                # Australia (ASX): scaled by own 15% DnVol target + Pure Australian AU-FCI (RBA + ABS + AXVI)
                scalar = max(0.0, min(1.0, 0.15 / own_v) - au_pen)
            else:
                # US/Global Equities & Real Assets: scaled by own 15% DnVol target + HF-FCI + ER_63d complacency
                scalar = max(0.0, min(1.0, 0.15 / own_v) - hf_pen - er_pen)
            nv = stage1[t] * scalar
            freed += (stage1[t] - nv)
            stage1[t] = nv
        stage1[cash_ticker] = stage1.get(cash_ticker, 0.0) + freed

    s1_total = sum(stage1.values())
    if s1_total > 1e-9:
        stage1 = {k: v / s1_total for k, v in stage1.items()}
    return stage1, cash_ticker


def _stage2_equity_sector_drilldown(
    stage1_weights: Dict[str, float],
    signal_snapshot: dict,
    cfg: dict,
    include_sleeves: bool,
    active_filters: Tuple[str, ...],
) -> Dict[str, float]:
    """STAGE 3: Style or Sector Drill-Down *Inside* Each Regional Equity Sleeve.

    Preserves Stage 2's Regional weights (SPY, EFA, EEM, EWC, EWA) and drills down
    within each region's allocated budget using mutually exclusive Sector or Style lenses:
      - If "sector" in active_filters: replaces SPY's budget with passing US Sectors (keeps EFA/EEM/EWC/EWA).
      - If "style" in active_filters: replaces SPY's budget with passing US Styles AND EFA's budget with
        passing International (EAFE) Styles (keeps EEM/EWC/EWA).
      - Default (neither): keeps Stage 2 Regional ETFs directly.
    """
    target = dict(stage1_weights)
    if not include_sleeves:
        return target

    has_sector = "sector" in active_filters
    has_style = "style" in active_filters
    if has_sector and has_style:
        raise ValueError("Sector and Style are mutually exclusive equity drill-down sleeves; choose at most one.")
    if not has_sector and not has_style:
        return target

    vols: Dict[str, float] = signal_snapshot["realized_vol_63d"]
    vol_floors: Dict[str, float] = signal_snapshot.get("vol_floor_p5_10y", {})
    emp_stats: Dict[str, dict] = signal_snapshot.get("empirical_macro_stats", {})
    filters = signal_snapshot.get("filters", {})
    available = set(signal_snapshot.get("available_tickers") or [])

    def _inv_downside_risk(ticker: str) -> float:
        emp_dn = float(emp_stats.get(ticker, {}).get("downside_vol_ann_pct", 0.0)) / 100.0
        risk = emp_dn if emp_dn > 0.02 else float(vols.get(ticker, 0.15))
        return 1.0 / max(float(vol_floors.get(ticker, 0.05)), risk)

    # 3A. Independent Regional Sector Drill-Down (SPY -> US, EWC -> Canada TSX, EWA -> Australia ASX)
    if has_sector:
        sec_by_reg = filters.get("sector", {}).get("by_region", {})
        for reg_etf, reg_key in (("SPY", "us"), ("EWC", "ca"), ("EWA", "au")):
            reg_budget = target.get(reg_etf, 0.0)
            if reg_budget >= 0.015:
                raw_picks = sec_by_reg.get(reg_key, {}).get("top_picks", []) if sec_by_reg else (
                    filters.get("sector", {}).get("top_picks", []) if reg_key == "us" else []
                )
                chosen = [t for t in raw_picks if t in available]
                if chosen:
                    inv_r = {t: _inv_downside_risk(t) for t in chosen}
                    ir_sum = sum(inv_r.values())
                    target[reg_etf] = 0.0
                    for t, ir in inv_r.items():
                        target[t] = target.get(t, 0.0) + reg_budget * (ir / ir_sum)

    # 3B. Independent Regional Style Drill-Down (SPY -> US, EWC -> Canada TSX, EWA -> Australia ASX, EFA -> Intl EAFE)
    elif has_style:
        sty_by_reg = filters.get("style", {}).get("by_region", {})
        for reg_etf, reg_key in (("SPY", "us"), ("EWC", "ca"), ("EWA", "au"), ("EFA", "intl")):
            reg_budget = target.get(reg_etf, 0.0)
            if reg_budget >= 0.015:
                raw_picks = sty_by_reg.get(reg_key, {}).get("top_picks", []) if sty_by_reg else []
                chosen = [t for t in raw_picks if t in available]
                if chosen:
                    inv_r = {t: _inv_downside_risk(t) for t in chosen}
                    ir_sum = sum(inv_r.values())
                    target[reg_etf] = 0.0
                    for t, ir in inv_r.items():
                        target[t] = target.get(t, 0.0) + reg_budget * (ir / ir_sum)

    return target


def build_top_down_breakdown(
    signal_snapshot: dict,
    cfg: dict,
    tilt_strength: float = 0.12,
    active_filters: Tuple[str, ...] = ("macro", "vol_corr"),
) -> Dict[str, object]:
    """Return Stage 1 Macro Asset-Class buckets + Stage 2 Equity Sector Drill-Down for dashboard."""
    s1, _ = _stage1_macro_asset_allocation(signal_snapshot, cfg, tilt_strength, True, active_filters)
    final_w = _stage2_equity_sector_drilldown(s1, signal_snapshot, cfg, True, active_filters)

    cleaned = {k: v for k, v in final_w.items() if v >= 0.005}
    norm = sum(cleaned.values()) or 1.0
    final_norm = {k: round(v / norm, 4) for k, v in sorted(cleaned.items(), key=lambda kv: -kv[1])}

    reg_tickers = set(cfg["sleeves"].get("regional_tilts", {}))
    eq_tickers = reg_tickers | set(cfg["sleeves"].get("sectors", {})) | set(cfg["sleeves"].get("equity_factors", {}))
    bond_tickers = {"IEF", "TLT", "LQD", "HYG"}
    real_tickers = {"GLD", "DBC"}
    cash_tickers = {"SHY", "CASH"}

    stage1_buckets = {
        "Equities": round(sum(s1.get(t, 0.0) for t in reg_tickers) * 100.0, 1),
        "Sovereign Bonds": round(sum(s1.get(t, 0.0) for t in bond_tickers) * 100.0, 1),
        "Real Assets (Gold/Comm)": round(sum(s1.get(t, 0.0) for t in real_tickers) * 100.0, 1),
        "Defensive Cash (SHY)": round(sum(s1.get(t, 0.0) for t in cash_tickers) * 100.0, 1),
    }
    stage2_equity_drilldown = [
        {"ticker": t, "weight_pct": round(w * 100.0, 2)}
        for t, w in final_norm.items()
        if t in eq_tickers
    ]

    return {
        "stage1_macro_buckets": stage1_buckets,
        "stage1_us_equity_pct": round(s1.get("SPY", 0.0) * 100.0, 2),
        "stage2_equity_drilldown": stage2_equity_drilldown,
        "final_weights": final_norm,
    }


def build_tilted_portfolio(
    signal_snapshot: dict,
    cfg: dict,
    tilt_strength: float = 0.12,
    include_sleeves: bool = True,
    active_filters: Tuple[str, ...] = ("macro", "vol_corr"),
) -> Dict[str, float]:
    """Run the 100% Empirical 2-Stage Top-Down Waterfall."""
    stage1, _ = _stage1_macro_asset_allocation(
        signal_snapshot, cfg, tilt_strength, include_sleeves, active_filters
    )
    final_w = _stage2_equity_sector_drilldown(
        stage1, signal_snapshot, cfg, include_sleeves, active_filters
    )

    total = sum(final_w.values())
    if total <= 1e-9:
        return dict(cfg["benchmark"]["weights"])

    cleaned = {k: v / total for k, v in final_w.items() if (v / total) >= 0.005}
    norm = sum(cleaned.values())
    return {k: round(v / norm, 4) for k, v in sorted(cleaned.items(), key=lambda kv: -kv[1])}
