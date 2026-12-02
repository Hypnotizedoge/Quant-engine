"""Interpretable, strictly point-in-time signal filters for:
  1. Stage 1 Macro / Daily High-Frequency Credit-Liquidity, Rate Shock & 4-Channel Inflation
  2. Stage 2 Equity Style / Factor Rotation (style)
  3. Stage 2 S&P 500 Sector Rotation (sector)
  4. Pure Downside Semi-Volatility & ER_63d Path-Quality Overlay (vol_corr)

Lookahead-bias guarantees:
  - Every calculation uses strictly indices <= `idx` (never future slices).
  - All macro series enforce real-world `publication_lag_days` in data/loader.py
    (Yahoo ^VIX: 0d, DFII10/T10YIE: 1d, DTWEXBGS: 2d, AHETPI: 38d, CPI/Core/PPI/Shelter: 45d).
  - Late-inception ETFs (e.g. XLC, XLRE) are excluded until they have at least
    252 trading days of actual live history prior to `idx`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from signals.empirical import EmpiricalMacroEstimator


def _safe_return(series: Dict[str, float], dates: List[str], idx: int, lookback: int) -> Optional[float]:
    if idx < lookback:
        return None
    p_now = series.get(dates[idx])
    p_prev = series.get(dates[idx - lookback])
    if p_now is None or p_prev is None or p_prev <= 0:
        return None
    return (p_now / p_prev) - 1.0


def _safe_diff(series: Dict[str, float], dates: List[str], idx: int, lookback: int) -> Optional[float]:
    if idx < lookback:
        return None
    v_now = series.get(dates[idx])
    v_prev = series.get(dates[idx - lookback])
    if v_now is None or v_prev is None:
        return None
    return v_now - v_prev


def realized_volatility(
    series: Dict[str, float],
    dates: List[str],
    idx: int,
    lookback: int = 63,
) -> Optional[float]:
    """Annualized realized volatility over `lookback` trading days."""
    if idx < lookback:
        return None
    rets: List[float] = []
    prev_p = series.get(dates[idx - lookback])
    for i in range(idx - lookback + 1, idx + 1):
        p1 = series.get(dates[i])
        if p1 and prev_p and prev_p > 0:
            rets.append((p1 / prev_p) - 1.0)
        prev_p = p1
    n = len(rets)
    if n < max(15, lookback // 2):
        return None
    mean_r = sum(rets) / n
    var = sum((r - mean_r) ** 2 for r in rets) / max(1, n - 1)
    return math.sqrt(var * 252.0)


def downside_semi_volatility(
    series: Dict[str, float],
    dates: List[str],
    idx: int,
    lookback: int = 63,
) -> Optional[float]:
    """Scaled annualized downside semi-volatility: sqrt(2 * mean(min(r, 0)^2) * 252)."""
    if idx < lookback:
        return None
    dn_sq = 0.0
    n = 0
    prev_p = series.get(dates[idx - lookback])
    for i in range(idx - lookback + 1, idx + 1):
        p1 = series.get(dates[i])
        if p1 and prev_p and prev_p > 0:
            r = (p1 / prev_p) - 1.0
            if r < 0.0:
                dn_sq += r * r
            n += 1
        prev_p = p1
    if n < max(15, lookback // 2):
        return None
    return math.sqrt(2.0 * (dn_sq / n) * 252.0)


def rolling_downside_vol_p5(
    series: Dict[str, float],
    dates: List[str],
    idx: int,
    vol_lookback: int = 63,
    window_days: int = 2520,
    step: int = 63,
) -> Optional[float]:
    """Causal 10-year rolling 5th-percentile 63d downside semi-volatility floor (strictly <= idx).

    Samples non-overlapping 63d windows backwards from `idx` across the trailing 10 years
    (`window_days=2520`), falling back to expanding history for newer ETFs. Includes a tiny
    `0.015` (1.5%) literal divide-by-zero guard for day-1 safety.
    """
    start_i = max(vol_lookback, idx - window_days)
    samples: List[float] = []
    j = idx
    while j >= start_i:
        v = downside_semi_volatility(series, dates, j, lookback=vol_lookback)
        if v is not None:
            samples.append(v)
        j -= step
    if not samples:
        return None
    samples.sort()
    k = max(0, min(len(samples) - 1, int(round(0.05 * (len(samples) - 1)))))
    return max(0.015, samples[k])


def sector_pairwise_correlation_21d(
    prices: Dict[str, Dict[str, float]],
    sector_tickers: List[str],
    dates: List[str],
    idx: int,
    lookback: int = 21,
) -> Optional[float]:
    """21d Average Pairwise Correlation across GICS sectors (Correlation-to-1 Capitulation, q_FDR=0.0389)."""
    if idx < lookback:
        return None
    z_vecs: List[List[float]] = []
    for t in sector_tickers:
        ser = prices.get(t)
        if not ser:
            continue
        rets: List[float] = []
        prev_p = ser.get(dates[idx - lookback])
        ok = True
        for i in range(idx - lookback + 1, idx + 1):
            p1 = ser.get(dates[i])
            if p1 and prev_p and prev_p > 0:
                rets.append((p1 / prev_p) - 1.0)
            else:
                ok = False
                break
            prev_p = p1
        if not ok or len(rets) < lookback:
            continue
        m = sum(rets) / lookback
        centered = [r - m for r in rets]
        norm = math.sqrt(sum(c * c for c in centered))
        if norm > 1e-12:
            z_vecs.append([c / norm for c in centered])
    k = len(z_vecs)
    if k < 4:
        return None
    total_corr = 0.0
    pairs = 0
    for a in range(k):
        za = z_vecs[a]
        for b in range(a + 1, k):
            zb = z_vecs[b]
            total_corr += sum(x * y for x, y in zip(za, zb))
            pairs += 1
    return max(-1.0, min(1.0, total_corr / pairs)) if pairs > 0 else None


def kaufman_efficiency_ratio(
    series: Dict[str, float],
    dates: List[str],
    idx: int,
    lookback: int = 63,
) -> Optional[float]:
    """Kaufman Efficiency Ratio ER_63d = |P_t - P_{t-n}| / sum(|P_k - P_{k-1}|) in [0, 1]."""
    if idx < lookback:
        return None
    p_now = series.get(dates[idx])
    p_start = series.get(dates[idx - lookback])
    if p_now is None or p_start is None or p_start <= 0:
        return None
    path = 0.0
    valid = 0
    prev_p = p_start
    for i in range(idx - lookback + 1, idx + 1):
        p1 = series.get(dates[i])
        if p1 is not None and prev_p is not None:
            path += abs(p1 - prev_p)
            valid += 1
        prev_p = p1
    if valid < max(15, lookback // 2) or path <= 1e-12:
        return None
    return min(1.0, abs(p_now - p_start) / path)


def vol_adjusted_trend_score(
    series: Dict[str, float],
    dates: List[str],
    idx: int,
    windows: Tuple[int, ...] = (63, 126, 252),
    vol_window: int = 63,
    require_full_history: bool = True,
) -> Optional[float]:
    """Multi-horizon time-series momentum scaled by realized volatility, squashed to [-1, 1]."""
    vol = realized_volatility(series, dates, idx, lookback=vol_window)
    if vol is None or vol <= 1e-6:
        return None

    scores: List[float] = []
    for w in windows:
        ret = _safe_return(series, dates, idx, w)
        if ret is not None:
            ann_ret = ret * (252.0 / w)
            scores.append(math.tanh((ann_ret / vol) / 1.5))
        elif require_full_history:
            return None
    if not scores:
        return None
    return sum(scores) / len(scores)


def cross_sectional_zscores(raw_scores: Dict[str, float]) -> Dict[str, float]:
    """Standardize scores across a sleeve and clamp to [-1, 1]."""
    if len(raw_scores) < 2:
        return {k: 0.0 for k in raw_scores}
    vals = list(raw_scores.values())
    mean_v = sum(vals) / len(vals)
    var_v = sum((v - mean_v) ** 2 for v in vals) / max(1, len(vals) - 1)
    std_v = math.sqrt(var_v)
    if std_v <= 1e-9:
        return {k: 0.0 for k in raw_scores}
    return {k: max(-1.0, min(1.0, (v - mean_v) / (2.0 * std_v))) for k, v in raw_scores.items()}


def compute_cash_hurdle_excess(
    series: Dict[str, float],
    cash_series: Dict[str, float],
    dates: List[str],
    idx: int,
    windows: Tuple[int, ...] = (63, 126, 252),
) -> Optional[float]:
    """Average annualized excess return over SHY (or 0% cash pre-SHY inception in 2002)."""
    excesses: List[float] = []
    for w in windows:
        r_asset = _safe_return(series, dates, idx, w)
        if r_asset is None:
            return None
        r_cash = _safe_return(cash_series, dates, idx, w)
        if r_cash is None:
            r_cash = 0.0  # Pre-SHY (2000-2003) conservative 0% cash hurdle
        excesses.append((r_asset - r_cash) * (252.0 / w))
    return sum(excesses) / len(excesses)


def compute_macro_regime(
    macro: Dict[str, Dict[str, float]],
    dates: List[str],
    idx: int,
    prices: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, object]:
    """Classify 3-Axis Orthogonal Macro & Daily High-Frequency Credit/Liquidity State."""
    d = dates[idx]
    vix = macro.get("VIXCLS", {}).get(d)
    real_y10 = macro.get("DFII10", {}).get(d)
    be_y10 = macro.get("T10YIE", {}).get(d)

    cpi_yoy = _safe_return(macro.get("CPIAUCSL", {}), dates, idx, 252)
    core_cpi_yoy = _safe_return(macro.get("CPILFESL", {}), dates, idx, 252)
    core_cpi_yoy_prev = _safe_return(macro.get("CPILFESL", {}), dates, idx - 252, 252) if idx >= 504 else None
    core_cpi_accel = (core_cpi_yoy - core_cpi_yoy_prev) if (core_cpi_yoy is not None and core_cpi_yoy_prev is not None) else None
    energy_wedge = (cpi_yoy - core_cpi_yoy) if (cpi_yoy is not None and core_cpi_yoy is not None) else None

    # Granular 4-Channel Inflation Decomposition (Wages, PPI Cost-Push Margin Squeeze, Supercore Ex-Shelter, Energy)
    wage_yoy = _safe_return(macro.get("AHETPI", {}), dates, idx, 252)
    ppi_yoy = _safe_return(macro.get("PPIACO", {}), dates, idx, 252)
    ppi_margin_squeeze = (ppi_yoy - cpi_yoy) if (ppi_yoy is not None and cpi_yoy is not None) else None
    shelter_yoy = _safe_return(macro.get("CUSR0000SAH1", {}), dates, idx, 252)
    shelter_yoy_prev = _safe_return(macro.get("CUSR0000SAH1", {}), dates, idx - 252, 252) if idx >= 504 else None
    supercore_yoy = ((core_cpi_yoy - 0.36 * shelter_yoy) / 0.64) if (core_cpi_yoy is not None and shelter_yoy is not None) else None
    supercore_prev = ((core_cpi_yoy_prev - 0.36 * shelter_yoy_prev) / 0.64) if (core_cpi_yoy_prev is not None and shelter_yoy_prev is not None) else None
    supercore_accel = (supercore_yoy - supercore_prev) if (supercore_yoy is not None and supercore_prev is not None) else None

    # Daily unrevised market/rate velocity inputs
    usd_63d = _safe_return(macro.get("DTWEXBGS", {}), dates, idx, 63)
    dfii10_63d = _safe_diff(macro.get("DFII10", {}), dates, idx, 63)
    t10yie_63d = _safe_diff(macro.get("T10YIE", {}), dates, idx, 63)

    hyg_ief_63d: Optional[float] = None
    tlt_vol_21: Optional[float] = None
    spy_dn_21: Optional[float] = None
    spy_dn_126: Optional[float] = None
    vol_ratio_21_126: Optional[float] = None
    if prices is not None:
        if "HYG" in prices and "IEF" in prices:
            r_hyg = _safe_return(prices["HYG"], dates, idx, 63)
            r_ief = _safe_return(prices["IEF"], dates, idx, 63)
            if r_hyg is not None and r_ief is not None:
                hyg_ief_63d = ((1.0 + r_hyg) / (1.0 + r_ief)) - 1.0
        if "TLT" in prices:
            tlt_vol_21 = downside_semi_volatility(prices["TLT"], dates, idx, lookback=21)
        if "SPY" in prices:
            spy_dn_21 = downside_semi_volatility(prices["SPY"], dates, idx, lookback=21)
            spy_dn_126 = downside_semi_volatility(prices["SPY"], dates, idx, lookback=126)
            if spy_dn_21 is not None and spy_dn_126 is not None and spy_dn_126 > 1e-6:
                vol_ratio_21_126 = spy_dn_21 / spy_dn_126

    # AXIS 1: Daily High-Frequency Credit & Liquidity Risk Score (replaces weekly NFCI + truncated HY_OAS)
    # Positive = risk-on / loose daily credit & liquidity; Negative = tightening / stress
    risk_parts: List[float] = []
    if vix is not None:
        risk_parts.append(max(-1.0, min(1.0, (20.0 - vix) / 10.0)))
    if hyg_ief_63d is not None:
        risk_parts.append(max(-1.0, min(1.0, hyg_ief_63d / 0.06)))
    if usd_63d is not None:
        risk_parts.append(max(-1.0, min(1.0, -usd_63d / 0.04)))
    if vol_ratio_21_126 is not None:
        risk_parts.append(max(-1.0, min(1.0, (1.10 - vol_ratio_21_126) / 0.50)))
    risk_score = sum(risk_parts) / len(risk_parts) if risk_parts else 0.0
    hf_fci_stress = -risk_score  # > 0 means tighter daily financial/credit conditions

    # AXIS 2: Rate-Volatility & Real-Rate Discount Shock (replaces broken SB_CORR_63D > 0.15)
    # Captures 2022-style bond-hedge breakdown via TLT_Vol_21d (MOVE proxy) + DFII10_63d_Chg
    rate_parts: List[float] = []
    if tlt_vol_21 is not None:
        rate_parts.append(max(0.0, min(1.0, (tlt_vol_21 - 0.14) / 0.12)))
    if dfii10_63d is not None:
        rate_parts.append(max(0.0, min(1.0, dfii10_63d / 0.60)))
    rate_shock_score = sum(rate_parts) / len(rate_parts) if rate_parts else 0.0

    # AXIS 3: Granular 4-Channel Inflation Pressure (FDR-validated via HAC controlling for Daily HF-FCI)
    # 1) Wage-Push (AHETPI YoY, t=+5.75, q<0.00001 on 60/40 DnVol & t=+3.27 on TLT DnVol)
    # 2) PPI Margin Squeeze (PPI - CPI, q<0.01, +9.3% dR2 on 63d SPY/XLK/XLY returns)
    # 3) Supercore Ex-Shelter Accel (t=-4.62 XLI, t=-4.19 SPY, q<0.001)
    # 4) Energy Supply Wedge (CPI - Core, q<0.01, +10.1% dR2 on 63d SPY/XLF/XLK)
    infl_parts: List[float] = []
    if wage_yoy is not None:
        infl_parts.append(max(-1.0, min(1.0, (wage_yoy - 0.032) / 0.020)))
    if ppi_margin_squeeze is not None:
        infl_parts.append(max(-1.0, min(1.0, ppi_margin_squeeze / 0.060)))
    if supercore_accel is not None:
        infl_parts.append(max(-1.0, min(1.0, supercore_accel / 0.020)))
    elif core_cpi_accel is not None:
        infl_parts.append(max(-1.0, min(1.0, core_cpi_accel / 0.015)))
    if energy_wedge is not None:
        infl_parts.append(max(-1.0, min(1.0, energy_wedge / 0.020)))
    inflation_pressure = sum(infl_parts) / len(infl_parts) if infl_parts else 0.0

    # Daily market-implied growth/reflation impulse (10Y Breakeven + HYG/IEF credit)
    growth_parts: List[float] = []
    if t10yie_63d is not None:
        growth_parts.append(max(-1.0, min(1.0, t10yie_63d / 0.40)))
    if hyg_ief_63d is not None:
        growth_parts.append(max(-1.0, min(1.0, hyg_ief_63d / 0.06)))
    growth_score = sum(growth_parts) / len(growth_parts) if growth_parts else 0.0

    if risk_score <= -0.35 or rate_shock_score >= 0.70:
        label = "Risk-Off / Stress"
    elif inflation_pressure >= 0.35:
        label = "Reflation / Inflation Shock"
    elif risk_score >= 0.20 and inflation_pressure < 0.35 and rate_shock_score < 0.40:
        label = "Goldilocks / Risk-On"
    else:
        label = "Neutral / Mixed"

    return {
        "date": d,
        "label": label,
        "growth_score": round(growth_score, 4),
        "risk_score": round(risk_score, 4),
        "inflation_pressure": round(inflation_pressure, 4),
        "rate_shock_score": round(rate_shock_score, 4),
        "hf_fci_stress": round(hf_fci_stress, 4),
        "_spy_dn_21": spy_dn_21,
        "_spy_dn_126": spy_dn_126,
        "diagnostics": {
            "VIX": round(vix, 2) if vix is not None else None,
            "HF_FCI_STRESS": round(hf_fci_stress, 3),
            "HYG_IEF_63D_PCT": round(hyg_ief_63d * 100.0, 2) if hyg_ief_63d is not None else None,
            "USD_63D_PCT": round(usd_63d * 100.0, 2) if usd_63d is not None else None,
            "TLT_VOL_21D_PCT": round(tlt_vol_21 * 100.0, 2) if tlt_vol_21 is not None else None,
            "DFII10_63D_CHG": round(dfii10_63d, 2) if dfii10_63d is not None else None,
            "T10YIE_63D_CHG": round(t10yie_63d, 2) if t10yie_63d is not None else None,
            "CORE_CPI_ACCEL_PCT": round(core_cpi_accel * 100.0, 2) if core_cpi_accel is not None else None,
            "WAGE_YOY_PCT": round(wage_yoy * 100.0, 2) if wage_yoy is not None else None,
            "PPI_SQUEEZE_PCT": round(ppi_margin_squeeze * 100.0, 2) if ppi_margin_squeeze is not None else None,
            "SUPERCORE_ACCEL_PCT": round(supercore_accel * 100.0, 2) if supercore_accel is not None else None,
            "CPI_YOY_PCT": round(cpi_yoy * 100.0, 2) if cpi_yoy is not None else None,
            "CORE_CPI_YOY_PCT": round(core_cpi_yoy * 100.0, 2) if core_cpi_yoy is not None else None,
            "ENERGY_WEDGE_PCT": round(energy_wedge * 100.0, 2) if energy_wedge is not None else None,
            "REAL_YIELD_10Y": round(real_y10, 2) if real_y10 is not None else None,
            "BREAKEVEN_10Y": round(be_y10, 2) if be_y10 is not None else None,
        },
    }


def build_empirical_estimator(
    dates: List[str],
    prices: Dict[str, Dict[str, float]],
    macro: Dict[str, Dict[str, float]],
    horizon_days: int = 63,
    step_days: int = 21,
) -> EmpiricalMacroEstimator:
    """Precompute point-in-time monthly orthogonal macro state vectors for empirical kernel estimation."""
    macro_vectors: Dict[int, Tuple[float, float, float, float]] = {}
    n = len(dates)
    for s in range(255, n - horizon_days, step_days):
        reg = compute_macro_regime(macro, dates, s, prices=prices)
        macro_vectors[s] = (
            float(reg["growth_score"]),
            float(reg["risk_score"]),
            float(reg["inflation_pressure"]),
            float(reg["rate_shock_score"]),
        )
    return EmpiricalMacroEstimator(
        dates=dates,
        prices=prices,
        macro_vectors=macro_vectors,
        horizon_days=horizon_days,
        step_days=step_days,
    )


def compute_all_signals_at_date(
    dates: List[str],
    prices: Dict[str, Dict[str, float]],
    macro: Dict[str, Dict[str, float]],
    cfg: dict,
    idx: int,
    trend_windows: Tuple[int, ...] = (63, 126, 252),
    empirical_estimator: Optional[EmpiricalMacroEstimator] = None,
    include_diagnostics: bool = True,
) -> Dict[str, object]:
    """Compute 100% data-backed point-in-time signal filters at `idx` (zero hardcoded business-cycle rules)."""
    regime = compute_macro_regime(macro, dates, idx, prices=prices)
    risk_score = float(regime["risk_score"])
    growth_score = float(regime["growth_score"])
    inflation_pressure = float(regime["inflation_pressure"])
    rate_shock_score = float(regime["rate_shock_score"])
    hf_fci_stress = float(regime["hf_fci_stress"])

    # FILTER 4: DOWNSIDE SEMI-VOLATILITY (63d Bad-Vol Anchor, Patton-Sheppard 2015) + DAILY CREDIT/LIQUIDITY
    # + ER_63d Smooth Melt-Up Complacency Cap (t=+4.16, q_FDR=0.0035 across all 3 decades)
    spy_vol_21 = regime.pop("_spy_dn_21", None)
    spy_vol_126 = regime.pop("_spy_dn_126", None)
    spy_dn_vol_63 = downside_semi_volatility(prices["SPY"], dates, idx, lookback=63)
    vol_ratio = (spy_vol_21 / spy_vol_126) if (spy_vol_21 and spy_vol_126 and spy_vol_126 > 1e-6) else 1.0
    layered_vol = spy_dn_vol_63 or 0.15

    # Active ER_63d complacency cap: smooth straight-line uptrends compress DnVol_63d artificially
    er_63d = kaufman_efficiency_ratio(prices["SPY"], dates, idx, lookback=63)
    spy_ret_63 = _safe_return(prices["SPY"], dates, idx, 63)
    er_complacency_penalty = 0.0
    if er_63d is not None and spy_ret_63 is not None and spy_ret_63 > 0.0 and er_63d > 0.30 and layered_vol < 0.18:
        er_complacency_penalty = min(0.15, ((er_63d - 0.30) / 0.35) * 0.15)

    # Country-specific Financial Conditions Indices (strictly causal, zero US macro leakage into CA/AU)
    d_idx = dates[idx]
    ewc_v21 = downside_semi_volatility(prices.get("EWC", {}), dates, idx, lookback=21) or 0.14
    usdcad_63 = _safe_return(macro.get("USDCAD", {}), dates, idx, 63) or 0.0
    b10_now = macro.get("BOC_10Y", {}).get(d_idx)
    b10_63 = macro.get("BOC_10Y", {}).get(dates[idx - 63]) if idx >= 63 else None
    b10_chg = (b10_now - b10_63) if (b10_now is not None and b10_63 is not None) else 0.0
    ca_u_now = macro.get("STATCAN_UNRATE", {}).get(d_idx)
    ca_u_126 = macro.get("STATCAN_UNRATE", {}).get(dates[idx - 126]) if idx >= 126 else None
    ca_u_chg = (ca_u_now - ca_u_126) if (ca_u_now is not None and ca_u_126 is not None) else 0.0
    ca_fci_stress = max(-1.5, min(2.0, (
        0.40 * ((ewc_v21 - 0.12) / 0.10)
        + 0.30 * ((usdcad_63 * 100.0) / 4.0)
        + 0.15 * (max(0.0, b10_chg) / 0.50)
        + 0.15 * (max(0.0, ca_u_chg) / 0.80)
    )))

    ewa_v21 = downside_semi_volatility(prices.get("EWA", {}), dates, idx, lookback=21) or 0.14
    axvi_cur = macro.get("AXVI", {}).get(d_idx)
    audusd_63 = _safe_return(macro.get("AUDUSD", {}), dates, idx, 63) or 0.0
    r10_now = macro.get("RBA_10Y", {}).get(d_idx)
    r10_126 = macro.get("RBA_10Y", {}).get(dates[idx - 126]) if idx >= 126 else None
    r10_chg = (r10_now - r10_126) if (r10_now is not None and r10_126 is not None) else 0.0
    au_u_now = macro.get("ABS_UNRATE", {}).get(d_idx)
    au_u_126 = macro.get("ABS_UNRATE", {}).get(dates[idx - 126]) if idx >= 126 else None
    au_u_chg = (au_u_now - au_u_126) if (au_u_now is not None and au_u_126 is not None) else 0.0
    au_vol_c = ((axvi_cur - 14.5) / 8.0) if axvi_cur is not None else ((ewa_v21 - 0.12) / 0.08)
    au_fci_stress = max(-1.5, min(2.0, (
        0.45 * au_vol_c
        + 0.25 * ((-audusd_63 * 100.0) / 5.0)
        + 0.15 * (max(0.0, r10_chg) / 0.60)
        + 0.15 * (max(0.0, au_u_chg) / 0.70)
    )))

    # Read-only diagnostic context signals (0% weight; skipped during fast historical backtests)
    upside_stretch_vol: Optional[float] = None
    upside_stretch_status = "NORMAL"
    rollover_warn = 0.0
    dip_quality_score = 0.0
    dip_intensity = 0.0
    rollover_status = "NONE"
    sec_corr_21: Optional[float] = None
    capitulation_status = "NORMAL DISPERSION"

    if include_diagnostics:
        if idx >= 200 and layered_vol > 1e-4:
            p_now = prices["SPY"].get(dates[idx])
            win200 = [prices["SPY"].get(dates[j]) for j in range(idx - 199, idx + 1)]
            win200_v = [v for v in win200 if v is not None]
            if p_now is not None and len(win200_v) >= 150:
                ma200 = sum(win200_v) / len(win200_v)
                if ma200 > 0:
                    upside_stretch_vol = max(0.0, (p_now / ma200) - 1.0) / layered_vol
        upside_stretch_status = (
            "STRETCHED BULL" if (upside_stretch_vol is not None and upside_stretch_vol >= 0.75)
            else "MODERATE STRETCH" if (upside_stretch_vol is not None and upside_stretch_vol >= 0.35)
            else "NORMAL"
        )

        fast_tr = vol_adjusted_trend_score(prices["SPY"], dates, idx, windows=(21, 63), require_full_history=False)
        slow_tr = vol_adjusted_trend_score(prices["SPY"], dates, idx, windows=(126, 252), require_full_history=False)
        if fast_tr is not None and slow_tr is not None and slow_tr > 0.0 and fast_tr < slow_tr:
            rollover_warn = (slow_tr - fast_tr) * slow_tr

        r_spy_10 = _safe_return(prices["SPY"], dates, idx, 10)
        dd_63 = 0.0
        if idx >= 63:
            p_cur_s = prices["SPY"].get(dates[idx])
            win63 = [prices["SPY"].get(dates[j]) for j in range(idx - 62, idx + 1)]
            hi63 = max((v for v in win63 if v is not None), default=None)
            if p_cur_s and hi63 and hi63 > 0:
                dd_63 = max(0.0, 1.0 - (p_cur_s / hi63))
        dip_10_comp = max(0.0, min(1.0, (-(r_spy_10 or 0.0)) / 0.05))
        dip_63_comp = max(0.0, min(1.0, dd_63 / 0.08))
        roll_comp = max(0.0, min(1.0, rollover_warn / 0.08))
        dip_intensity = max(roll_comp, 0.5 * dip_10_comp + 0.5 * dip_63_comp)

        hyg_ief_pct = regime["diagnostics"].get("HYG_IEF_63D_PCT")
        cred_health = max(-1.0, min(1.0, (hyg_ief_pct / 4.0))) if hyg_ief_pct is not None else 0.0
        macro_health_parts = [
            max(-1.0, min(1.0, -hf_fci_stress)),
            max(-1.0, min(1.0, -0.5 * (inflation_pressure + rate_shock_score))),
            cred_health,
        ]
        dip_macro_health = sum(macro_health_parts) / len(macro_health_parts)
        dip_quality_score = round(dip_macro_health, 2)

        if dip_intensity < 0.15:
            rollover_status = "NONE"
        elif dip_macro_health >= 0.20:
            rollover_status = "BUYABLE BULL DIP"
        elif dip_macro_health <= -0.20:
            rollover_status = "BREAKDOWN RISK"
        else:
            rollover_status = "MIXED / WATCH DIP"

        sec_list = list((cfg.get("sector_groups") or {}).get("us") or cfg["sleeves"].get("sectors", {}).keys())
        sec_corr_21 = sector_pairwise_correlation_21d(prices, sec_list, dates, idx, lookback=21)
        capitulation_status = (
            "CAPITULATION (CORR-TO-1)" if (sec_corr_21 is not None and sec_corr_21 >= 0.75)
            else "ELEVATED COUPLING" if (sec_corr_21 is not None and sec_corr_21 >= 0.65)
            else "NORMAL DISPERSION"
        )

    asset_class_diagnostics: List[Dict[str, object]] = []
    if include_diagnostics:
        def _asset_diag(
            asset_id: str,
            label: str,
            ticker: str,
            macro_parts: List[float],
            iv_key: Optional[str],
            iv_label: str,
            iv_val: Optional[float],
            driver_note: str,
        ) -> Dict[str, object]:
            ser = prices.get(ticker, {})
            p_now = ser.get(dates[idx])
            v63 = downside_semi_volatility(ser, dates, idx, lookback=63)
            v21 = downside_semi_volatility(ser, dates, idx, lookback=21)
            rv21 = realized_volatility(ser, dates, idx, lookback=21)
            vrp_pts = None
            matched_iv_tickers = {"SPY", "EWC", "EWA", "GLD", "DBC"}
            vrp_status = "Yield-Vol Index" if iv_key == "MOVE" else ("No Matched IV" if ticker not in matched_iv_tickers else "N/A")
            if iv_val is not None and rv21 is not None and ticker in matched_iv_tickers:
                vrp_pts = round((iv_val ** 2) - ((rv21 * 100.0) ** 2), 1)
                vrp_status = (
                    "RICH FEAR PREMIUM" if vrp_pts >= 150.0
                    else "POSITIVE PREMIUM" if vrp_pts >= 0.0
                    else "INVERTED (STRESS)"
                )
            ma200 = None
            pct_vs_ma200 = None
            stretch_v = None
            signed_stretch_v = None
            if p_now is not None and idx >= 200:
                w200 = [ser.get(dates[j]) for j in range(idx - 199, idx + 1)]
                w200_v = [v for v in w200 if v is not None]
                if len(w200_v) >= 150:
                    ma200 = sum(w200_v) / len(w200_v)
                    if ma200 > 0:
                        pct_vs_ma200 = ((p_now / ma200) - 1.0) * 100.0
                        if v63 and v63 > 1e-4:
                            signed_stretch_v = ((p_now / ma200) - 1.0) / v63
                            stretch_v = max(0.0, signed_stretch_v)
            st_status = (
                "STRETCHED BULL" if (signed_stretch_v is not None and signed_stretch_v >= 0.75)
                else "MODERATE BULL" if (signed_stretch_v is not None and signed_stretch_v >= 0.35)
                else "DEEP BELOW MA200" if (signed_stretch_v is not None and signed_stretch_v <= -0.75)
                else "BELOW MA200" if (signed_stretch_v is not None and signed_stretch_v <= -0.35)
                else "NEAR MA200"
            )
            f_tr = vol_adjusted_trend_score(ser, dates, idx, windows=(21, 63), require_full_history=False)
            s_tr = vol_adjusted_trend_score(ser, dates, idx, windows=(126, 252), require_full_history=False)
            r_warn = ((s_tr - f_tr) * s_tr) if (f_tr is not None and s_tr is not None and s_tr > 0.0 and f_tr < s_tr) else 0.0
            r10 = _safe_return(ser, dates, idx, 10)
            dd63 = 0.0
            if p_now is not None and idx >= 63:
                w63 = [ser.get(dates[j]) for j in range(idx - 62, idx + 1)]
                hi63 = max((v for v in w63 if v is not None), default=None)
                if hi63 and hi63 > 0:
                    dd63 = max(0.0, 1.0 - (p_now / hi63))
            # Volatility-scaled dip thresholds (so low-vol bonds & high-vol commodities are on a fair footing)
            vol_scale = max(0.5, min(1.5, (v63 or 0.15) / 0.15))
            d10_c = max(0.0, min(1.0, (-(r10 or 0.0)) / (0.05 * vol_scale)))
            d63_c = max(0.0, min(1.0, dd63 / (0.08 * vol_scale)))
            rl_c = max(0.0, min(1.0, r_warn / 0.08))
            d_int = max(rl_c, 0.5 * d10_c + 0.5 * d63_c)
            dq = sum(macro_parts) / len(macro_parts) if macro_parts else 0.0
            dq = max(-1.0, min(1.0, dq))
            if d_int < 0.15:
                d_stat = "NO ACTIVE DIP"
            elif dq >= 0.20:
                d_stat = "BUYABLE BULL DIP"
            elif dq <= -0.20:
                d_stat = "BREAKDOWN RISK"
            else:
                d_stat = "MIXED / WATCH DIP"
            return {
                "id": asset_id,
                "label": label,
                "ticker": ticker,
                "price": round(p_now, 2) if p_now is not None else None,
                "pct_vs_ma200": round(pct_vs_ma200, 1) if pct_vs_ma200 is not None else None,
                "dd_63d_pct": round(-dd63 * 100.0, 1),
                "dn_vol_63d_pct": round(v63 * 100.0, 1) if v63 is not None else None,
                "dn_vol_21d_pct": round(v21 * 100.0, 1) if v21 is not None else None,
                "rv_21d_pct": round(rv21 * 100.0, 1) if rv21 is not None else None,
                "vrp_pts": vrp_pts,
                "vrp_status": vrp_status,
                "dip_intensity": round(d_int, 2),
                "dip_quality_score": round(dq, 2),
                "status": d_stat,
                "upside_stretch_vol": round(stretch_v, 2) if stretch_v is not None else None,
                "signed_stretch_vol": round(signed_stretch_v, 2) if signed_stretch_v is not None else None,
                "upside_stretch_status": st_status,
                "iv_key": iv_key,
                "iv_label": iv_label,
                "iv_value": round(iv_val, 2) if iv_val is not None else None,
                "driver_note": driver_note,
            }

        diag_map = regime["diagnostics"]
        vix_now = diag_map.get("VIX")
        gvz_now = macro.get("GVZCLS", {}).get(dates[idx])
        ovx_now = macro.get("OVXCLS", {}).get(dates[idx])
        move_now = macro.get("MOVE", {}).get(dates[idx])
        vixi_now = macro.get("VIXI", {}).get(dates[idx])
        axvi_now = macro.get("AXVI", {}).get(dates[idx])
        dfii10_chg = diag_map.get("DFII10_63D_CHG") or 0.0
        usd_63d = diag_map.get("USD_63D_PCT") or 0.0
        hyg_ief_pct_d = diag_map.get("HYG_IEF_63D_PCT")
        cred_h = max(-1.0, min(1.0, (hyg_ief_pct_d / 4.0))) if hyg_ief_pct_d is not None else 0.0

        # 1. US Equities (SPY) — exact validated formula
        eq_parts = [
            max(-1.0, min(1.0, -hf_fci_stress)),
            max(-1.0, min(1.0, -0.5 * (inflation_pressure + rate_shock_score))),
            cred_h,
        ]
        asset_class_diagnostics.append(_asset_diag(
            "equities", "US Equities", "SPY", eq_parts, "VIX", "^VIX (30d)", vix_now,
            "HF-FCI + Credit (HYG/IEF) + Rate Shock",
        ))

        # 1B. Canada Equities (EWC / TSX) — Pure Canadian Macro (BoC + StatCan + USD/CAD + VIXI)
        d_cur = dates[idx]
        boc10 = macro.get("BOC_10Y", {}).get(d_cur)
        boc10_63 = macro.get("BOC_10Y", {}).get(dates[idx - 63]) if idx >= 63 else None
        ca_rate_chg = (boc10 - boc10_63) if (boc10 is not None and boc10_63 is not None) else 0.0
        ca_cpi_trim = macro.get("BOC_CPI_TRIM", {}).get(d_cur)
        ca_cpi_h = max(-1.0, min(1.0, -(ca_cpi_trim - 2.0) / 1.5)) if ca_cpi_trim is not None else 0.0
        ca_parts = [
            max(-1.0, min(1.0, -ca_fci_stress)),
            max(-1.0, min(1.0, -ca_rate_chg / 0.50)),
            ca_cpi_h,
        ]
        asset_class_diagnostics.append(_asset_diag(
            "canada", "Canada (TSX)", "EWC", ca_parts, "VIXI", "VIXI (TSX 60 VIX)", vixi_now,
            "Pure CA-FCI + BoC GoC 10Y + StatCan CPI-Trim + VIXI",
        ))

        # 1C. Australia Equities (EWA / ASX) — Pure Australian Macro (RBA + ABS + AUD/USD + ^AXVI)
        abs_cpi_now = macro.get("ABS_CPI", {}).get(d_cur)
        abs_cpi_252 = macro.get("ABS_CPI", {}).get(dates[idx - 252]) if idx >= 252 else None
        au_cpi_yoy = (((abs_cpi_now / abs_cpi_252) - 1.0) * 100.0) if (abs_cpi_now and abs_cpi_252 and abs_cpi_252 > 0) else None
        au_cpi_h = max(-1.0, min(1.0, -(au_cpi_yoy - 2.5) / 2.0)) if au_cpi_yoy is not None else 0.0
        axvi_h = max(-1.0, min(1.0, -(axvi_now - 14.5) / 10.0)) if axvi_now is not None else 0.0
        au_parts = [
            max(-1.0, min(1.0, -au_fci_stress)),
            au_cpi_h,
            axvi_h,
        ]
        asset_class_diagnostics.append(_asset_diag(
            "australia", "Australia (ASX)", "EWA", au_parts, "AXVI", "^AXVI (ASX 200 VIX)", axvi_now,
            "Pure AU-FCI + RBA 10Y + ABS CPI/Unrate + ^AXVI",
        ))

        # 1D. Developed ex-US (EFA) & Emerging Markets (EEM)
        intl_parts = [
            max(-1.0, min(1.0, -hf_fci_stress)),
            max(-1.0, min(1.0, -usd_63d / 5.0)),
            cred_h,
        ]
        asset_class_diagnostics.append(_asset_diag(
            "efa", "Developed ex-US", "EFA", intl_parts, "VIX", "^VIX (Global)", vix_now,
            "Global HF-FCI + USD 63d + Credit",
        ))
        asset_class_diagnostics.append(_asset_diag(
            "eem", "Emerging Markets", "EEM", intl_parts, "VIX", "^VIX (Global)", vix_now,
            "Global HF-FCI + USD 63d + Credit",
        ))

        # 2. Gold (GLD) — Real Yields + USD + Gold VIX (^GVZ)
        gvz_health = max(-1.0, min(1.0, -(gvz_now - 18.0) / 14.0)) if gvz_now is not None else 0.0
        gold_parts = [
            max(-1.0, min(1.0, -dfii10_chg / 0.50)),
            max(-1.0, min(1.0, -usd_63d / 5.0)),
            gvz_health,
        ]
        asset_class_diagnostics.append(_asset_diag(
            "gold", "Gold", "GLD", gold_parts, "GVZ", "^GVZ (Gold VIX)", gvz_now,
            "Δ10Y Real Yield + USD 63d + Gold VIX (^GVZ)",
        ))

        # 3. Commodities (DBC) — USD + Global Credit/Demand + Inflation + Oil VIX (^OVX)
        ovx_health = max(-1.0, min(1.0, -(ovx_now - 32.0) / 22.0)) if ovx_now is not None else 0.0
        comm_parts = [
            max(-1.0, min(1.0, -usd_63d / 5.0)),
            max(-1.0, min(1.0, -hf_fci_stress)),
            max(-1.0, min(1.0, 0.5 * inflation_pressure + 0.5 * ovx_health)),
        ]
        asset_class_diagnostics.append(_asset_diag(
            "commodities", "Commodities", "DBC", comm_parts, "OVX", "^OVX (Oil VIX)", ovx_now,
            "USD 63d + HF-FCI Demand + Inflation + ^OVX",
        ))

        # 4. Sovereign Bonds (IEF 7-10Y & TLT 20Y+) — Rate Shock + Inflation + MOVE Index
        move_health = max(-1.0, min(1.0, -(move_now - 90.0) / 38.0)) if move_now is not None else 0.0
        bond_parts = [
            max(-1.0, min(1.0, -rate_shock_score)),
            max(-1.0, min(1.0, -inflation_pressure)),
            move_health,
        ]
        asset_class_diagnostics.append(_asset_diag(
            "ief", "Int. Treasuries (7-10Y)", "IEF", bond_parts, "MOVE", "^MOVE (Bond VIX)", move_now,
            "Rate Shock + 4-Ch Inflation + ^MOVE",
        ))
        asset_class_diagnostics.append(_asset_diag(
            "bonds", "Long Treasuries (20Y+)", "TLT", bond_parts, "MOVE", "^MOVE (Bond VIX)", move_now,
            "Rate Shock + 4-Ch Inflation + ^MOVE",
        ))

        # 5. Corporate Credit (LQD IG & HYG HY) — HF-FCI + HYG/IEF Spread + 0.5x Rate Shock
        credit_parts = [
            max(-1.0, min(1.0, -hf_fci_stress)),
            cred_h,
            max(-1.0, min(1.0, -0.5 * rate_shock_score)),
        ]
        asset_class_diagnostics.append(_asset_diag(
            "lqd", "IG Corp Credit", "LQD", credit_parts, "VIX", "^VIX (Equity/Credit)", vix_now,
            "HF-FCI + HYG/IEF Spread + 0.5×Rate Shock",
        ))
        asset_class_diagnostics.append(_asset_diag(
            "credit", "HY Corp Credit", "HYG", credit_parts, "VIX", "^VIX (Equity/Credit)", vix_now,
            "HF-FCI + HYG/IEF Spread + 0.5×Rate Shock",
        ))
        for _r in asset_class_diagnostics:
            _r["group"] = "core"

        # 6. Per-Region Styles & Sectors (each paired with its own region's macro parts & implied vol)
        reg_macro_cfg = {
            "us":   (eq_parts,   "VIX",  "^VIX (US 30d)",         vix_now,  "US Financial Conditions + Credit + Rate Shock"),
            "ca":   (ca_parts,   "VIXI", "VIXI (TSX 60 VIX)",     vixi_now, "Canada Financial Conditions + BoC 10Y + CPI-Trim"),
            "au":   (au_parts,   "AXVI", "^AXVI (ASX 200 VIX)",   axvi_now, "Australia Financial Conditions + RBA 10Y + ^AXVI"),
            "intl": (intl_parts, "VIX",  "^VIX (Global)",         vix_now,  "Global Financial Conditions + US Dollar + Credit"),
        }
        style_names = cfg["sleeves"].get("equity_factors", {})
        for reg_k, t_list in (cfg.get("style_groups") or {}).items():
            m_parts, iv_k, iv_lbl, iv_v, d_note = reg_macro_cfg.get(reg_k, reg_macro_cfg["us"])
            for tk in t_list:
                if tk in prices:
                    row = _asset_diag(
                        f"style_{reg_k}_{tk}", style_names.get(tk, tk), tk, m_parts, iv_k, iv_lbl, iv_v, d_note
                    )
                    row["group"] = f"style_{reg_k}"
                    asset_class_diagnostics.append(row)

        sector_names = cfg["sleeves"].get("sectors", {})
        for reg_k, t_list in (cfg.get("sector_groups") or {}).items():
            m_parts, iv_k, iv_lbl, iv_v, d_note = reg_macro_cfg.get(reg_k, reg_macro_cfg["us"])
            for tk in t_list:
                if tk in prices:
                    row = _asset_diag(
                        f"sector_{reg_k}_{tk}", sector_names.get(tk, tk), tk, m_parts, iv_k, iv_lbl, iv_v, d_note
                    )
                    row["group"] = f"sector_{reg_k}"
                    asset_class_diagnostics.append(row)

    target_spy_vol = 0.15
    # Pure long-only (0% to 100%) vol scaling with zero artificial floor
    raw_vol_scalar = min(1.0, max(0.0, target_spy_vol / max(0.01, layered_vol)))
    # Daily unrevised High-Frequency Credit/Liquidity + Rate-Shock + ER_63d Complacency penalty
    hf_fci_penalty = max(0.0, hf_fci_stress) * 0.35
    rate_penalty = max(0.0, rate_shock_score - 0.35) * 0.45
    vol_regime_label = (
        "High-Vol / Tight Conditions" if (vol_ratio > 1.35 or layered_vol > 0.24 or hf_fci_stress > 0.35 or rate_shock_score >= 0.70)
        else "Stretched / Complacent Melt-Up" if (er_complacency_penalty >= 0.05)
        else "Low-Vol / Loose Conditions" if (layered_vol < 0.12 and hf_fci_stress < -0.20 and rate_shock_score < 0.30)
        else "Normal Vol / Conditions"
    )
    vol_corr_state = {
        "label": vol_regime_label,
        "spy_vol_21d_pct": round((spy_vol_21 or 0.0) * 100.0, 2),
        "spy_dn_vol_63d_pct": round((spy_dn_vol_63 or 0.0) * 100.0, 2),
        "spy_vol_126d_pct": round((spy_vol_126 or 0.0) * 100.0, 2),
        "vol_ratio_21_126": round(vol_ratio, 3),
        "er_63d": round(er_63d, 3) if er_63d is not None else None,
        "er_complacency_penalty": round(er_complacency_penalty, 3),
        "upside_stretch_vol": round(upside_stretch_vol, 2) if upside_stretch_vol is not None else None,
        "upside_stretch_status": upside_stretch_status,
        "rollover_warn": round(rollover_warn, 3),
        "dip_quality_score": dip_quality_score,
        "dip_intensity": round(dip_intensity, 2),
        "rollover_status": rollover_status,
        "sector_corr_21d": round(sec_corr_21, 3) if sec_corr_21 is not None else None,
        "capitulation_status": capitulation_status,
        "asset_class_diagnostics": asset_class_diagnostics,
        "hf_fci_stress": round(hf_fci_stress, 3),
        "ca_fci_stress": round(ca_fci_stress, 3),
        "au_fci_stress": round(au_fci_stress, 3),
        "rate_shock_score": round(rate_shock_score, 3),
        "risk_budget_scalar": round(max(0.0, raw_vol_scalar - hf_fci_penalty - rate_penalty - er_complacency_penalty), 3),
    }

    broad_tickers = list(cfg["sleeves"]["broad_multi_asset"].keys())
    style_tickers = list(cfg["sleeves"]["equity_factors"].keys())
    sector_tickers = list(cfg["sleeves"].get("sectors", {}).keys())
    region_tickers = list(cfg["sleeves"]["regional_tilts"].keys())
    all_tickers = sorted(set(broad_tickers) | set(style_tickers) | set(sector_tickers) | set(region_tickers))

    trend_scores: Dict[str, float] = {}
    vols: Dict[str, float] = {}
    vol_floors: Dict[str, float] = {}
    cash_hurdle: Dict[str, float] = {}
    shy_series = prices.get("SHY", {})

    for t in all_tickers:
        if t not in prices:
            continue
        s = vol_adjusted_trend_score(prices[t], dates, idx, windows=trend_windows, require_full_history=True)
        v = downside_semi_volatility(prices[t], dates, idx, lookback=63)
        ex = compute_cash_hurdle_excess(prices[t], shy_series, dates, idx, windows=trend_windows) if t != "SHY" else 0.0
        if s is not None:
            trend_scores[t] = s
        if v is not None:
            vols[t] = v
            vf = rolling_downside_vol_p5(prices[t], dates, idx, vol_lookback=63, window_days=2520, step=63)
            if vf is not None:
                vol_floors[t] = vf
        if ex is not None:
            cash_hurdle[t] = ex

    # 100% DATA-BACKED EMPIRICAL MACRO-CONDITIONAL FORWARD ESTIMATION (strictly completed windows <= idx)
    est = empirical_estimator or build_empirical_estimator(dates[: idx + 1], prices, macro)
    current_macro_vec = (growth_score, risk_score, inflation_pressure, rate_shock_score)
    emp_stats = est.estimate_at_index(idx, current_macro_vec, [t for t in all_tickers if t in trend_scores])

    # Attach individual, unblended lenses (Trend/Cash-Hurdle & 4D Empirical Macro Kernel) to EVERY Context row
    # AND replace Style/Sector Dip Quality with Option C: 100% Own Excess 4D Macro Kernel (0% parent macro, 0 hardcoded weights)
    if include_diagnostics and asset_class_diagnostics:
        sub_tks = sorted({str(r["ticker"]) for r in asset_class_diagnostics if str(r.get("group") or "core") != "core"})
        k_hist_map: Dict[str, List[float]] = {tk: [] for tk in sub_tks}
        if sub_tks and getattr(est, "samples", None):
            for end_i, m_vec_s, _, _ in est.samples:
                if end_i > idx:
                    break
                st_hist = est.estimate_at_index(end_i, m_vec_s, sub_tks)
                for tk in sub_tks:
                    if st_hist.get(tk, {}).get("eff_samples", 0.0) > 1.0:
                        k_hist_map[tk].append(float(st_hist[tk]["score"]))

        for row in asset_class_diagnostics:
            tk = str(row["ticker"])
            st_emp = emp_stats.get(tk, {})
            emp_s = max(-1.0, min(1.0, float(st_emp.get("score", 0.0))))
            ch_ex = cash_hurdle.get(tk)
            tr_s = trend_scores.get(tk)
            row["cash_hurdle_pct"] = round(ch_ex * 100.0, 1) if ch_ex is not None else None
            row["cash_hurdle_pass"] = (ch_ex > 0.0) if ch_ex is not None else None
            row["trend_score"] = round(tr_s, 2) if tr_s is not None else None
            row["kernel_score"] = round(emp_s, 2)
            row["kernel_exp_ann_pct"] = st_emp.get("exp_excess_ann_pct")
            row["kernel_neff"] = st_emp.get("eff_samples")

            if str(row.get("group") or "core") != "core":
                hist_vals = k_hist_map.get(tk, [])
                if len(hist_vals) >= 10:
                    k_mean = sum(hist_vals) / len(hist_vals)
                    k_sd = math.sqrt(sum((x - k_mean) ** 2 for x in hist_vals) / max(1, len(hist_vals) - 1))
                    k_excess = max(-1.0, min(1.0, (emp_s - k_mean) / max(0.15, 2.0 * k_sd)))
                else:
                    k_mean = 0.0
                    k_excess = emp_s
                d_int = float(row.get("dip_intensity") or 0.0)
                row["dip_quality_score"] = round(k_excess, 2)
                row["status"] = (
                    "NO ACTIVE DIP" if d_int < 0.15
                    else "BUYABLE BULL DIP" if k_excess >= 0.20
                    else "BREAKDOWN RISK" if k_excess <= -0.20
                    else "MIXED / WATCH DIP"
                )
                row["driver_note"] = f"Own Excess 4D Kernel ({emp_s:+.2f} vs {k_mean:+.2f} hist mean)"

    # Blend 55% live volatility-adjusted trend + 45% empirical macro-conditional forward Sortino score
    # ZERO hardcoded business-cycle asset/sector/style assumptions!
    macro_scores: Dict[str, float] = {}
    for t in set(broad_tickers) | set(region_tickers):
        if t not in trend_scores:
            continue
        emp_s = emp_stats.get(t, {}).get("score", 0.0)
        macro_scores[t] = max(-1.0, min(1.0, 0.55 * trend_scores[t] + 0.45 * emp_s))

    region_raw = {t: macro_scores[t] for t in region_tickers if t in macro_scores}
    region_relative = cross_sectional_zscores(region_raw)

    style_scores: Dict[str, float] = {}
    for t in style_tickers:
        if t not in trend_scores:
            continue
        emp_s = emp_stats.get(t, {}).get("score", 0.0)
        style_scores[t] = max(-1.0, min(1.0, 0.55 * trend_scores[t] + 0.45 * emp_s))

    # Rank each region's Style group INDEPENDENTLY (never cross-ranked across regions)
    style_groups = cfg.get("style_groups") or {"us": style_tickers}
    style_relative: Dict[str, float] = {}
    style_by_region: Dict[str, dict] = {}
    style_eligible: List[str] = []
    for reg_key, grp_tickers in style_groups.items():
        grp_scores = {t: style_scores[t] for t in grp_tickers if t in style_scores}
        grp_rel = cross_sectional_zscores(grp_scores)
        grp_picks = [
            t for t, _ in sorted(grp_rel.items(), key=lambda kv: -kv[1])
            if grp_rel[t] > 0.10 and cash_hurdle.get(t, -1.0) > 0.0
        ]
        style_relative.update(grp_rel)
        style_eligible.extend(grp_picks)
        style_by_region[reg_key] = {
            "scores": {k: round(v, 4) for k, v in grp_scores.items()},
            "relative": {k: round(v, 4) for k, v in grp_rel.items()},
            "top_picks": grp_picks,
        }

    sector_scores: Dict[str, float] = {}
    for t in sector_tickers:
        if t not in trend_scores:
            continue
        emp_s = emp_stats.get(t, {}).get("score", 0.0)
        sector_scores[t] = max(-1.0, min(1.0, 0.55 * trend_scores[t] + 0.45 * emp_s))

    # Rank each region's Sector group INDEPENDENTLY (US, Canada TSX, Australia ASX)
    sector_groups = cfg.get("sector_groups") or {"us": sector_tickers}
    sector_relative: Dict[str, float] = {}
    sector_by_region: Dict[str, dict] = {}
    sector_eligible: List[str] = []
    for reg_key, grp_tickers in sector_groups.items():
        grp_scores = {t: sector_scores[t] for t in grp_tickers if t in sector_scores}
        grp_rel = cross_sectional_zscores(grp_scores)
        grp_picks = [
            t for t, _ in sorted(grp_rel.items(), key=lambda kv: -kv[1])
            if grp_rel[t] > 0.10 and cash_hurdle.get(t, -1.0) > 0.0
        ]
        sector_relative.update(grp_rel)
        sector_eligible.extend(grp_picks)
        sector_by_region[reg_key] = {
            "scores": {k: round(v, 4) for k, v in grp_scores.items()},
            "relative": {k: round(v, 4) for k, v in grp_rel.items()},
            "top_picks": grp_picks,
        }

    composite_scores = {}
    composite_scores.update(macro_scores)
    composite_scores.update(style_scores)
    composite_scores.update(sector_scores)

    available_tickers = sorted(t for t in all_tickers if t in prices and dates[idx] in prices[t])

    return {
        "date": dates[idx],
        "available_tickers": available_tickers,
        "regime": regime,
        "trend_scores": {k: round(v, 4) for k, v in trend_scores.items()},
        "empirical_macro_stats": emp_stats,
        "composite_scores": {k: round(v, 4) for k, v in composite_scores.items()},
        "cash_hurdle_excess": {k: round(v, 4) for k, v in cash_hurdle.items()},
        "factor_tilts": {k: round(v, 4) for k, v in style_relative.items()},
        "sector_tilts": {k: round(v, 4) for k, v in sector_relative.items()},
        "regional_tilts": {k: round(v, 4) for k, v in region_relative.items()},
        "realized_vol_63d": {k: round(v, 4) for k, v in vols.items()},
        "vol_floor_p5_10y": {k: round(v, 4) for k, v in vol_floors.items()},
        "filters": {
            "macro": {
                "scores": {k: round(v, 4) for k, v in macro_scores.items()},
                "regional_tilts": {k: round(v, 4) for k, v in region_relative.items()},
            },
            "style": {
                "scores": {k: round(v, 4) for k, v in style_scores.items()},
                "relative": {k: round(v, 4) for k, v in style_relative.items()},
                "top_picks": style_eligible,
                "by_region": style_by_region,
            },
            "sector": {
                "scores": {k: round(v, 4) for k, v in sector_scores.items()},
                "relative": {k: round(v, 4) for k, v in sector_relative.items()},
                "top_picks": sector_eligible,
                "by_region": sector_by_region,
            },
            "vol_corr": vol_corr_state,
        },
    }
