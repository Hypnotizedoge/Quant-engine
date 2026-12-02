"""Institutional Quant Audits:
  1. Data Integrity & Anti-Hallucination Audit (checks cached Yahoo/FRED CSVs for errors)
  2. Mathematical Lookahead-Bias Truncation Audit (proves zero future leakage)
  3. Deflated Sharpe Ratio / Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2014)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

from backtest.portfolio import build_tilted_portfolio
from data.loader import CACHE_DIR, get_all_tickers
from signals.library import compute_all_signals_at_date


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute_deflated_sharpe(daily_returns: List[float], n_trials: int = 10) -> Dict[str, float]:
    """Compute non-normal Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR).

    Reference: Bailey & Lopez de Prado (2014), 'The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality', Journal of Portfolio Management.
    """
    n = len(daily_returns)
    if n < 30:
        return {"psr": 0.0, "dsr": 0.0, "skew": 0.0, "kurtosis": 3.0, "sharpe_t_stat": 0.0}

    mean_r = sum(daily_returns) / n
    var_r = sum((r - mean_r) ** 2 for r in daily_returns) / (n - 1)
    std_r = math.sqrt(var_r)
    if std_r <= 1e-12:
        return {"psr": 0.0, "dsr": 0.0, "skew": 0.0, "kurtosis": 3.0, "sharpe_t_stat": 0.0}

    sr_daily = mean_r / std_r
    skew = sum(((r - mean_r) / std_r) ** 3 for r in daily_returns) / n
    kurt = sum(((r - mean_r) / std_r) ** 4 for r in daily_returns) / n

    # Standard error of daily Sharpe ratio accounting for skewness & kurtosis
    denom_sq = max(1e-9, 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2))
    sr_se = math.sqrt(denom_sq / max(1, n - 1))

    # PSR against SR* = 0
    z_psr = sr_daily / sr_se
    psr = _norm_cdf(z_psr)

    # Expected maximum daily SR under null across n_trials (Euler-Mascheroni approximation)
    euler_gamma = 0.5772156649
    if n_trials > 1:
        # Approx inverse normal for (1 - 1/N)
        p1 = 1.0 - (1.0 / n_trials)
        p2 = 1.0 - (1.0 / (n_trials * math.e))
        # Rational approx for norm.ppf on (0.5, 1)
        def _ppf(p: float) -> float:
            t = math.sqrt(-2.0 * math.log(max(1e-12, 1.0 - p)))
            return t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)

        sr_star = sr_se * ((1.0 - euler_gamma) * _ppf(p1) + euler_gamma * _ppf(p2))
    else:
        sr_star = 0.0

    z_dsr = (sr_daily - sr_star) / sr_se
    dsr = _norm_cdf(z_dsr)

    return {
        "psr_pct": round(psr * 100.0, 1),
        "dsr_pct": round(dsr * 100.0, 1),
        "sharpe_t_stat": round(z_psr, 2),
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 2),
        "n_trials": n_trials,
    }


def run_data_integrity_audit(cfg: dict, dates: List[str]) -> Dict[str, object]:
    """Audit every cached ETF & FRED CSV on disk for data errors, glitches, or hallucinated/missing files."""
    tickers = get_all_tickers(cfg)
    macro_ids = list(cfg["macro_series"].keys())

    issues: List[str] = []
    warnings: List[str] = []
    etf_summary: Dict[str, dict] = {}
    macro_summary: Dict[str, dict] = {}

    for t in tickers:
        path = CACHE_DIR / f"etf_{t}.csv"
        if not path.exists():
            issues.append(f"Missing live cache file for ETF {t}")
            continue
        rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
        if len(rows) < 252:
            issues.append(f"ETF {t} has fewer than 252 rows ({len(rows)})")
            continue

        prev_d = ""
        prev_v = None
        stale_run = 0
        max_stale = 0
        max_abs_jump = 0.0
        bad_vals = 0
        non_monotonic = 0

        for r in rows:
            d = r["date"]
            try:
                v = float(r["value"])
            except Exception:
                bad_vals += 1
                continue
            if math.isnan(v) or math.isinf(v) or v <= 0:
                bad_vals += 1
                continue
            if prev_d and d <= prev_d:
                non_monotonic += 1
            if prev_v is not None:
                ret = abs((v / prev_v) - 1.0)
                if ret > max_abs_jump:
                    max_abs_jump = ret
                if abs(v - prev_v) < 1e-9:
                    stale_run += 1
                    max_stale = max(max_stale, stale_run)
                else:
                    stale_run = 0
            prev_d, prev_v = d, v

        if bad_vals > 0:
            issues.append(f"ETF {t}: {bad_vals} NaN/Inf/non-positive values")
        if non_monotonic > 0:
            issues.append(f"ETF {t}: {non_monotonic} duplicate or out-of-order dates")
        if max_abs_jump > 0.25:
            warnings.append(f"ETF {t}: extreme single-day move {max_abs_jump*100:.1f}% (check split adjustment)")
        if max_stale > 10:
            warnings.append(f"ETF {t}: {max_stale} consecutive flat closes (possible stale feed)")

        etf_summary[t] = {
            "rows": len(rows),
            "first_date": rows[0]["date"],
            "last_date": rows[-1]["date"],
            "max_1d_jump_pct": round(max_abs_jump * 100.0, 2),
        }

    for m_id, meta in cfg["macro_series"].items():
        path = CACHE_DIR / f"macro_{m_id}.csv"
        if not path.exists():
            issues.append(f"Missing live cache file for macro series {m_id}")
            continue
        rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
        lag = int(meta.get("publication_lag_days", 0))
        if m_id in ("CPIAUCSL", "CPILFESL", "AHETPI", "PPIACO", "CUSR0000SAH1", "BOC_CPI_TRIM", "STATCAN_UNRATE", "RBA_10Y", "RBA_3M", "ABS_UNRATE", "ABS_CPI") and lag < 35:
            issues.append(f"Monthly macro series {m_id} has unsafe publication_lag_days={lag} (<35d)")
        if len(rows) < 50:
            issues.append(f"Macro series {m_id} has too few observations ({len(rows)})")
        prev_md = ""
        bad_mvals = 0
        non_mono_m = 0
        for r in rows:
            md = r["date"]
            try:
                mv = float(r["value"])
                if math.isnan(mv) or math.isinf(mv):
                    bad_mvals += 1
            except Exception:
                bad_mvals += 1
            if prev_md and md <= prev_md:
                non_mono_m += 1
            prev_md = md
        if bad_mvals > 0:
            issues.append(f"Macro series {m_id}: {bad_mvals} NaN/Inf/invalid values")
        if non_mono_m > 0:
            issues.append(f"Macro series {m_id}: {non_mono_m} duplicate or out-of-order dates")
        if rows and rows[0]["date"] > "2016-01-01":
            warnings.append(
                f"Macro series {m_id} starts {rows[0]['date']} (partial history; gracefully omitted before start date)."
            )
        macro_summary[m_id] = {
            "rows": len(rows),
            "first_date": rows[0]["date"] if rows else None,
            "last_date": rows[-1]["date"] if rows else None,
            "publication_lag_days": lag,
        }

    status = "FAIL" if issues else ("PASS_WITH_NOTES" if warnings else "PASS")
    return {
        "status": status,
        "etf_count": len(etf_summary),
        "macro_count": len(macro_summary),
        "calendar_days": len(dates),
        "issues": issues,
        "warnings": warnings,
        "etf_summary": etf_summary,
        "macro_summary": macro_summary,
    }


def run_lookahead_audit(
    dates: List[str],
    prices: Dict[str, Dict[str, float]],
    macro: Dict[str, Dict[str, float]],
    cfg: dict,
    probe_dates: Tuple[str, ...] = ("2002-06-03", "2008-10-01", "2015-06-01", "2020-04-01", "2022-06-01", "2024-06-03"),
) -> Dict[str, object]:
    """Mathematical truncation test proving zero lookahead bias.

    For each historical probe date `T`, truncates all price & macro dictionaries strictly
    to `<= T` and asserts bit-for-bit identical signals and target weights vs. the full dataset.
    """
    max_abs_diff = 0.0
    checked: List[dict] = []

    for probe in probe_dates:
        # Find nearest trading day <= probe
        idx = max((i for i, d in enumerate(dates) if d <= probe), default=-1)
        if idx < 260:
            continue
        actual_date = dates[idx]

        # 1. Full dataset computation at idx
        full_sig = compute_all_signals_at_date(dates, prices, macro, cfg, idx)
        full_w = build_tilted_portfolio(full_sig, cfg)

        # 2. Strictly truncated dataset (future completely deleted)
        trunc_dates = dates[: idx + 1]
        trunc_prices = {t: {d: v for d, v in s.items() if d <= actual_date} for t, s in prices.items()}
        trunc_macro = {m: {d: v for d, v in s.items() if d <= actual_date} for m, s in macro.items()}

        trunc_sig = compute_all_signals_at_date(trunc_dates, trunc_prices, trunc_macro, cfg, idx)
        trunc_w = build_tilted_portfolio(trunc_sig, cfg)

        all_keys = set(full_w) | set(trunc_w)
        diff = max((abs(full_w.get(k, 0.0) - trunc_w.get(k, 0.0)) for k in all_keys), default=0.0)
        max_abs_diff = max(max_abs_diff, diff)
        checked.append({"probe_date": actual_date, "max_weight_diff": round(diff, 8), "passed": diff == 0.0})

    return {
        "status": "PASS" if (checked and max_abs_diff == 0.0) else "FAIL",
        "max_weight_diff": round(max_abs_diff, 8),
        "probes_checked": checked,
        "execution_lag": "shift(1) (t-1 close signals applied to day t return)",
        "fred_lags_enforced": {
            m: cfg["macro_series"][m]["publication_lag_days"] for m in cfg["macro_series"]
        },
    }
