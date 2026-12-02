"""Point-in-Time Empirical Macro-Conditional Forward-Return Estimator (Nadaraya-Watson Kernel).

Replaces hardcoded business-cycle rules ("buy XLV in Risk-Off", "buy XLE in Inflation")
with 100% data-backed empirical estimation using strictly completed historical forward
windows ending on or before `idx` (zero lookahead bias).

Method:
  - Precomputes a lightweight table of non-overlapping monthly macro state vectors
    m_s = (growth_s, risk_s, inflation_s, rate_shock_s) and their
    realized forward H-day returns R_{i, s -> s+H}.
  - At any query index `idx`, uses ONLY samples where `s + H <= idx` (completed before `idx`).
  - Weights each past completed period by Gaussian kernel similarity to today's macro state:
      w_s = exp(-||m_idx - m_s||^2 / (2 * bandwidth^2))
  - Computes empirical similarity-weighted forward excess return vs SHY and downside
    semi-deviation, shrunk toward 0 by effective sample size N_eff / (N_eff + prior_n)
    to prevent small-sample overfitting.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple


class EmpiricalMacroEstimator:
    """Strictly causal, point-in-time kernel estimator of macro-conditional forward returns."""

    def __init__(
        self,
        dates: List[str],
        prices: Dict[str, Dict[str, float]],
        macro_vectors: Dict[int, Tuple[float, float, float, float]],
        horizon_days: int = 21,
        step_days: int = 21,
        bandwidth: float = 0.55,
        prior_n: float = 12.0,
    ) -> None:
        self.horizon_days = horizon_days
        self.bandwidth = bandwidth
        self.prior_n = prior_n

        # Store completed non-overlapping samples: (end_idx, m_vec, fwd_rets_dict, shy_fwd_ret)
        self.samples: List[Tuple[int, Tuple[float, float, float, float], Dict[str, float], float]] = []
        shy_series = prices.get("SHY", {})
        tickers = list(prices.keys())

        n = len(dates)
        for s in range(255, n - horizon_days, step_days):
            m_vec = macro_vectors.get(s)
            if m_vec is None:
                continue
            d0 = dates[s]
            d1 = dates[s + horizon_days]

            shy0, shy1 = shy_series.get(d0), shy_series.get(d1)
            shy_ret = ((shy1 / shy0) - 1.0) if (shy0 and shy1 and shy0 > 0) else 0.0

            fwd_rets: Dict[str, float] = {}
            for t in tickers:
                p0 = prices[t].get(d0)
                p1 = prices[t].get(d1)
                if p0 and p1 and p0 > 0:
                    fwd_rets[t] = (p1 / p0) - 1.0

            self.samples.append((s + horizon_days, m_vec, fwd_rets, shy_ret))

    def estimate_at_index(
        self,
        idx: int,
        current_macro_vec: Tuple[float, float, float, float],
        tickers: List[str],
    ) -> Dict[str, Dict[str, float]]:
        """Return empirical macro-conditional forward stats using strictly samples with end_idx <= idx."""
        two_bw_sq = 2.0 * (self.bandwidth ** 2)
        g0, r0, i0, c0 = current_macro_vec

        # Accumulate weighted forward excess returns & downside semi-variance per ticker
        w_sum: Dict[str, float] = {t: 0.0 for t in tickers}
        w_sq_sum: Dict[str, float] = {t: 0.0 for t in tickers}
        ex_sum: Dict[str, float] = {t: 0.0 for t in tickers}
        dn_sq_sum: Dict[str, float] = {t: 0.0 for t in tickers}

        for end_idx, (g1, r1, i1, c1), fwd_rets, shy_ret in self.samples:
            if end_idx > idx:
                break  # Strictly causal: stop before any future-overlapping window!
            dist_sq = (g0 - g1) ** 2 + (r0 - r1) ** 2 + (i0 - i1) ** 2 + (c0 - c1) ** 2
            w = math.exp(-dist_sq / two_bw_sq)
            if w < 1e-4:
                continue

            for t in tickers:
                ret = fwd_rets.get(t)
                if ret is None:
                    continue
                ex = ret - shy_ret
                w_sum[t] += w
                w_sq_sum[t] += w * w
                ex_sum[t] += w * ex
                dn = min(0.0, ret)
                dn_sq_sum[t] += w * (dn * dn)

        results: Dict[str, Dict[str, float]] = {}
        for t in tickers:
            ws = w_sum[t]
            if ws <= 1e-6:
                results[t] = {
                    "score": 0.0,
                    "exp_excess_ann_pct": 0.0,
                    "downside_vol_ann_pct": 0.0,
                    "eff_samples": 0.0,
                }
                continue

            # Kish effective sample size for kernel weights
            n_eff = (ws * ws) / max(1e-12, w_sq_sum[t])
            mean_ex_h = ex_sum[t] / ws
            dn_semi_h = math.sqrt(dn_sq_sum[t] / ws)

            ann_factor = 252.0 / self.horizon_days
            exp_excess_ann = mean_ex_h * ann_factor
            dn_vol_ann = dn_semi_h * math.sqrt(ann_factor)

            # Empirical Bayes shrinkage toward 0 when effective historical sample is small
            shrink = n_eff / (n_eff + self.prior_n)
            raw_sortino = exp_excess_ann / max(0.04, dn_vol_ann)
            score = shrink * math.tanh(raw_sortino / 1.5)

            results[t] = {
                "score": round(max(-1.0, min(1.0, score)), 4),
                "exp_excess_ann_pct": round(exp_excess_ann * 100.0, 2),
                "downside_vol_ann_pct": round(dn_vol_ann * 100.0, 2),
                "eff_samples": round(n_eff, 1),
            }
        return results
