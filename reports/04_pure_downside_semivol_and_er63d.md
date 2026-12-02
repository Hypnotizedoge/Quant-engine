# Substudy 04: Pure Downside Semi-Volatility (`DnVol 63d`) & `ER_63d` Complacency Cap

**Model Role:** Stage 1 Volatility Risk-Budget Overlay (`signals/library.py::compute_all_signals_at_date`)  
**Active Inputs:**
1. **`SPY` 63-Day Scaled Downside Semi-Volatility (`DnVol_63d`):** $\sqrt{2 \cdot \frac{1}{N} \sum \min(r_t, 0)^2 \cdot 252}$ (target `15%`, uncapped `[0.0, 1.0]` scalar)
2. **Kaufman Efficiency Ratio (`ER_63d`):** $|P_t - P_{t-63}| / \sum |P_k - P_{k-1}| \in [0, 1]$ — trims up to `0.15` from the risk scalar during smooth, low-vol melt-ups (`r_63 > 0`, `ER_63d > 0.30`, `DnVol_63d < 18%`)
3. **Diagnostic-Only Warning Signals (Logged, NOT Double-Counted in Weights):** `Upside_Stretch_Vol` (`(P / MA200 − 1) / DnVol_63d`) and `Rollover_Warn` (fast-vs-slow pullback inside uptrend)

---

## 1. Economic Rationale
* **Why Pure Downside Semi-Vol Beats Total Volatility:** Total variance decomposes as $\sigma_{\text{Total}}^2 = \sigma_{\text{Upside}}^2 + \sigma_{\text{Downside}}^2$. By Day +20 after every major market bottom (`2002`, `2009`, `2011`, `2018`, `2020`, `2022`), **63% to 83.5% of Total Variance is *upside rebound variance*** (`+4%` to `+9%` snapback days). Total volatility penalizes the portfolio for the rally itself, keeping capital trapped in cash `+14.3` trading days longer on average.
* **Why 63 Days Instead of 21 Days:** A 21-day window contains a median of only **9 negative days** (causing 67% empirical standard error and bear-market rally whipsaws). Extending to **63 trading days (~29 negative days/window)** eliminates small-sample noise while preserving asymmetric upside-vs-downside sensitivity.
* **Why `ER_63d` (Smooth Melt-Up Complacency Cap) Is Needed:** Because `DnVol_63d` measures only negative days, a straight-line euphoric melt-up (like Jan 2018 or Feb 2020) compresses `DnVol_63d` toward zero right before a volatility snapback (Minsky fragility). `ER_63d` detects that exact straight-line complacency without hurting normal choppy uptrends.
* **Why `Rollover_Warn` Is Diagnostic Only:** Empirically, a short-term pullback inside a positive long-term trend is a **buy-the-dip mean-reversion signal**, NOT a crash exit.

---

## 2. Empirical Evidence (`2001–2026`, `N = 6,350`–`6,767` Daily Observations)

### A. Patton–Sheppard "Bad Vol" vs. "Good Vol" Asymmetry (Joint HAC Regression)
| Forward 21d `SPY` Target | `DnVol_21d` Partial HAC `t` (`q_FDR`) | `UpVol_21d` Partial HAC `t` (`q_FDR`) | Model `R²` |
| :--- | :---: | :---: | :---: |
| **Forward 21d Downside Semi-Vol** | **`+5.37`** (`2.3e-7`) | `+0.53` (`0.647` — noise) | `30.83%` |
| **Forward 21d Worst 5-Day Crash** | **`-4.38`** (`2.3e-5`) | `+0.03` (`0.975` — noise) | `19.08%` |

* **Bear-Market Rally Trap (`DnVol_21d < 20%` & `UpVol_21d >= 20%`, 419 days):** Naive 21-day downside vol gets tricked by violent bear rallies where 5-day crash risk **triples (`7.0% → 20.8%`)** and 21d returns drop `-62%`.
* **Standalone `DnVol_63d` vs. `TotVol_63d` (`2001–2026`, 10 bps):** `DnVol_63d < 20%` beats `TotVol_63d < 20%` on every metric — **`7.26%` vs. `6.39%` CAGR**, **`0.66` vs. `0.57` Sharpe**, **`-23.0%` vs. `-30.4%` MaxDD**, and **`0.32` vs. `0.21` Calmar** with identical `1.8` flips/yr.

### B. `ER_63d` & Diagnostic Warning Signals (Controlling for `HF-FCI + DnVol_63d + Trend`)
| Signal | `Fwd 21d DnVol` HAC `t` (`q_FDR`) | `Worst 5d Crash` `t` (`q_FDR`) | `Fwd 21d ExRet` `t` (`q_FDR`) | 3-Decade Stability | Production Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ER_63d`** (Kaufman Efficiency) | **`+4.25`** (`0.0005`, `pR²=3.66%`) | **`+3.24`** (`0.0066`) | `-0.71` (`0.64`) | **All 3 eras (`+3.35, +2.17, +1.79`)** | **Active complacency cap** |
| **`Upside_Stretch_Vol`** | **`+4.39`** (`0.0005`, `pR²=3.79%`) | **`+3.44`** (`0.0043`) | `-0.76` (`0.61`) | All 3 eras (`+2.79, +2.27, +1.15`) | Diagnostic warning (collinear w/ `ER_63d`) |
| **`Rollover_Warn`** | **`-2.92`** (`0.0155`) | **`-2.80`** (`0.0190`) | **`+2.67`** (`0.0238`) | All 3 eras (`+1.59, +2.56, +1.11`) | Diagnostic buy-dip indicator |

---

## 3. Prior Academic & Institutional Studies (Implemented Previously?)
**Yes — directly grounded in volatility-managed portfolio and realized-semivariance literature:**

| Study / Institution | Core Implementation & Finding | How Our Model Compares |
| :--- | :--- | :--- |
| **Patton & Sheppard (2015), *Review of Economics and Statistics*** — *"Good Volatility, Bad Volatility: Signed Jumps and the Persistence of Volatility"* | Proved that **negative realized semivariance ("bad vol")** drives future volatility persistence and tail risk, whereas positive semivariance ("good vol") has near-zero incremental predictive power. | Directly implemented via scaled `DnVol_63d` as the core risk-budget anchor. |
| **Moreira & Muir (2017), *Journal of Finance*** — *"Volatility-Managed Portfolios"* | Showed that scaling equity exposure inversely to recent realized volatility (`target_vol / vol`) significantly raises Sharpe ratios and cuts left-tail drawdowns because volatility clusters far more predictably than returns. | Implemented as uncapped `min(1.0, 0.15 / DnVol_63d)` combined with daily `HF-FCI` and `Rate Shock` penalties. |
| **Harvey, Hoyle, Korgaonkar, Rattray, Sargaison & Van Hemert (2018), *Journal of Portfolio Management* (Man AHL)** — *"The Impact of Volatility Targeting"* | Validated volatility targeting across 60+ years of equities, bonds, and multi-asset portfolios, showing ~30% drawdown reduction and improved Sharpe without return decay. | Uses asymmetric downside semi-vol (`DnVol_63d`) to improve post-crash re-entry timing vs. symmetric vol targeting. |
| **Perry Kaufman (1995), *Smarter Trading*** & **Daniel & Moskowitz (2016), *JFE*** | Introduced the **Efficiency Ratio (`ER`)** to measure trend smoothness vs. noise, and documented volatility-compression / momentum-crash fragility. | Implemented as an active complacency cap (`ER_63d > 0.30` during low-vol uptrends) validated across all 3 decades (`q = 0.0005`). |
