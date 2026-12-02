# Substudy 05: Point-in-Time Nadaraya–Watson Macro Kernel & Cash-Hurdle Dual Momentum

**Model Role:** Stage 1 Empirical Asset-Class Allocation Engine (`signals/empirical.py`, `signals/library.py`, `backtest/portfolio.py`)  
**Active Architecture:**
1. **Point-in-Time Nadaraya–Watson Gaussian Kernel (`EmpiricalMacroEstimator`):** At query date `idx`, computes Gaussian similarity $w_s = \exp(-\|m_{\text{idx}} - m_s\|^2 / 2h^2)$ ($h = 0.55$) against strictly **completed** historical 63-day macro windows ($s + 63 \le \text{idx}$), using the 4D orthogonal macro vector $m_s = (\text{Growth}, \text{Risk/HF-FCI}, \text{Inflation}, \text{RateShock})$.
2. **Kish Empirical Bayes Shrinkage:** Shrinks similarity-weighted forward Sortino scores toward zero by $N_{\text{eff}} / (N_{\text{eff}} + 12)$ where $N_{\text{eff}} = (\sum w_s)^2 / \sum w_s^2$, preventing small-sample overfitting in rare macro states.
3. **55% Volatility-Adjusted Trend + 45% Empirical Kernel Score:** Combines live multi-horizon time-series momentum (`63d, 126d, 252d`) with the macro-conditional forward Sortino estimate.
4. **Universal Cash-Hurdle Dual Momentum Gate (`vs. SHY`):** Any asset whose annualized excess return over `SHY` (averaged across `63d, 126d, 252d`) is $\le 0$ cannot be overweighted and rotates uncapped (`0%–100%`) into Defensive Cash (`SHY`).

---

## 1. Economic Rationale
Most tactical asset-allocation models suffer from **hardcoded regime overfitting** (e.g., *"if Inflation > 3%, hardcode +15% Gold and −15% Tech"*). Hardcoded rules silently fail when market structure changes (e.g., Gold fell in 2022 when real yields surged, even though inflation was 9%).

Replacing hardcoded rules with a **strictly causal Nadaraya–Watson kernel** solves this:
* Every non-cash asset (`SPY`, `EFA`, `EEM`, `IEF`, `TLT`, `GLD`, `DBC`, `HYG`, `LQD`) is treated **100% symmetrically** — the model asks the historical record *"in past periods with a similar 4D macro state, which assets actually delivered positive excess return per unit of downside semi-vol?"*
* Pairing the macro kernel with **Cash-Hurdle Dual Momentum (`vs. SHY`)** provides a fast, model-free **price-action reality check**: even if macro history favors an asset, if it is losing money relative to risk-free T-bills (`SHY`), the portfolio refuses to catch a falling knife.

---

## 2. Empirical Evidence (`2001–2026`, Strict `shift(1)` Lag, 10 bps Cost)
*Verified via `run_audit.py` across 25+ years (`6,767` trading days) including Dot-Com, 2008 GFC, 2011 Euro Debt, 2018 Q4, 2020 COVID, and 2022 Inflation.*

| Strategy / Standalone Filter (`2001–2026`, 10 bps) | CAGR | Sharpe | MaxDD | OOS (`2022+`) Sharpe | OOS MaxDD | Deflated Sharpe (`DSR`) | `t`-stat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **60/40 Strategic Benchmark** | `6.49%` | `0.575` | `-38.22%` | `0.532` | `-22.92%` | `99.8%` | `2.92` |
| **Model 2: Macro + Empirical Kernel Only** | `6.28%` | `0.921` | `-12.65%` | `0.716` | `-9.13%` | `99.9%` | `4.62` |
| **Model 1: Downside Semi-Vol Only** | `5.08%` | `0.699` | `-24.46%` | `0.480` | `-13.28%` | `97.4%` | `3.52` |
| **Stage 1 Core (`Macro × Downside Vol`, Active)** | **`5.71%`** | **`0.900`** | **`-11.15%`** | **`0.703`** | **`-8.44%`** | **`99.8%`** | **`4.52`** |

* **Drawdown Protection:** Cuts 25-year Max Drawdown by **`+27.07%`** (`-11.15%` vs. `-38.22%` for 60/40) and OOS `2022+` Max Drawdown by **`+14.48%`** (`-8.44%` vs. `-22.92%`).
* **Zero Lookahead Proof (`backtest/audit.py`):** Truncating all prices and FRED series at 6 historical cutoffs (`2002`, `2008`, `2015`, `2020`, `2022`, `2024`) yields **`max_weight_diff = 0.0` (`PASS`)** — proving strictly causal kernel estimation with zero future leakage.

---

## 3. Prior Academic & Institutional Studies (Implemented Previously?)
**Yes — combines three well-established pillars of quantitative asset allocation:**

| Study / Institution | Core Implementation & Finding | How Our Model Compares |
| :--- | :--- | :--- |
| **Czasonis, Kritzman & Turkington (2020), *Journal of Portfolio Management* (State Street / Windham)** — *"Prediction Revisited: The Importance of Observation"* | Pioneered **relevance-based / similarity-weighted forecasting** (weighting past macro regimes by statistical distance to today's macro state) for tactical asset allocation. | Our `EmpiricalMacroEstimator` implements the exact same similarity-weighted principle via a strictly causal Gaussian Nadaraya–Watson kernel with Kish effective-sample-size shrinkage. |
| **Nadaraya (1964) & Watson (1964)**; **Lo, Mamaysky & Wang (2000), *Journal of Finance*** | Established non-parametric kernel regression in statistics and financial return forecasting without imposing linear functional forms. | Uses non-parametric 4D macro-state similarity so non-linear interactions (e.g., *High Inflation + High Real Rates* vs. *High Inflation + Low Real Rates*) emerge automatically from data. |
| **Moskowitz, Ooi & Pedersen (2012), *Journal of Financial Economics* (AQR)** — *"Time Series Momentum"* | Documented persistent volatility-scaled time-series momentum (`1M–12M`) across 58 equity, bond, currency, and commodity futures over 25+ years. | Implemented via `vol_adjusted_trend_score` across `(63, 126, 252)` trading days scaled by 63d realized volatility. |
| **Gary Antonacci (2014), *Dual Momentum Investing*** & **Meb Faber (2007), *Journal of Wealth Management*** | Proved that requiring risky assets to beat T-bills (**Absolute / Cash-Hurdle Momentum**) eliminates catastrophic left-tail drawdowns in multi-asset portfolios. | Implemented as our universal `cash_hurdle_excess > 0` gate vs. `SHY`, rotating failing assets uncapped into `SHY`. |
