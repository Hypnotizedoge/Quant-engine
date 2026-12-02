# Substudy 01: Daily High-Frequency Financial Conditions & Credit/Liquidity (`Daily HF-FCI`)

**Model Role:** Stage 1 Macro Axis 1 & Risk-Budget Stress Penalty (`signals/library.py::compute_macro_regime`)  
**Active Inputs (100% Unrevised, Strict Point-in-Time Lags):**
1. **CBOE VIX (`VIXCLS`, 1d lag):** Implied equity crash insurance (`(20 − VIX) / 10`)
2. **High-Yield vs. Treasury Relative Return (`HYG/IEF 63d`, 1d lag):** Daily live credit-spread proxy (`(1 + r_HYG) / (1 + r_IEF) − 1`)
3. **Broad US Dollar 63d Shock (`DTWEXBGS`, 2d lag):** Global dollar-funding squeeze (`−USD_63d / 4%`)
4. **SPY Downside Semi-Vol Spike Ratio (`DnVol 21d / DnVol 126d`, 1d lag):** Short-term crash-velocity acceleration

---

## 1. Economic Rationale
Financial crises and multi-month equity bear markets rarely begin with backward-looking macroeconomic releases (GDP, unemployment, industrial production), which are published with 38–47 day lags and subject to heavy revision. Instead, systemic stress transmits *first* through **intermediary balance sheets and funding liquidity**:
* **Credit spreads widen** (`HYG/IEF` falls) as dealers pull risk capital.
* **Global dollar funding tightens** (`DTWEXBGS` surges), draining offshore liquidity and pressuring global equities and commodities.
* **Implied and realized downside volatility jump** (`VIX` and `DnVol 21/126`) as margin calls force mechanical deleveraging.

Combining these four daily, unrevised market-price indicators into a single equal-weighted composite (`Daily HF-FCI`) captures **systemic liquidity tightening in real time** without relying on slow, revised, or two-sided Kalman-smoothed macro indices.

---

## 2. Empirical Evidence (`2001–2026`, `N = 6,101` Daily Observations)
*All tests use Newey–West HAC standard errors (`lag = 21` Bartlett kernel), Benjamini–Hochberg FDR correction, and strict point-in-time FRED lags (zero backtest fitting).*

| Metric / Test (`60/40` Forward 21d Downside Semi-Vol) | `Daily HF-FCI` (Active) | Legacy Weekly `NFCI` (Demoted) | Legacy `GROWTH_SCORE` (Pruned) |
| :--- | :---: | :---: | :---: |
| **Univariate HAC `t`-stat (`BH-FDR q`)** | **`+5.67` (`<0.00001`)** | `+5.69` (`<0.00001`) | `-3.94` (`0.00011`) |
| **Full-Sample `R²` (`2001–2026`)** | **`20.17%`** | `22.84%` | `7.23%` |
| **Era 1: `2001–2009` `t` (`R²`)** | **`+4.32` (`39.5%`)** | `+5.36` (`44.4%`) | `-4.00` (`29.3%`) |
| **Era 2: `2010–2019` `t` (`R²`)** | **`+4.72` (`12.1%`)** | `+2.66` (`3.9%`) | `+0.08` (`0.0%`) |
| **Era 3: `2020–2026` `t` (`R²`)** | **`+3.65` (`15.5%`)** | `+2.28` (`2.6%`) | `+0.93` (`0.6%`) |
| **Joint Encompassing `t`-stat (Head-to-Head)** | **`+3.07` (Significant)** | Absorbed (`OLD_RiskStress t = -0.63`) | `-0.51` (Zero) |
| **Revision / Lookahead Bias** | **Zero (100% unrevised daily)** | **Two-sided Kalman smoother bias** | **Heavy macro revisions** |

**Key Takeaways:**
1. **6× Stronger in Modern Markets (`2020–2026`):** Weekly `NFCI`'s explanatory power decayed by **94%** after 2009 (`44.4% → 2.6%`), whereas `Daily HF-FCI` maintained **`12.1%` (`2010–19`)** and **`15.5%` (`2020–26`)** with $t > +3.6$ in every decade.
2. **Eliminates Hidden Kalman Smoother Leakage:** The Chicago Fed's public `NFCI` CSV is estimated via a two-sided dynamic factor model (Kalman smoother) that retroactively revises historical values using future data. Replacing it with daily unrevised market series guarantees strict real-time tradability (`Lookahead Audit: PASS, max_diff = 0.0`).
3. **Why `GROWTH_SCORE` (`INDPRO` + `UNRATE` + `T10Y2Y`) Was Pruned:** It flipped sign after 2009 (`R² = 0.0%` in `2010–19`, `0.6%` in `2020–26`) and its 38–47 day publication lags completely missed fast shocks like 2020 COVID and 2022 inflation.

---

## 3. Prior Academic & Institutional Studies (Implemented Previously?)
**Yes — extensively validated in both top-tier macro-finance journals and institutional risk engines:**

| Study / Institution | Core Implementation & Finding | How Our Model Compares |
| :--- | :--- | :--- |
| **Adrian, Boyarchenko & Giannone (2019), *American Economic Review*** — *"Vulnerable Growth"* | Proved that **Financial Conditions Indices (FCI)** predict the **left tail (downside risk)** of GDP and asset returns far more strongly than the mean, establishing the modern "Growth-at-Risk" framework. | Directly motivates using `Daily HF-FCI` as a **downside-risk / risk-budgeting scalar** rather than a naive mean-return predictor. |
| **Gilchrist & Zakrajšek (2012), *American Economic Review*** — *"Credit Spreads and Business Cycle Fluctuations"* | Showed that the **Excess Bond Premium (credit spread component)** outperforms standard macro indicators (yield curve, unemployment) in forecasting contractions and equity drawdowns. | Implemented daily via unrevised `HYG/IEF 63d` relative return (avoiding truncated/lagged public OAS feeds). |
| **Bruno & Shin (2015), *Journal of Monetary Economics*** & **Avdjiev et al. (2019), *BIS*** | Established the **Global Dollar Liquidity Channel**: a appreciating broad US dollar (`DTWEXBGS`) tightens global bank leverage and triggers cross-asset risk-off regimes. | Directly included as `USD 63d Liquidity Shock` (`DTWEXBGS`, 2d lag). |
| **Hatzius et al. (2010), *Goldman Sachs FCI*** & **Brave & Butters (2011), *Chicago Fed NFCI*** | Institutional benchmarks combining credit spreads, equity vol, and the dollar into composite financial conditions indices. | Our `Daily HF-FCI` keeps the same economic pillars (credit, vol, USD) while removing `NFCI`'s weekly lag and two-sided Kalman revision bias. |
