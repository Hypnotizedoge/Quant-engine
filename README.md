# Quant Tilt Agent — Multi-Asset Downside-Protection & Top-Down Allocation System

An institutional, **zero-dependency Python (`stdlib` only)** quantitative allocation engine and live web dashboard (`http://localhost:8765`) built on **27 live ETFs** and **9 point-in-time FRED macroeconomic series (`2000–2026`)**.

Unlike black-box ML models or hardcoded business-cycle rules, every allocation is driven by **econometrically validated, orthogonal macro/volatility signals** (`Newey–West HAC`, `Benjamini–Hochberg FDR`, `3-Decade Stability`) combined with a **strictly causal Nadaraya–Watson macro kernel**, **Cash-Hurdle Dual Momentum (`vs. SHY`)**, and **Pure Downside Semi-Volatility (`DnVol 63d`)** — verified **`Lookahead Audit: PASS (max_weight_diff = 0.0)`**.

![Multi-Asset Macro Quant Architecture](docs/macro_architecture.jpg)

---

## 1. System Architecture & Pipeline (Step by Step)

```mermaid
flowchart TD
    D["Step 1: Live Data & Strict Point-in-Time Lags<br/>27 ETFs (Yahoo) + 9 Active FRED Series (1d–45d lags)"] --> S1
    D --> S2
    D --> S3

    subgraph SIGNALS["Step 2: Upstream Signal Generators (Orthogonal Pillars)"]
        S1["Axis 1: Daily HF-FCI<br/>VIX · HYG/IEF 63d · USD 63d · DnVol 21/126"]
        S2["Axis 2: Rate Shock<br/>TLT DnVol 21d (MOVE) · Δ10Y Real Yield 63d"]
        S3["Axis 3: 4-Channel Inflation<br/>Wages · PPI Squeeze · Supercore · Energy"]
        S4["Overlay: Pure Downside Semi-Vol<br/>SPY DnVol 63d Anchor + ER 63d Cap"]
        S5["Price Reality Check<br/>Cash-Hurdle Dual Momentum (vs. SHY)"]
    end

    S1 & S2 & S3 --> M2["Model 2: Macro & Empirical NW Kernel<br/>(55% Trend + 45% Causal Macro Sortino)"]
    S4 --> M1["Model 1: Market Structure<br/>(Downside Semi-Vol Only)"]
    S5 --> M3["Model 3: Pure Cash-Hurdle Trend<br/>(Only hold assets beating SHY)"]

    M1 & M2 & M3 --> C["Step 3: Stage 1 Asset-Class Recommendation (Uncapped 0–100%)<br/>Systematic Cascade: Equities · Bonds · Real Assets · Cash (SHY)"]

    C --> E["Execution Layer (Backtest / Live Trading)<br/>65/35 Partial Smoothing · 3% Band · 20d Cooldown · 12% TIPP"]
    C --> ST2["Step 4: Stage 2 Equity Drill-Down (Mutually Exclusive — Pick ONE)<br/>By Region (SPY/EFA/EEM) OR By Style (6 Factors) OR By Sector (11 GICS)"]
```

### Step 1: Point-in-Time Data Ingestion (`data/loader.py`)
* Loads **27 ETFs** (Broad Multi-Asset, 3 Regions, 6 Equity Styles, 11 GICS Sectors) and **9 active FRED macro series** cached locally (`2000–2026`).
* Every FRED series is shifted forward by its exact real-world **`publication_lag_days`** (`VIX/DFII10/T10YIE: 1d`, `DTWEXBGS: 2d`, `AHETPI: 38d`, `CPI/Core/PPI/Shelter: 45d`) so backtests never see unreleased data.
* Late-inception ETFs (e.g., `XLRE`, `XLC`) are omitted until they have at least **252 trading days** of live history.

### Step 2: Upstream Signal Generation (`signals/library.py`)
Computes **3 orthogonal macro axes**, **Pure Downside Semi-Volatility**, and **Cash-Hurdle excess returns** using strictly data $\le t-1$. Every signal in the dashboard is displayed with its **empirical percentile & median** across adjustable **`All (25Y) · 10Y · 5Y · 3Y`** context windows.

### Step 3: Stage 1 Asset-Class Allocation (`backtest/portfolio.py`)
Produces uncapped (`0%–100%`) long-only target weights across **Equities**, **Sovereign Bonds**, **Real Assets (Gold/Commodities)**, and **Defensive Cash (`SHY`)** via:
1. **3 Independent Specialist Radars (Committee View):** Shows what each pillar recommends on its own (`Model 1 Downside Vol`, `Model 2 Macro + Empirical Kernel`, `Model 3 Pure Cash-Hurdle Trend`) plus their **Equal-Weight `⅓ + ⅓ + ⅓` Average**.
2. **Systematic Cascade Consensus (`Macro × Downside Vol`):** Starts from the Global `60/40` baseline, applies the **55% Trend + 45% Causal Nadaraya–Watson Macro Kernel** tilts, routes any asset failing the **Cash-Hurdle (`vs. SHY`)** into `SHY`, and scales total risky exposure by the **Downside Semi-Vol Risk Budget Scalar**.

### Step 4: Stage 2 Mutually Exclusive Equity Implementation (`backtest/portfolio.py`)
Takes Stage 1's exact **Equity budget** and deploys 100% of it through **one** investor-chosen lens (strictly mutually exclusive to avoid double-counting mega-cap tech across sectors & styles):
* **By Region:** `SPY` (US), `EFA` (Developed ex-US), `EEM` (Emerging Markets)
* **By Style / Factor:** `USMV`, `QUAL`, `MTUM`, `VLUE`, `QQQ`, `IWM`
* **By S&P 500 Sector:** 11 GICS Sector ETFs (`XLK`, `XLF`, `XLV`, `XLE`, `XLI`, `XLY`, `XLP`, `XLU`, `XLB`, `XLRE`, `XLC`)

Passing picks (`z-score > +0.10` and `Cash-Hurdle > 0`) are weighted inversely by their empirical downside semi-volatility.

---

## 2. Signal Dictionary: What Each Signal Captures

### A. Daily Credit & Liquidity (`Axis 1: Daily HF-FCI`)
| Signal | Lag | What It Captures | How to Read It |
| :--- | :-: | :--- | :--- |
| **Daily HF-FCI Stress** | `1–2d` | Composite of VIX, HYG/IEF, USD, and DnVol Spike. Replaces weekly Kalman-smoothed `NFCI`. | **High (> 80th pct):** Systemic liquidity tightening / risk-off stress. |
| **VIX (`VIXCLS`)** | `1d` | 30-day implied equity crash insurance pricing. | **High (> 25):** Institutions paying up for downside hedges. |
| **HYG / IEF 63d Credit** | `1d` | 3-month relative return of High-Yield credit vs. Treasuries (unrevised daily credit-spread proxy). | **Low (< 20th pct):** Credit spreads widening; junk bonds underperforming safe Treasuries. |
| **USD 63d Shock (`DTWEXBGS`)** | `2d` | 3-month surge in the broad US Dollar Index (global dollar-funding channel). | **High (> +3–4%):** Global dollar squeeze draining offshore risk liquidity. |

### B. Rate & Bond-Hedge Shock (`Axis 2: Rate Shock`)
| Signal | Lag | What It Captures | How to Read It |
| :--- | :-: | :--- | :--- |
| **TLT DnVol 21d (`MOVE` Proxy)** | `1d` | 21-day annualized downside semi-vol of Long Treasuries. | **High (> 18–20%):** Sovereign bond market stress; duration stops hedging equities. |
| **Δ10Y Real Yield 63d (`DFII10`)** | `1d` | 3-month jump in inflation-adjusted 10Y Treasury yields. | **High (> +0.35%):** Rapid discount-rate tightening pressuring equity & bond valuations. |
| **Rate Shock Score** | `1d` | Combined `[0, 1]` bond-hedge breakdown gauge (replaces lagging `SPY–TLT` correlation). | **High (> 0.50):** Triggers defensive rotation out of long duration into `SHY`. |

### C. Four-Channel Granular Inflation (`Axis 3: Inflation Pressure`)
| Signal | Lag | What It Captures | How to Read It |
| :--- | :-: | :--- | :--- |
| **Employee Wage Push YoY (`AHETPI`)** | `38d` | Labor-market wage inflation (strongest inflation risk predictor, `t = +5.75`). | **High (> 4.0%):** Sticky labor-driven inflation keeping central banks hawkish. |
| **PPI Margin Squeeze (`PPI − CPI`)** | `45d` | Producer input inflation minus consumer pass-through. | **High (> +5%):** Upstream cost shock compressing corporate profit margins. |
| **Supercore Ex-Shelter Accel** | `45d` | Core CPI purged of slow-moving Shelter OER (`(Core − 0.36×Shelter)/0.64`). | **Positive & rising:** Persistent services inflation driving Fed tightening. |
| **Energy Supply Wedge (`CPI − Core`)** | `45d` | Headline minus Core CPI (energy/food supply shock). | **High (> +1.0%):** Direct regressive tax on discretionary spending and credit. |

### D. Pure Downside Semi-Volatility, `ER_63d` & Diagnostic Warnings
| Signal | Role | What It Captures | How to Read It |
| :--- | :---: | :--- | :--- |
| **SPY DnVol 63d (Anchor)** | **Active** | Scaled 63-day negative-return semi-volatility (~29 down days/window; Patton–Sheppard "Bad Vol"). | Core risk-budget anchor (`15% / DnVol_63d`). Avoids punishing post-crash upside rebounds. |
| **SPY DnVol 21d & Ratio (21/126)** | **Active** | Short-term crash velocity vs. 6-month baseline. | **Ratio > 1.35x:** Selloff is accelerating right now (acute stress regime). |
| **ER 63d (Kaufman Efficiency)** | **Active** | Straight-line path smoothness (`\|ΔP\| / Σ\|ΔP_k\|`) over 63 days. | **> 0.30 in low-vol uptrends:** Smooth melt-up complacency cap (trims up to `0.15` off Risk Scalar). |
| **Final Risk Budget Scalar** | **Active** | Uncapped `[0.0x, 1.0x]` multiplier applied to risky assets after vol, HF-FCI, rate & ER penalties. | **Low (< 0.50x):** Heavy defensive posture into `SHY` cash. |
| **Upside Stretch (`P/MA200 ÷ DnVol`)** | *Diagnostic* | Measures how far equities are stretched above their 200-day average per unit of downside vol. | Logged for human context only (collinear with `ER_63d`; not double-counted). |
| **Rollover / Dip (`Fast < Slow`)** | *Diagnostic* | Short-term pullback inside a positive long-term trend. | Logged as a **buy-the-dip indicator** (`t = +2.67` forward alpha) — **NOT** a crash exit. |

---

## 3. How the Dashboard & Recommendations Should Be Used

```mermaid
flowchart LR
    L1["Level 1: Recommendation & History<br/>• Hero Live Target Bar (Unsmoothed)<br/>• 25Y Allocation Chart (Bright Areas + Dark Smoothed Lines)<br/>• 3-Model Committee + Stage 2 Lenses"] --> L2["Level 2: Signal Generators<br/>• Adjust Context Window (All · 10Y · 5Y · 3Y)<br/>• Diagnose WHICH alarm is firing<br/>• Check Cash-Hurdle Gate & Sleeve Rankings"] --> L3["Level 3: Statistical Proof & Audit<br/>• 2×2 Macro Regime Matrix & Crisis Episodes<br/>• HAC / BH-FDR / 3-Decade Table<br/>• Lookahead PASS (Δ=0.0) & DSR"]
```

### Practical Operator Playbook
1. **Start at Level 1 (Decision First):**
   * Read the **Live Target Portfolio Posture** bar for today's unsmoothed signal target (`Equities / Bonds / Real Assets / Cash SHY`).
   * Compare the **bright unsmoothed areas** against the **dark smoothed lines** (`65/35` partial smoothing + `20d` cooldown) on the **Stage 1 Historical Chart**. In real trading, moving gradually toward the target (`65/35` smoothing with a `3%` no-trade band) avoids whipsaw and keeps transaction costs low.
   * Check the **Multi-Model Committee Table**: when Models 1, 2, and 3 agree within `≤ 15pp`, conviction is high; when they diverge (e.g., Model 1 Vol is defensive while Model 3 Trend is still bullish), inspect Level 2 to see whether a fast shock is just starting.
   * Pick **one** Stage 2 lens (**By Region**, **By Style**, or **By Sector**) to implement your Equity slice — never combine Style and Sector weights together.
2. **Drill Up to Level 2 (Diagnose Why):**
   * Use the **`All (25Y) · 10Y · 5Y · 3Y`** context bar to judge whether stress is extreme over a full quarter-century or just relative to recent calm years.
   * **What to watch for defensive exits:** `Daily HF-FCI > 80th pct`, `DnVol Ratio > 1.35x`, `Rate Shock > 0.50`, or multiple core ETFs flipping to `FAIL` on the Cash-Hurdle Gate.
   * **What to watch for post-crisis re-entry:** `DnVol Ratio` cooling back toward `1.0x`, `VIX` falling below `~20`, `USD 63d` / `10Y Real Yields` stabilizing, and ETFs reclaiming `PASS` vs. `SHY`.
3. **Verify at Level 3 (Governance & Proof):**
   * Confirm `Lookahead Audit: PASS (Δ=0.0)` and review crisis-by-crisis drawdown protection (`2001–02`, `2008–09`, `2011`, `2018`, `2020`, `2022`).

---

## 4. Verified 25-Year Empirical Performance (`2001–2026`, 10 bps Cost, `run_audit.py`)

| Portfolio / Sleeve (`2001–2026`, `shift(1)`, 10 bps) | CAGR | Sharpe | MaxDD | Ann. Turnover | OOS (`2022+`) Sharpe | OOS MaxDD | Deflated Sharpe (`DSR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **60/40 Strategic Benchmark** | `6.49%` | `0.575` | `-38.22%` | `0.0%` | `0.532` | `-22.92%` | `99.8%` |
| **Stage 1 Core (`Macro × Downside Vol`)** | `5.71%` | `0.900` | `-11.15%` | `151.3%` | `0.703` | **`-8.44%`** | `99.8%` |
| **Stage 1 + 100% S&P 500 Sector Equity** | `5.73%` | **`0.905`** | **`-10.40%`** | `195.7%` | `0.619` | `-8.45%` | **`99.9%`** |
| **Stage 1 + 100% Equity Style / Factor** | **`6.16%`** | `0.901` | `-10.63%` | `191.5%` | **`0.753`** | `-8.83%` | `99.8%` |

---

## 5. Known Limitations & Risks (Read Before Live Use)

1. **V-Bottom Re-Entry Lag & Whipsaw Risk:** Trend/Cash-Hurdle windows (`63d–252d`), `65/35` smoothing, and the `20d` regime cooldown are engineered to prevent bear-market rally traps — the trade-off is lagging the first 2–4 weeks of violent V-shaped rebounds (e.g., April 2020) and modest drag during choppy sideways markets.
2. **Monthly Macro Publication Lags (`38d–45d`):** The 4 inflation channels (`AHETPI`, `PPIACO`, `CPILFESL`, `CUSR0000SAH1`) are monthly government releases. While `Daily HF-FCI` and `Rate Shock` react daily (`1d–2d`), sudden inflation inflection points take 1–2 months to register in Axis 3.
3. **Novel Macro Regimes Outside `2001–2026`:** The Nadaraya–Watson kernel learns strictly from completed past regimes. If an unprecedented macro combination occurs, Kish Bayes shrinkage (`N_eff / (N_eff + 12)`) deliberately shrinks kernel scores toward `0`, falling back on live trend, cash-hurdle, and downside-vol controls.
4. **Turnover, Taxes & Implementation Slippage:** Executed annual turnover is `~151%` (Stage 1 Core) to `~195%` (Stage 2 Sector/Style). Backtests deduct `10 bps` per one-way trade, which is realistic for liquid US ETFs in tax-advantaged accounts, **not** for high-taxable accounts realizing short-term capital gains.
5. **Cash Opportunity Cost in Secular Zero-Rate Bull Markets:** Because the mandate prioritizes **downside protection** (`-11.15%` MaxDD vs. `-38.22%` for 60/40), the strategy can trail a buy-and-hold `60/40` portfolio during calm, uninterrupted bull markets (`2013–2017`, `2023–2024`).
6. **Diagnostic Warnings Are Not Mechanical Rules:** `Upside Stretch` and `Rollover / Dip` are shown for situational awareness only and should not be used to manually override the systematic risk budget without discipline.

---

## 6. Substudy Research Reports (`reports/`)

Every active component in the model is backed by a dedicated substudy report detailing its **rationale**, **25-year HAC/FDR empirical proof**, and **prior academic & institutional implementations**:

* [reports/README.md](reports/README.md) — Full index of all 6 substudies
* [01_daily_hf_fci_credit_liquidity.md](reports/01_daily_hf_fci_credit_liquidity.md) — Daily HF-FCI vs. Weekly NFCI & Legacy Growth
* [02_rate_volatility_real_rate_shock.md](reports/02_rate_volatility_real_rate_shock.md) — Rate-Vol (`TLT DnVol`) & `ΔDFII10` vs. `SPY–TLT` Correlation
* [03_four_channel_granular_inflation.md](reports/03_four_channel_granular_inflation.md) — Wages, PPI Margin Squeeze, Supercore Ex-Shelter & Energy Wedge
* [04_pure_downside_semivol_and_er63d.md](reports/04_pure_downside_semivol_and_er63d.md) — `DnVol 63d` Bottom-Timing & `ER_63d` Melt-Up Complacency Cap
* [05_empirical_nadaraya_watson_kernel_and_cash_hurdle.md](reports/05_empirical_nadaraya_watson_kernel_and_cash_hurdle.md) — Causal Nadaraya–Watson Kernel & Cash-Hurdle Dual Momentum
* [06_stage2_equity_sleeves_and_tipp_execution.md](reports/06_stage2_equity_sleeves_and_tipp_execution.md) — Stage 2 Mutually Exclusive Sleeves & `65/35` / `TIPP` Execution Controls

---

## 7. Quickstart

```powershell
# 1. Start the live web dashboard (opens at http://localhost:8765)
python quant-tilt-agent/dashboard/server.py --port 8765

# 2. Run full Data Integrity, Zero-Lookahead & 25-Year Filter Audits
python quant-tilt-agent/run_audit.py

# 3. Generate CLI briefing, signals, backtest, or adversarial risk critic
python quant-tilt-agent/run_research.py briefing
python quant-tilt-agent/run_research.py critic --oos-start 2022-01-01
```
