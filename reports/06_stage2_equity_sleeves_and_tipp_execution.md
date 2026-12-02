# Substudy 06: Stage 2 Equity Sleeves (Region / Style / Sector) & Execution Controls (`65/35` Smoothing, `20d` Cooldown, `TIPP`)

**Model Role:** Stage 2 Equity Implementation & Backtest Execution Engine (`backtest/portfolio.py`, `backtest/engine.py`, `backtest/audit.py`)  
**Active Architecture:**
1. **Strict Stage 1 → Stage 2 Separation:** Stage 1 determines the exact macro **Equities / Bonds / Real Assets / Cash** budget. Stage 2 then deploys 100% of the Stage 1 Equity budget through **mutually exclusive lenses**: **By Region (`SPY / EFA / EEM`)**, **By Style (`VLUE / MTUM / QUAL / USMV / QQQ / IWM`)**, or **By S&P 500 Sector (`11 GICS ETFs`)**.
2. **Inverse Downside-Semi-Vol Sleeve Weighting:** Passing Stage 2 picks (`z-score > +0.10` and `Cash-Hurdle > 0`) are weighted inversely by their empirical downside semi-volatility (`1 / max(5%, emp_dn_vol)`).
3. **Portfolio Execution & Whipsaw Discipline:**
   * **Partial Weight Smoothing (`α = 0.65`):** Moves 65% toward the new target on each rebalance (`0.65 × Target + 0.35 × Current`) to prevent whipsaw and cut transaction costs.
   * **No-Trade Band (`3.0%`) & Regime-Shift Cooldown (`20 trading days`):** Rebalances monthly OR mid-month on a structural regime/vol flip only if $\ge 20$ trading days have elapsed and max weight drift $\ge 3\%$.
   * **Rolling 252-Day `TIPP` Drawdown Governor (`12%` floor, `1.5×` multiplier, `0%` floor):** Scales down risky exposure dynamically if realized portfolio NAV approaches a `-12%` drawdown from its 1-year high-water mark.

---

## 1. Economic Rationale
* **Why Sector & Style Sleeves Are Mutually Exclusive:** Blending 11 Sectors *and* 6 Style ETFs simultaneously into the same US equity bucket creates hidden double-counting (e.g., `QQQ` + `XLK` + `MTUM` all buying the same mega-cap tech stocks). Enforcing strict mutual exclusivity (`ValueError` if both passed) keeps risk attribution clean and lets investors pick their preferred equity implementation lens.
* **Why Execution Smoothing & Cooldown Matter:** Raw daily signals jump sharply during crisis transitions (e.g., today's unsmoothed target is `84.6%` Cash while the smoothed executed backtest is `53.3%` Cash). Without partial adjustment (`65/35`), a `3%` no-trade band, and a `20d` cooldown, daily volatility noise causes expensive round-trip turnover (`10 bps` per one-way trade).
* **Why `TIPP` Is a Hard Backstop:** Even well-calibrated macro/vol models can face unprecedented exogenous shocks. A rolling 252-day high-water-mark `TIPP` floor acts as a model-independent capital-preservation circuit breaker.

---

## 2. Empirical Evidence (`2001–2026`, 10 bps Cost, `run_audit.py`)

| Portfolio Implementation (`2001–2026`, 10 bps) | CAGR | Sharpe | MaxDD | Ann. Turnover | OOS (`2022+`) Sharpe | OOS MaxDD | Deflated Sharpe (`DSR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **60/40 Strategic Benchmark** | `6.49%` | `0.575` | `-38.22%` | `0.0%` | `0.532` | `-22.92%` | `99.8%` |
| **Stage 1 Core (Broad Region Equities)** | `5.71%` | `0.900` | `-11.15%` | `151.3%` | `0.703` | `-8.44%` | `99.8%` |
| **Stage 1 + 100% S&P 500 Sector Equity** | `5.73%` | **`0.905`** | **`-10.40%`** | `195.7%` | `0.619` | `-8.45%` | **`99.9%`** |
| **Stage 1 + 100% Equity Style / Factor** | **`6.16%`** | `0.901` | `-10.63%` | `191.5%` | **`0.753`** | `-8.83%` | `99.8%` |

* **Future Stage 2 Research Candidate Identified (Not Yet Wired):** Our momentum complexity study found that upgrading Stage 2 cross-sectional ranking from `Raw_Mom` to **Beta-Adjusted Residual Momentum (`Resid_12_1_BHM`, Blitz–Huij–Martens 2011)** adds **`+184 bps/yr` (`NW HAC t = +2.55, p = 0.011`)** on 63d sector spreads and halves the 2009 GFC momentum crash (`-9.14%` vs. `-18.46%`).

---

## 3. Prior Academic & Institutional Studies (Implemented Previously?)
**Yes — every execution and validation control is an institutional standard:**

| Study / Institution | Core Implementation & Finding | How Our Model Compares |
| :--- | :--- | :--- |
| **Estep & Kritzman (1988), *Journal of Portfolio Management*** — *"TIPP: Insurance Without Complexity"* | Introduced **Time-Invariant Portfolio Protection (`TIPP`)**, ratcheting the protective floor up with new portfolio high-water marks to lock in gains and cap drawdowns. | Implemented with a rolling 252-day HWM, `12%` drawdown floor, `1.5×` multiplier, and `0%` risky floor (`uncapped`). |
| **Gârleanu & Pedersen (2013), *Journal of Finance* (AQR)** — *"Dynamic Trading with Predictable Returns and Transaction Costs"* | Proved mathematically that optimal trading under transaction costs is **partial adjustment** (`w_t = (1 − α) w_{t-1} + α w*_t`) toward the target portfolio rather than jumping 100% on every signal change. | Directly implemented via our `65/35` partial weight smoothing (`α = 0.65`) plus `3%` no-trade band. |
| **Blitz, Huij & Martens (2011), *Journal of Empirical Finance* (Robeco)** — *"Residual Momentum"* | Showed that ranking equities/sectors on **beta-adjusted residual momentum (skipping the last month)** roughly doubles risk-adjusted momentum returns and dramatically reduces crash risk during market rebounds. | Validated in our Stage 2 sector horse-race (`+184 bps/yr, t = +2.55`) and documented as the #1 vetted upgrade candidate. |
| **Bailey & López de Prado (2014), *Journal of Portfolio Management*** — *"The Deflated Sharpe Ratio"* | Introduced **Probabilistic & Deflated Sharpe Ratios (`PSR/DSR`)** to adjust observed Sharpe ratios for skewness, fat tails (kurtosis), and multiple-testing selection bias (`n_trials`). | Computed automatically in `backtest/audit.py` (`n_trials = 10`, verifying `DSR = 99.8%–99.9%`). |
