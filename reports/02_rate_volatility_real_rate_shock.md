# Substudy 02: Rate-Volatility & Real-Rate Discount Shock (`Rate Shock`)

**Model Role:** Stage 1 Macro Axis 2 & Bond-Hedge Breakdown Detector (`signals/library.py::compute_macro_regime`)  
**Active Inputs (100% Unrevised, Strict Point-in-Time Lags):**
1. **`TLT` 21-Day Downside Semi-Volatility (`MOVE` Proxy, 1d lag):** Captures acute sovereign bond-market stress (`max(0, (TLT_DnVol_21d − 14%) / 12%)`)
2. **10-Year TIPS Real Yield 63-Day Velocity (`ΔDFII10 63d`, 1d lag):** Captures rapid discount-rate tightening (`max(0, ΔDFII10_63d / +0.60%)`)

---

## 1. Economic Rationale
For two decades (`2000–2021`), sovereign bonds (`IEF`, `TLT`) acted as a reliable negative-beta hedge during equity selloffs. In **2022**, that hedge failed catastrophically: both `SPY` and `TLT` plunged simultaneously as the Federal Reserve hiked real interest rates at the fastest pace in 40 years.

The naive practitioner fix — monitoring rolling **63-day `SPY–TLT` return correlation (`> +0.15`)** — fails in practice because correlation is a *backward-looking, lagging* symptom. By the time 63-day `SPY–TLT` correlation turns strongly positive, the bond drawdown has already happened (in 2022, it fired only after a `-20.6%` drawdown).

By contrast, **rate volatility (`TLT` 21d downside semi-vol)** and **real-yield velocity (`ΔDFII10 63d`)** measure the *direct economic cause* of a stock-bond hedge breakdown: when real discount rates surge and Treasury volatility spikes, duration ceases to hedge equity risk, and defensive capital must rotate into **Short-Term Cash (`SHY`)** rather than long-duration Treasuries (`TLT`).

---

## 2. Empirical Evidence (`2001–2026`, `N = 6,101` Daily Observations)
*Newey–West HAC (`lag = 21`), Benjamini–Hochberg FDR, and contemporaneous shock decomposition across 19 ETFs.*

| Metric / Test (`60/40` Forward 21d Downside Semi-Vol) | `Rate Shock` (`TLT DnVol + ΔDFII10`) | Pruned `SPY–TLT 63d Corr > 0.15` |
| :--- | :---: | :---: |
| **Univariate HAC `t`-stat (`BH-FDR q`)** | **`+4.24` (`0.00003`)** | `-0.51` (`0.683` — noise) |
| **Full-Sample `R²` (`2001–2026`)** | **`9.80%`** (**490× higher**) | `0.02%` |
| **Era 1: `2001–2009` `t` (`R²`)** | **`+3.29` (`23.6%`)** | `-1.85` (`0.3%`, wrong sign) |
| **Era 2: `2010–2019` `t` (`R²`)** | **`+2.70` (`4.4%`)** | `-7.43` (`0.4%`, wrong sign) |
| **Era 3: `2020–2026` `t` (`R²`)** | **`+1.78` (`2.6%`)** | `-2.06` (`1.9%`, wrong sign) |
| **Joint Encompassing on `TLT` Fwd 21d DnVol** | **`t = +5.05` (`+15.8% ΔR²`)** | `t = +0.32` (Zero) |

**Cross-Asset Shock Sensitivity (`ΔDFII10` 1-Month Real-Rate Shock):**
* **Long Treasuries (`TLT`):** `-2.43%` per $+1\sigma$ (`t = -8.47, R² = 39.8%`)
* **Intermediate Treasuries (`IEF`):** `-1.43%` per $+1\sigma$ (`t = -9.42, R² = 52.0%`)
* **Real Estate (`XLRE`):** `-3.78%` per $+1\sigma$ (`t = -4.55, R² = 40.4%`)
* **Gold (`GLD`):** `-1.82%` per $+1\sigma$ (`t = -4.78, R² = 11.0%`)
* **Utilities (`XLU`):** `-2.09%` per $+1\sigma$ (`t = -3.90, R² = 18.6%`)

**Key Takeaway:** Replacing rolling `SPY–TLT` correlation with `Rate Shock` increased forward explanatory power by **490×**, fixed the wrong-sign behavior across all three decades, and added `+15.8% ΔR²` specifically on sovereign bond downside risk.

---

## 3. Prior Academic & Institutional Studies (Implemented Previously?)
**Yes — a cornerstone of modern post-2022 multi-asset risk research:**

| Study / Institution | Core Implementation & Finding | How Our Model Compares |
| :--- | :--- | :--- |
| **Brixton, Brooks, Hecht & Ilmanen (2023), *Journal of Portfolio Management* (AQR)** — *"A Changing Stock-Bond Correlation: Drivers and Implications"* | Demonstrated that **inflation/real-rate uncertainty and rate volatility** — not backward-looking price correlation — are the structural drivers of positive stock-bond correlation regimes. | Directly replaces lagging `SPY–TLT` correlation with forward-looking rate-vol (`TLT DnVol 21d`) + real-yield velocity (`ΔDFII10 63d`). |
| **Campbell, Pflueger & Viceira (2020), *Journal of Political Economy*** — *"Macroeconomic Drivers of Bond and Equity Risks"* | Showed that shifts in monetary-policy/real-rate regimes flip bond betas from negative (hedge) to positive (risk amplifier), requiring dynamic duration scaling. | Our `Rate Shock` axis feeds directly into the Nadaraya–Watson kernel state vector and the risk-budget scalar penalty. |
| **Harley Bassman (1994) / ICE BofA `MOVE` Index** | Institutional benchmark for Treasury implied volatility used by macro desks and risk-parity funds to throttle bond leverage during rate-vol spikes. | Uses `TLT` 21d downside semi-vol as a free, daily, unrevised `MOVE` proxy with 100% live ETF coverage back to 2002. |
| **Cieslak & Povala (2015), *Review of Financial Studies*** | Showed that decomposing nominal yields into **real yields (`DFII10`) vs. inflation expectations** yields far stronger predictive power for bond excess returns and risk premia. | Separates `DFII10` (Axis 2 Rate Shock) from `T10YIE` breakevens and 4-channel realized inflation (Axis 3). |
