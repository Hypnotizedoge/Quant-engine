# Substudy 00: Per-Asset-Class Econometric Study & Benchmark-Free Allocation (`2001–2026`)

**Model Role:** Core Stage 1 Independent Allocation Architecture (`backtest/portfolio.py::_stage1_macro_asset_allocation`)  
**Key Principle:** **Zero `60/40` starting anchor.** Instead of studying a blended `60/40` portfolio and applying small tilts around fixed `60/40` weights, every Stage 1 asset class (**Equities**, **Sovereign Bonds**, **Corporate Credit**, **Gold**, **Commodities**) is studied independently and earns capital from **`0%`** strictly on its own empirical risk-adjusted merits.

---

## 1. Per-Asset-Class Econometric Matrix (`2001–2026`, Newey–West HAC)

### A. Forward 21-Day OWN Downside Semi-Volatility Predictors (`HAC lag = 21`)
*Shows what drives crash/tail volatility for **each individual asset class**.*

| Asset Class | Ticker | Own `DnVol 63d` $t$ ($R^2$) | `Daily HF-FCI` $t$ ($R^2$) | `Rate Shock` $t$ ($R^2$) | `4-Ch Inflation` $t$ ($R^2$) | Dominant Risk Driver |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **US Equities** | `SPY` | **`+7.49`** (`26.6%`) | **`+6.52`** (`21.5%`) | `+2.61` (`3.4%`) | `+2.64` (`2.8%`) | Own DnVol + `Daily HF-FCI` |
| **Int'l Dev Equities** | `EFA` | **`+7.38`** (`28.8%`) | **`+5.47`** (`18.9%`) | `+2.32` (`3.0%`) | `+1.94` (`1.7%`) | Own DnVol + `Daily HF-FCI` |
| **EM Equities** | `EEM` | **`+5.51`** (`30.3%`) | **`+3.86`** (`14.6%`) | `+2.25` (`3.5%`) | `+2.72` (`4.3%`) | Own DnVol + `Daily HF-FCI` |
| **Int. Treasuries** | `IEF` | **`+12.03`** (`27.1%`) | `+5.06` (`7.2%`) | **`+7.97`** (`11.8%`) | `+1.45` (`0.9%`) | Own DnVol + **`Rate Shock`** |
| **Long Treasuries** | `TLT` | **`+10.23`** (`25.2%`) | `+5.68` (`9.5%`) | **`+7.14`** (`8.5%`) | `-0.17` (`0.0%`) | Own DnVol + **`Rate Shock`** |
| **IG Corporate Credit** | `LQD` | **`+3.52`** (`9.0%`) | `+3.12` (`8.2%`) | **`+5.55`** (`5.1%`) | `+2.49` (`3.3%`) | Own DnVol + `Rate Shock` + `HF-FCI` |
| **HY Corporate Credit** | `HYG` | **`+6.33`** (`29.9%`) | **`+4.38`** (`17.2%`) | `+3.87` (`6.8%`) | `+2.28` (`3.5%`) | Own DnVol + `Daily HF-FCI` |
| **Gold** | `GLD` | **`+8.82`** (`23.2%`) | `+3.14` (`4.5%`) | `+1.78` (`1.1%`) | **`+2.99`** (`3.0%`) | Own DnVol (low macro sensitivity) |
| **Commodities** | `DBC` | **`+8.39`** (`26.5%`) | **`+4.84`** (`13.9%`) | `+3.27` (`5.7%`) | **`+4.34`** (`9.4%`) | Own DnVol + `HF-FCI` + `Inflation` |

### B. Forward 63-Day Excess Return vs. `SHY` Predictors (`HAC lag = 63`)
*Shows how each macro shock hits **3-month directional excess returns** in opposite ways across asset classes.*

| Asset Class | Ticker | `Daily HF-FCI` $t$ ($R^2$) | `Δ10Y Real Yield 63d` $t$ ($R^2$) | `Rate Shock` $t$ ($R^2$) | `4-Ch Inflation` $t$ ($R^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **US Equities** | `SPY` | `+0.27` (`0.1%`) | **`-2.66`** (`3.7%`) | `-0.40` (`0.1%`) | **`-3.04`** (`7.9%`) |
| **Int'l Dev Equities** | `EFA` | `+0.07` (`0.0%`) | `-1.26` (`1.2%`) | `+0.47` (`0.1%`) | **`-2.04`** (`4.3%`) |
| **EM Equities** | `EEM` | `+0.37` (`0.1%`) | `-1.77` (`2.0%`) | `-0.14` (`0.0%`) | `-1.80` (`3.1%`) |
| **Int. Treasuries** | `IEF` | `+1.39` (`1.2%`) | `+1.80` (`2.1%`) | `+0.79` (`0.4%`) | `+0.35` (`0.1%`) |
| **Long Treasuries** | `TLT` | `+0.70` (`0.3%`) | `+1.54` (`1.5%`) | `+0.24` (`0.0%`) | `+0.47` (`0.2%`) |
| **IG Credit** | `LQD` | `+2.10` (`3.2%`) | `+0.71` (`0.4%`) | `+1.62` (`2.5%`) | `-1.76` (`3.3%`) |
| **HY Credit** | `HYG` | `+0.86` (`0.7%`) | `-1.31` (`1.0%`) | `+1.57` (`1.0%`) | **`-2.41`** (`7.4%`) |
| **Gold** | `GLD` | `+0.80` (`0.3%`) | `-0.19` (`0.0%`) | `-0.05` (`0.0%`) | `+0.18` (`0.0%`) |
| **Commodities** | `DBC` | `-0.10` (`0.0%`) | **`-3.82`** (`6.3%`) | `-1.93` (`1.5%`) | `+0.41` (`0.2%`) |

---

## 2. How This Directly Shapes the Benchmark-Free Stage 1 Allocator
1. **Zero `60/40` Starting Anchor:** Every Stage 1 asset (`SPY`, `EFA`, `EEM`, `IEF`, `TLT`, `LQD`, `HYG`, `GLD`, `DBC`) starts from pure **Inverse Downside-Semi-Vol Equal-Risk Capacity** ($c_i \propto 1 / \text{DnVol}_{63, i}$).
2. **Independent Qualification Gate:** An asset only receives capital if **both** its empirical macro-kernel + trend score is positive (`score > 0`) **and** it beats `SHY` (`cash_hurdle > 0`). Otherwise its weight is **`0.0%`** and its capital flows straight into `SHY`.
3. **Asset-Class-Specific Downside-Vol Overlay:**
   * **Sovereign Bonds (`IEF`, `TLT`):** Scaled by their own **`8%` DnVol target + `Rate Shock`** (NOT equity `HF-FCI`, because bonds are driven by `Rate Shock` `t = +7.97`).
   * **Corporate Credit (`LQD`, `HYG`):** Scaled by their own **`10%` DnVol target + `HF-FCI` + `0.5 × Rate Shock`**.
   * **Equities & Real Assets (`SPY`, `EFA`, `EEM`, `GLD`, `DBC`):** Scaled by their own **`15%` DnVol target + `HF-FCI` + `ER_63d` complacency cap**.

---

## 3. Empirical Result vs. Old `60/40`-Anchored Allocator (`2001–2026`, 10 bps)
* **25-Year Sharpe:** Improved from `0.900` (`60/40`-anchored) → **`0.941` (Benchmark-Free Independent)**, **`DSR = 99.9%`**.
* **Out-of-Sample (`2022–2026`) Max Drawdown:** Improved from `-8.44%` → **`-6.97%`** (vs. `-22.92%` for passive `60/40`).
* **Prior Literature:** Combines **Risk Parity / Inverse Volatility Weighting** (Qian 2005 *PanAgora*; Asness–Frazzini–Pedersen 2012 *FAJ*) with **Trend + Cash-Hurdle Absolute Momentum** (Antonacci 2014; Moskowitz–Ooi–Pedersen 2012 *JFE*) and **Asset-Specific Volatility Management** (Moreira–Muir 2017 *JF*).
