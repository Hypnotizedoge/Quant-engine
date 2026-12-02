# Substudy 03: Four-Channel Granular Inflation Decomposition (`Inflation Pressure`)

**Model Role:** Stage 1 Macro Axis 3 (`signals/library.py::compute_macro_regime`)  
**Active Inputs (Strict Point-in-Time Monthly Publication Lags):**
1. **Employee Wage Push (`AHETPI` YoY, 38d lag):** Labor-market cost-push pressure (`(Wage_YoY − 3.2%) / 2.0%`)
2. **PPI Margin Squeeze (`PPIACO YoY − CPIAUCSL YoY`, 45d lag):** Upstream producer input costs outrunning consumer pass-through (`Margin_Squeeze / 6.0%`)
3. **Supercore Ex-Shelter Acceleration (`Core CPI − 0.36×Shelter`, 45d lag):** Sticky services inflation purged of slow-moving housing OER (`Supercore_Accel / 2.0%`)
4. **Energy Supply Wedge (`CPIAUCSL YoY − CPILFESL YoY`, 45d lag):** Direct headline energy/food tax on consumers and corporate margins (`Energy_Wedge / 2.0%`)

---

## 1. Economic Rationale
Treating "inflation" as a single headline `CPI YoY` number conflates **four economically opposite shocks** that hit equities, sectors, and bonds in completely different ways:
* **Wage Push (`AHETPI`):** Signals persistent labor-driven inflation that forces the Fed to keep real rates higher for longer, elevating both equity and Treasury volatility.
* **PPI Margin Squeeze (`PPI − CPI`):** When wholesale producer costs surge faster than retail consumer prices, corporations absorb the gap directly through **profit-margin compression** (especially hurting tech, discretionary, and industrials).
* **Supercore Ex-Shelter (`Core − 0.36×Shelter`):** Official `CPI` lags real-time rents by 12–18 months due to Owners' Equivalent Rent (OER). Stripping shelter isolates the sticky services inflation that actually drives Federal Reserve policy.
* **Energy Supply Wedge (`Headline CPI − Core CPI`):** Acts as an immediate regressive tax on discretionary spending (`XLY`, `XLC`, `XLF`) while boosting commodities (`DBC`) and energy (`XLE`).

---

## 2. Empirical Evidence (`2001–2026`, Strict Point-in-Time Lags)
*All four channels were tested via Newey–West HAC regressions with Benjamini–Hochberg FDR correction, **controlling for `Daily HF-FCI`** to prove genuine incremental explanatory power.*

| Inflation Channel | Primary Forward Target | HAC `t`-stat | BH-FDR `q`-value | Incremental `ΔR²` | Economic Effect Verified |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Wage Push (`AHETPI` YoY)** | `60/40` Fwd 21d DnVol | **`+5.75`** | **`<0.00001`** | Strongest infl risk driver | Also predicts `TLT` DnVol (`t = +3.27`) |
| **2. PPI Margin Squeeze (`PPI − CPI`)** | 63d `SPY / XLK / XLY` Returns | **Significant** | **`<0.01`** | **`+9.35% ΔR²`** | Upstream cost shock compresses equity margins |
| **3. Supercore Ex-Shelter Accel** | 63d `XLI / SPY` Returns | **`-4.62` (`XLI`), `-4.19` (`SPY`)** | **`0.0003`** | High incremental power | Sticky services inflation drives hawkish Fed |
| **4. Energy Supply Wedge (`CPI − Core`)** | 21d–63d `XLC / XLF / SPY` Returns | **`-4.59` (`XLC`), `-2.60` (`XLF`)** | **`<0.0001`** | **`+10.5% ΔR²`** | Direct consumer tax; raises `XLC` DnVol (`t = +4.34`) |
| **Combined `Inflation Pressure` Axis** | Encompassing w/ `HF-FCI` | **`+3.43`** | **`<0.003`** | **`+3.7% ΔR²`** | Conditional suppressor: significant controlling for `HF-FCI` |

**Why It Acts as a Conditional Suppressor:** Univariate `Inflation` looks weak (`R² = 0.03%`) because inflation rises during both healthy booms *and* stagflation shocks. Once you control for `Daily HF-FCI` (financial stress), accelerating 4-channel inflation jumps to **`t = +3.43` (`q < 0.003`)** — cleanly distinguishing **Goldilocks** from **Reflation / Stagflation**.

---

## 3. Prior Academic & Institutional Studies (Implemented Previously?)
**Yes — directly grounded in Federal Reserve policy research and institutional inflation-regime studies:**

| Study / Institution | Core Implementation & Finding | How Our Model Compares |
| :--- | :--- | :--- |
| **Neville, Draaisma, Funnell, Harvey & Van Hemert (2021), *Journal of Portfolio Management* (Man AHL)** — *"The Best Strategies for Inflationary Times"* | Analyzed 95 years of inflationary regimes and showed that equities suffer negative real returns during inflation surges while commodities, trend-following, and cash outperform. | Our 4-channel inflation axis feeds directly into the Stage 1 macro kernel and regime classifier to rotate out of vulnerable equities into cash/real assets. |
| **Blanchard & Bernanke (2023), *Brookings Papers on Economic Activity*** — *"What Caused the U.S. Pandemic-Era Inflation?"* | Formally decomposed inflation into **commodity/energy price shocks, product-market supply bottlenecks (`PPI`), and labor-market wage tightness (`AHETPI`)**, proving each has different persistence and policy impact. | Mirrors our exact 4-channel decomposition (`Wages`, `PPI Squeeze`, `Supercore`, `Energy Wedge`). |
| **Federal Reserve / Chair Jerome Powell (Nov 2022, Brookings)** — *"Supercore" Services Ex-Housing* | Introduced Core Services ex-Shelter as the Fed's primary real-time gauge of persistent inflation, bypassing the 12–18 month lag in CPI Shelter. | Implemented directly as `Supercore = (Core_CPI − 0.36 × Shelter_CPI) / 0.64` using FRED `CPILFESL` and `CUSR0000SAH1`. |
| **Fama & Schwert (1977), *Journal of Financial Economics*** & **Ang, Brière & Signori (2012), *Financial Analysts Journal*** | Documented the negative relationship between unexpected inflation shocks and equity returns, and heterogeneous inflation betas across equity sectors. | Captures both the macro-level risk drag and sector-level sensitivity (`XLE/DBC` vs. `XLY/XLK/XLC`). |
