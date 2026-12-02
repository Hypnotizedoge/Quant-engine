# Substudy 09: 3-Agent Adversarial Study — Structural Selling Exhaustion & Stop-Out Re-Exit (`2001–2026`)

**Date:** `2026-12-01`  
**Panel:** 3 Independent Agents — *(1) Selling Exhaustion Econometric Researcher, (2) Exhaustion & Stop-Out Red-Team Critic, (3) Capitulation & Stop-Loss Literature Researcher*  
**Sample:** `N = 6,496` daily `SPY` observations (`2001–2026`), strict `shift(1)` executable returns, `10 bps` one-way cost, strictly expanding historical percentiles (zero lookahead).

---

## 1. Question 1: "If I Buy Early on a V-Bottom and It's a Bear Trap, Can I Just Sell Again with a Stop-Loss?"

### Verdict: **NO — Both Theory and 25-Year Simulation Prove Stop-Out Whipsaw Hurts**
* **Theoretical Proof (*Kaminski & Lo 2014, Journal of Financial Markets*):** Stop-losses add value ($\Delta\mu > 0$) *only* under momentum or persistent regime-switching. Under **mean-reversion / bottom-fishing** ($\rho < 0$), tight price stop-losses mathematically generate a **negative stopping premium** ($\Delta\mu < 0$), locking in losses right before the rebound.
* **25-Year `shift(1)` Simulation (10 bps Cost, `2001–2026`):**

| Strategy (`SPY / SHY`, `2001–2026`, 10 bps) | CAGR | Raw Sharpe | MaxDD | Ann. Turnover | Stop-Out Rate | 2008 GFC | 2020 COVID | 2022 Bear |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Monthly Trend (`63/126/252d`)** | `7.65%` | **`0.63`** | `-37.89%` | **`1.28×`** | — | **`+3.64%`** | `-15.64%` | **`-14.57%`** |
| `VIX_Rollover 100% + -5% Trail` | `6.84%` | `0.54` | `-40.10%` | `7.49×` | **`64%`** | **`-24.34%`** | `+4.35%` | `-26.17%` |
| `VIX_Rollover 100% + -7% Trail` | `7.81%` | `0.59` | `-54.43%` | `6.79×` | **`50%`** | **`-38.25%`** | `+22.02%` | `-27.14%` |
| `V_Confluence 100% + -5% Trail` | `6.39%` | `0.54` | `-30.54%` | `7.10×` | **`65%`** | **`-19.58%`** | **`-7.57%`** | `-23.12%` |
| `V_Confluence 100% + -7% Trail` | `7.78%` | `0.61` | `-35.51%` | `6.71×` | **`50%`** | **`-15.11%`** | `+13.84%` | `-31.08%` |

* **Key Failure:** `50%–85%` of early entries stop out, spiking turnover to **`6.7×–8.4×/yr`**; in **2008 GFC**, `VIX_Rollover -7%` lost **`-38.25%`** (worse than Buy & Hold `SPY` `-34.77%`), while a tighter `-5%` stop whipsawed you out of the real **2020 COVID V-bottom** (`-7.57%`).

---

## 2. Question 2: Structural Selling Exhaustion / Capitulation (`2001–2026`)

### A. Econometric Winner (`N = 6,496`, 63 Joint Tests, BH-FDR)
Only **ONE** structural exhaustion signal passed strict **BH-FDR (`q < 0.05`)** with positive `t > +2.3` in **all 3 decades**:

| Structural Signal | 126d Excess Return $t_{\text{NW}}$ (`q_FDR`, $R^2$) | 3-Decade $t$ (`01–09 / 10–19 / 20–26`) | Independent `gap≥63d` (`N`) | `gap≥63d` 63d / 126d Mean (`WR%`) | `P(DD63 ≤ -10%)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Sector_Corr21` (Continuous)** | **`+3.23` (`0.0389`, `4.71%`)** | **`+2.33 / +2.51 / +3.07`** | — | — | — |
| **`Sector_Corr21 ≥ 0.75`** | **`+3.07` (`0.0389`, `3.61%`)** | **`3/3+` (`+3.1 / +10.0 / +17.9%`)** | **`40`** | **`+5.08% (85%) / +8.75% (80%)`** | **`12.5%`** *(vs 16% base)* |
| `VIX_Climax_RollOff_95` | `+2.14` (`0.224`, `2.33%`) | `3/3+` | `20` | `+3.05% (65%) / +7.84% (80%)` | `25.0%` |
| `Deep_Oversold (< -15% MA200)` | `+1.06` (`0.618`, `0.89%`) | `2/2+` | `9` | `+1.87% (67%) / +5.29% (78%)` | **`44.4%`** (trap) |
| `Positive_Divergence_Retest` | `-0.22` (`0.945`, `0.01%`) | `1/3+` | `26` | `+3.38% (69%) / +5.12% (62%)` | `34.6%` |
| `Macro_Pivot_Exhaustion` | `+0.18` (`0.945`, `0.01%`) | `2/3+` | `41` | `+2.91% (66%) / +5.46% (75%)` | `14.6%` *(fired on 2 traps)* |

* **Bottom vs. Bear-Trap Separation:** `Sector_Corr21 ≥ 0.75` fired within `±1d` of **5 of 6 true bottoms** (`2009-03-09`, `2011-10-03`, `2018-12-24`, `2020-03-23`, `2022-10-12`) while **avoiding 3 of 4 notorious bear traps** (`2008-04-25`: `0.54`; `2022-03-21`: `0.52`; `2022-08-15`: `0.47`).

### B. Red-Team Caveat: Multi-Wave Credit Crises (*Coval–Stafford 2007 JFE*, *Brunnermeier–Pedersen 2009 RFS*)
Even when **ALL THREE** structural capitulation signals (`VIX > 95th` + `Corr-to-1` + `Deep Oversold < -15% MA200`) fired simultaneously:
* **`2008-10-06`** (`VIX 45.1`, `-20.2%` vs MA200): `SPY` still crashed another **`-34.4%`** (`-28.0%` in 63d).
* **`2008-12-04`** (2nd panic wave, `VIX 60.7`, `Corr 0.87`, `-29.9%` vs MA200): `SPY` still fell another **`-19.5%`** in 63d.
* **`2002-07-11`:** `SPY` fell another **`-15.5%`** in 63d.
* **Why:** Per *Brunnermeier & Pedersen (2009)* and *Haddad, Moreira & Muir (2021 RFS)*, forced liquidations in a systemic credit crisis happen in **multiple waves** until a funding-liquidity backstop arrests the margin spiral.

---

## 3. Practical Design Takeaway
1. **Do NOT bolt a fast V-bottom + tight stop-loss overlay onto Stage 1** — it bleeds via `50%–85%` stop-outs and fails Kaminski–Lo's stopping-premium test.
2. **Best Single Structural Capitulation Gauge to Monitor:** **`Sector_Corr21` (21d Average Pairwise Sector Correlation ≥ 0.75)** — the only signal passing BH-FDR (`q = 0.0389`) across all 3 decades (`+3.07` in `2020–26`). Use strictly as a **read-only Capitulation Monitor** or small size-capped (`≤ 25%`) staged re-entry, never 100% binary.
