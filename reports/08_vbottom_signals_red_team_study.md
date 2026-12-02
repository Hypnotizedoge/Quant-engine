# Substudy 08: 3-Agent Adversarial & Red-Team Study of V-Bottom Exhaustion Signals (`2001–2026`)

**Date:** `2026-12-01`  
**Panel:** 3 Independent Agents — *(1) V-Bottom Econometric Researcher, (2) Devil's Advocate Red-Team & Error Critic, (3) Market-Microstructure Literature Researcher*  
**Sample:** `N = 6,496` daily `SPY` observations (`2001–2026`, `3,249` Stress Days), strict executable `shift(1)` lag, Newey–West HAC (`lag=21/63`), Benjamini–Hochberg FDR, 5,000× non-overlapping episode bootstrap.

---

## Executive Adversarial Verdict: **REJECT as Active Buy Triggers**

1. **Zero Mean-Return Alpha Over Random Stress Buying (`q_FDR = 0.96–0.98`, Bootstrap `p = 0.454`):**
   * Discrete `3/4 Confluence` (`VIX Rollover`, `DnVol 10/21`, `HYG/IEF 10d`, `Sector Breadth >= 80%`) generates **`-0.04%` at 21d (`t = -0.06, p = 0.952`)** and **`+0.55%` at 63d (`t = +0.43, p = 0.668`)** vs. random Stress Days.
   * When overlapping daily rows (`621` days — an **`8.0×` sample-size inflation**) are collapsed to **`K = 78` independent non-overlapping episodes**, `3/4 Confluence` yields `+2.18%` 63d (`57.7%` hit rate) vs. random Stress Base `+2.11%` (**`p = 0.454`**). In deep panics (`DD ≤ -15%, VIX ≥ 30`), it **underperforms** random buying (`+4.12%` vs `+5.07%`, `p = 0.688`).
2. **30 Catastrophic Bear-Market Dead-Cat Bounce Traps (`2001–02`, `2008`, `2022`):**
   * Even **`4/4` ALL-SIGNAL CONFLUENCE** fired right before major bear-market legs down: **May 2008** (`-12.9%` 63d, `-50.3%` to trough), **March 2022** (`-18.5%` 63d), and **August 2022** (`-16.7%` 63d).
   * Total pre-bottom traps: **10 in Dot-Com** (`9/10` negative 63d, worst `-25.8%`), **12 in 2008 GFC** (worst `-29.1%` 63d / `-22.3%` 21d), and **8 in 2022 Bear** (**`8/8` negative 63d**, worst `-18.7%`).
3. **Errors & Microstructure Pitfalls Caught by Red Team & Literature:**
   * **Missing Pre-2007 Data & Duration Mismatch:** `HYG` starts `2007-04-11` (missing the entire Dot-Com bear), and `HYG` (~3.5y duration) vs `IEF` (~7.5y duration) is confounded by Treasury rate moves in 2022.
   * **Window Drop-Off ("Ghost") Artifact (*Bollerslev–Patton–Quaedvlieg 2016 HARQ*):** `SPY DnVol 10d / 21d` has only ~4–5 negative days; a single crash day rolling off Day 11 creates a fake vol collapse (`p21 = 0.829, p63 = 0.446`).
   * **Already Missed the Bounce:** `3/4 Confluence` still triggers **+7.7 trading days** after troughs, having already missed **`+11.21%`** of the bounce before executable `t+1` entry.
4. **The One Validated Finding — Continuous Crash-Risk Exhaustion (`q_FDR = 0.0074`):**
   * Un-gated continuous **`V_Smooth_Raw4`** (`t = -3.43, q_FDR = 0.0074`) and **`Sector_Breadth_Cont`** (`t = -3.48, q_FDR = 0.0074`) **halve forward 5-day crash risk** (`P(Crash ≤ -5% 5d)` drops monotonically from **`34.0%` in Q1** to **`16.4%` in Q4**, negative in all 3 decades: `-2.55 / -1.02 / -1.68`). They measure **panic fading**, NOT return alpha.

---

## 1. Non-Overlapping Independent Episode Audit (`shift(1)`, `gap ≥ 21d`, 5,000× Bootstrap)

| Signal (`2001–2026` Stress Days) | Raw Days | Independent `K` | Inflation | Mean 21d (`p21`) | Mean 63d (`p63`) | Hit 63d | Worst 63d |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Random Stress Baseline* | `2,525` | `138` | — | `+0.77%` | `+2.11%` | `59.4%` | — |
| `VIX 21d Rollover (-15%)` | `1,591` | `111` | `14.3×` | `+1.15%` (`0.088`) | `+2.49%` (`0.187`) | `63.1%` | `-35.86%` |
| `SPY DnVol 10/21 (<0.70)` | `569` | `81` | `7.0×` | `+0.33%` (`0.829`) | `+2.22%` (`0.446`) | `59.3%` | `-18.49%` |
| `HYG/IEF 10d (>+1%, 2007+)` | `672` | `70` | `9.6×` | `+1.08%` (`0.271`) | `+3.24%` (`0.082`) | `67.1%` | `-22.04%` |
| `Sector Breadth (≥80%)` | `811` | `84` | `9.7×` | `+1.55%` (`0.043`) | `+2.89%` (`0.125`) | `65.5%` | `-26.19%` |
| **`3/4 Confluence (Strict)`** | **`621`** | **`78`** | **`8.0×`** | **`+0.70%` (`0.548`)** | **`+2.18%` (`0.454`)** | **`57.7%`** | **`-27.36%`** |

---

## 2. Continuous Crash-Exhaustion Quartiles (`V_Smooth_Raw4`, Stress Days `N = 3,249`)

| `V_Smooth_Raw4` Quartile | `N` | Fwd 21d ExRet | Fwd 63d ExRet | **`P(Further ≤ -5% 5d Crash)`** |
| :--- | :---: | :---: | :---: | :---: |
| **Q1 `[0.00–0.22]` (Peak Panic)** | `812` | `+1.05%` | `+2.72%` | **`34.0%`** |
| **Q2 `[0.22–0.47]`** | `812` | `+0.89%` | `+1.83%` | **`20.2%`** |
| **Q3 `[0.47–0.73]`** | `812` | `+0.90%` | `+2.41%` | **`16.7%`** |
| **Q4 `[0.73–1.00]` (Panic Faded)** | `813` | `+0.82%` | `+2.70%` | **`16.4%`** |

---

## 3. Production Disposition
* **Do NOT wire** `V_Confluence >= 3`, `VIX Rollover`, or `DnVol 10/21` into active portfolio weights — they destroy downside protection via 30 bear-market dead-cat traps with zero return alpha (`p = 0.454`).
* **Only validated use case:** If desired, `V_Smooth_Raw4` (`q_FDR = 0.0074`) may be used strictly as a **read-only Panic-Exhaustion / Crash-Risk Meter** (showing when 5-day crash risk has halved from `34%` to `16%`), never as an equity buy trigger.
