# Amazon Demand Forecasting — Interview Cheatsheet

> Use this **in the room**; [ml-interview.md](ml-interview.md) is for revision and [README.md](README.md) for depth.
> Round: **Amazon ML / Science Application** (45–60 min). Goal: customer + cost → quantile decision → censored target → global probabilistic model → honest backtests, $ simulation and SKU-cluster experiment. The system is only a sketch. Weave in Leadership Principles.

---

## Part A — One-page spoken version

### Minute plan
| Min | Do | Checkpoint question to the interviewer |
|---|---|---|
| 0–7 | Who's hurt (stockouts vs overstock); metric tree in $ and in-stock | "Is the pain stockouts on fast movers, or overstock on slow / new items?" |
| 7–12 | Formulation: distribution → newsvendor quantile | "OK if I frame the forecast as feeding an order-quantity decision?" |
| 12–24 | **Quantile loss ↔ newsvendor** (deep dive 1) + censored target | "Want the derivation?" |
| 24–34 | Model ladder: naive → quantile GBDT → MQ-CNN/Transformer → foundation model | "Should I go into cold start?" |
| 34–44 | **Backtesting + experiment design** (deep dive 2) | — |
| 44–50 | Sketch, guardrails, stability, next steps | "Anything to revisit?" |

### Must-say lines
**Customer**
- "Customers feel stockouts; the business pays for overstock. The costs are asymmetric, so I need the **distribution** of demand, and the order is a quantile of it."

**Formulation**
- "A global model across all products that outputs quantiles for every horizon at once, trained with quantile loss. The order quantity is the critical-ratio quantile of lead-time demand: cu / (cu + co)."

**Target**
- "The target is **unconstrained demand**. When an item is out of stock, sales understate demand, and training on raw sales under-forecasts exactly the items that sell out, which causes more stockouts. I mask, impute from page views, or use a censored loss."

**Model**
- "Baseline: seasonal naive and ETS. Then a global quantile GBDT. Then an MQ-CNN/Transformer encoder–decoder with planned price, promotions and holidays as known-future inputs. For new items, attribute-based cold start or a zero-shot foundation model like Chronos-2."

**Evaluation**
- "Rolling-origin backtests with as-planned covariates: weighted quantile loss at P50 and P90, coverage, bias, by slice. Then replay buying in a simulator to get dollars and in-stock. Then a SKU-cluster experiment, months long because of lead times."

**System (sketch only)**
```
nightly: as-of features → global quantile model (GPU batch) → guardrails → lead-time demand (sample paths)
       → newsvendor / RL policy → POs → log forecasts by creation date → backtests → weekly retrain
```

**Leadership Principles to use (one line each)**
- **Customer Obsession:** in-stock on what customers view.
- **Frugality:** holding cost.
- **Dive Deep:** censored demand.
- **Are Right, A Lot:** simulate before experimenting.

### Numbers card
| Number | Derivation | Use |
|---|---|---|
| ~100M series | SKU × region | global model; batch inference |
| ~190 GB/run | 100M × 52 h × 9 q × 4 B | S3 + DynamoDB lookups |
| ~28 GPU-hours | 100M × 1 ms | ~30–50 GPUs for an hour on Spot |
| τ = 0.88 | cu = $6, co = $0.80 → 6 / 6.8 | order up to ~P88 of lead-time demand |
| ~47k SKU-weeks/arm | 16·p(1−p)/δ², p = 0.92, δ = 0.005 | × design effect for clusters |

### Generic version ("forecast demand for a retailer")
Same flow. Say "a global deep quantile forecaster (e.g. MQ-CNN or a time-series foundation model)" and "a planning simulator". Cite Amazon's MQ-RNN and Chronos papers as public work.

---

## Part B — Deep-dive drills

### Deep dive 1: quantile loss, newsvendor and censored demand

**Why they go here:** it connects the ML loss to the business decision. That's the signature AS insight for forecasting.

**Derive at the whiteboard:**
1. **Newsvendor cost:** C(q, D) = cu (D − q)⁺ + co (q − D)⁺.
2. **Minimize the expectation:** dE[C]/dq = −cu P(D > q) + co P(D < q) = 0 ⇒ **F(q*) = cu / (cu + co)**.
3. **Pinball loss:** ρ_τ(y, q) = τ (y − q)⁺ + (1 − τ)(q − y)⁺. Same first-order condition ⇒ F(q) = τ. With τ = cu / (cu + co), the pinball loss is the newsvendor cost / (cu + co). **Training on quantile loss is training on the decision cost.**
4. **Multiple quantiles at once (MQ):** sum ρ over τ ∈ {0.1, …, 0.9} and horizons h = 1…H. Direct multi-horizon means no autoregressive error compounding.
5. **Lead time:** the decision needs D over lead time L (random). Quantiles don't add: draw sample paths, or forecast the aggregate horizon directly.
6. **Censoring:** in a stockout, observed sales s ≤ d. Options:
   - Mask those periods.
   - Impute d from glance views × conversion.
   - Censored loss: only penalize q < s, since demand ≥ s.
   - Without it: the model learns low demand → we buy less → more stockouts.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why not forecast the mean and add safety stock? | Assumes symmetric / Gaussian errors; wrong for skewed, intermittent demand; quantiles are directly the decision. |
| 2 | Derive the optimal quantile. | F(q*) = cu / (cu + co) from the first-order condition. |
| 2 | P90 of week 1 + P90 of week 2 = P90 of both? | No. Sample paths or a direct aggregate. |
| 3 | Sales are censored by stockouts. Exactly how? | Mask, impute from views, or censored loss; evaluate bias on stocked-out items. |
| 3 | Costs differ by SKU. One model? | Yes: predict several quantiles (or a full distribution); pick τ per SKU at decision time. |

**Traps:**
- MSE on sales.
- Adding quantiles.
- Ignoring stockouts.

**60-second answer:** "The order decision minimizes underage cost times shortfall plus overage cost times excess. Its optimum is the quantile of demand at cu / (cu + co). The pinball loss has the same first-order condition, so training with quantile loss trains on the decision cost. I predict several quantiles for every horizon in one model, pick τ per SKU, and get lead-time demand from sample paths, since quantiles don't add. The target must be unconstrained demand: sales during stockouts are censored, so I mask or impute them, otherwise popular items get under-forecast and stock out again."

### Deep dive 2: backtesting and experiment design

**Why they go here:** time-series evaluation is full of leakage traps, and online tests are slow and interfering.

**Derive at the whiteboard:**
1. **Rolling origin:** pick creation dates t₁ < t₂ < … For each, build features as of tᵢ (including **as-planned** prices / promos, not as-happened), forecast h = 1…H, score against actuals.
2. **Metrics:**
   - wQL_τ = 2 Σ ρ_τ(y, q_τ) / Σ |y| (scale-free across items).
   - **Coverage:** share of y in [P10, P90] ≈ 80%.
   - **Bias:** Σ(P50 − y) / Σ y.
   - MASE vs seasonal naive.
   - Slice by horizon, velocity, lifecycle, promo, peak.
3. **Decision simulation:** run the buy policy on each forecast through an inventory simulator (lead times, MOQs) → holding $, lost sales $, in-stock rate. The decision metric decides, not wQL alone.
4. **Online experiment:**
   - Randomize **SKU clusters** or regions, because shared FC capacity, budgets and vendors make SKUs interfere.
   - Metrics: in-stock (glance-view weighted), inventory $, PO volatility.
   - Duration ≥ lead time + sell-through, i.e. months.
   - Power: n_eff ≈ 16·p(1−p)/δ² ≈ 47k SKU-weeks per arm for p = 0.92, δ = 0.5 pp; × design effect 1 + (m − 1)ρ.
5. **Calibration fix:** if coverage is off, apply conformal or quantile recalibration on recent residuals.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why not a random train/test split? | Leaks the future; time-series needs rolling origin. |
| 2 | Backtest great, live poor. Why? | As-happened covariates in the backtest (actual promo), look-ahead features, overrides, regime shift. |
| 2 | wQL improved but cost got worse. | Improvement at the wrong quantiles / horizons for the decision; trust the decision simulation. |
| 3 | Why cluster randomization? | SKUs share capacity and budgets → interference biases SKU-level A/B. |
| 3 | Readout takes 3 months. How do you speed it up? | Decision simulation as a strong prior; early proxies (forecast error, order changes); sequential testing. |

**Traps:**
- Random splits.
- As-happened covariates.
- Judging by MAPE on intermittent series (it blows up near 0).

**60-second answer:** "I backtest with rolling origins: forecast as of many past dates, using only what was known then, including the planned rather than actual promotions. I score weighted quantile loss at P50 and P90, interval coverage and bias by slice. Because the goal is cost, I replay buying through an inventory simulator to get holding and lost-sales dollars. Online, I randomize SKU clusters to avoid interference through shared capacity, and run for at least the lead time plus sell-through, sized with a power calculation and a design effect."

### Backup deep dive: cold start for new products
Use attributes (type, brand, price band, text / image embeddings) → nearest launched items → their launch curves, scaled by pre-launch signals (pre-orders, page views). Or zero-shot a foundation model with covariates. Widen intervals. Evaluate on items launched after the cutoff, for the first 8 weeks.

### Fundamentals they may pivot to
ETS / ARIMA basics · seasonality and differencing · MASE / MAPE pitfalls · pinball loss · conformal prediction · hierarchical reconciliation (bottom-up / MinT) · newsvendor and safety stock · Croston for intermittent demand.
