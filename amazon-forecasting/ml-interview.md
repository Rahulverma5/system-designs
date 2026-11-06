# Amazon Demand Forecasting — ML / Science Application Interview Script

> **Prompt:** *"We keep running out of popular items and overstocking slow ones. How would you forecast demand to fix inventory buying?"* (Variants: forecast FC labor, forecast for a new product launch, Prime Day.)
> **Round style: Amazon ML / Science Application.** The grade is on:
> - framing a forecast as an input to a **cost-asymmetric decision**
> - designing the target (censored demand)
> - choosing probabilistic models and losses you can derive
> - backtesting honestly
> - running experiments that respect lead times and interference
>
> The system is only a sketch. For depth, see [README.md](README.md), [cheatsheet.md](cheatsheet.md) and the diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

---

## 0. Game plan

| Block | Min | What to land |
|---|---|---|
| Customer problem + metrics | 7 | in-stock for customers vs holding cost; metric tree; forecast is a means, $ cost is the end |
| Formulation + data + targets | 12 | probabilistic multi-horizon forecast → newsvendor; **censored demand**; known-future covariates; leakage-free snapshots |
| Models + losses | 12 | naive / ETS → quantile GBDT → global MQ-CNN/Transformer → foundation model for cold start; **pinball loss derivation** |
| Evaluation + experiment design | 10 | rolling-origin backtests, wQL / coverage / bias; decision simulation; SKU-cluster experiment |
| Deployment + iteration | 4 | nightly batch; guardrails; stability; retrain triggers |

**What the interviewer grades:**
1. **Customer Obsession:** in-stock is what the customer feels; overstock is waste.
2. **Framing:** forecasting distributions because the decision needs a quantile.
3. **Target rigor:** censoring, events, leakage.
4. **Modeling:** a baseline ladder; global models; you can derive the loss.
5. **Evaluation:** backtests, calibration (coverage), $ simulation; honest experiments.
6. **Dive Deep / Are Right, A Lot:** error analysis by item type and event.

**Spoken opener (30 s):**
> "Running out loses a sale and annoys the customer; holding too much costs money. The costs are asymmetric, so the right order quantity is a **quantile** of demand over the lead time, not the mean.
> - I'd build a **global probabilistic model** across all products that outputs quantiles for every horizon, trained with quantile loss on **unconstrained** demand, because sales during stockouts understate demand.
> - Inputs: history, planned price and promotions, holidays, and product attributes for cold start.
> - The forecasts feed a newsvendor-style buy policy. I'd judge success by in-stock rate and inventory cost in a backtest simulation, then a SKU-cluster experiment.
>
> Are stockouts mostly on fast movers or new items?"

---

## 1. Customer problem and business goal

| Question | Assumed answer |
|---|---|
| Where does it hurt? | Fast movers stock out around events; slow movers and new items get over-bought. |
| Decision supported? | Weekly buy quantities per SKU × region (placement and labor as extensions). |
| Horizon? | 1–52 weeks; buying uses the lead time (~2–12 weeks) + review period. |
| Costs? | Lost margin (+ customer goodwill) if short; holding, capital, markdown if long. |
| Constraints? | Nightly run; MOQs and case packs; planner overrides allowed and logged. |

**Metric tree:**
```
Customer + cost ─► total inventory cost = holding + lost sales + markdowns, at an in-stock target   ← north star
                    ├─ in-stock rate on glance-view-weighted SKUs (what customers see)
                    ├─ forecast: wQL at P50 / P90, coverage (P10–P90 ≈ 80%), bias
                    └─ stability: PO volatility, forecast revision size
Guardrails: peak-week accuracy · new-item accuracy · planner override rate
```

---

## 2. Scale and constraints (only what shapes the science)

| Fact | Number (assumed) | Scientific consequence |
|---|---|---|
| Series | ~100M SKU × region | one **global** model; per-series models don't scale or cold-start |
| History length | 0 to many years | need attribute-based cold start / zero-shot |
| Sparsity | most SKUs sell < 1/week | intermittent demand → quantile or count likelihoods |
| Lead times | 2–12 weeks, variable | lead-time demand distribution via sample paths |
| Run window | ~3 h nightly | batch inference; direct multi-horizon (no autoregressive rollout) |
| Experiment readout | months | rely heavily on backtests + simulation |

---

## 3. ML formulation and metrics

**Options considered:**

| Formulation | Pros | Cons | Verdict |
|---|---|---|---|
| Point forecast (MSE) + safety stock formula | simple | assumes Gaussian errors; wrong for skewed / intermittent demand | baseline only |
| Per-series ARIMA / ETS | interpretable | no cross-learning; fails on new / sparse | baseline / sanity |
| **Global quantile model, direct multi-horizon** | distributions, cold start, scale, no error accumulation | quantile crossing; no joint paths | **chosen for forecasts** |
| Parametric autoregressive (DeepAR) | joint sample paths | rollout cost; likelihood choice | for lead-time sums if needed |
| End-to-end decision learning (RL) | optimizes $ directly | simulator fidelity; harder to debug | **next step** (Direct Backprop) |

**Decision link (newsvendor).** With per-unit underage cost $c_u$ and overage cost $c_o$:
$$\min_q \; \mathbb{E}\big[c_u (D-q)^+ + c_o (q-D)^+\big] \;\Rightarrow\; F_D(q^*) = \frac{c_u}{c_u+c_o}$$
That is exactly the **pinball loss** with $\tau = c_u/(c_u+c_o)$, scaled by $(c_u + c_o)$. Training with quantile loss is training on the decision cost.

**Offline metrics:**
- $wQL_\tau = 2\sum \rho_\tau(y, q_\tau) / \sum |y|$ at τ = 0.5, 0.9
- **coverage** (P10–P90 should contain ~80% of actuals)
- **bias**
- MASE vs seasonal naive
- **$ cost in decision simulation**

---

## 4. Data and targets (the core of this round)

**Target design:**
- **Unconstrained demand**, not sales. During a stockout, observed sales $s \le d$. Options:
  1. Mask stocked-out periods from the loss (simple, loses data).
  2. Impute demand from glance views × typical conversion, or from similar in-stock items.
  3. Censored likelihood: the loss on $y \ge s$ (e.g. treat the stockout period as a lower bound).
- **Promotions / events:** keep the uplift *in* the target; give the model the promo as a known-future covariate.
- **Returns and cancellations:** use net demand at the order level, consistently.

**Biases and fixes:**

| Problem | Why it hurts | Fix |
|---|---|---|
| **Censoring by stockouts** | under-forecast popular items → fewer buys → more stockouts (vicious cycle) | de-censor (mask / impute / censored loss); monitor bias on stocked-out items |
| **Leakage from covariates** | using the *actual* promo / price, not the *planned* one at forecast time | as-of snapshots of plans; backtest with as-planned covariates |
| **Look-ahead in features** | aggregates computed with future data | point-in-time pipelines; rolling-origin evaluation |
| **Survivorship** | discontinued items dropped from training | keep them; model lifecycle |
| **Regime shifts** | pandemic, new competitor | recent-window weighting; wider intervals; human overrides |
| **Planner overrides** | contaminate "model accuracy" | log overrides separately; evaluate model vs human |

**Splits:** **rolling origin**: forecast as of dates t₁ < t₂ < … using only data known then, and score each horizon. Never a random split of time points. For cold start, hold out items launched after the cutoff.

---

## 5. Features and hypotheses

| Group | Examples | Hypothesis |
|---|---|---|
| History | lags, rolling means, seasonality (week of year), trend | most mature items are history-driven |
| Known future | planned price, promo type / depth, holidays, Prime Day, marketing | events drive the biggest errors |
| Static | product type, brand, price band, region, text / image embeddings | enables cross-learning and cold start |
| Availability | in-stock share of the period, glance views | separates demand from supply |
| Hierarchy | category / region aggregates | pooling helps sparse series |
| External | weather (seasonal categories), competitor price | category-specific gains |

---

## 6. Models and losses

| Step | Model | Why | Stop if… |
|---|---|---|---|
| **Baseline** | seasonal naive + ETS; safety stock from the error std | reference; MASE denominator | — |
| **1** | quantile GBDT (LightGBM with quantile objective) on lag + covariate features, global | strong, fast, tabular | horizons and events need sequence modeling |
| **2** | **MQ-CNN / MQ-Transformer**: encoder over history, decoders emit all horizons × quantiles | direct multi-horizon; learns features; events | gain over GBDT < noise in backtests |
| **3** | foundation model (Chronos-2) for new / sparse series, or as a feature | zero-shot cold start | — |
| **4** | decision layer: newsvendor → RL with differentiable simulator | optimizes $ cost | simulator mis-specified |

**Derivations to know:**
- **Pinball loss:** $\rho_\tau(y,q) = \tau(y-q)^+ + (1-\tau)(q-y)^+$. Setting the derivative of its expectation to zero:
  $\frac{d}{dq}\mathbb{E}[\rho_\tau] = -\tau\,P(D>q) + (1-\tau)\,P(D<q) = 0 \Rightarrow F(q) = \tau$.
- **MQ loss:** $\sum_{h=1}^{H}\sum_{\tau \in \mathcal{T}} \rho_\tau(y_{t+h}, \hat q_{\tau,t+h})$. Direct multi-horizon, so there's no error compounding.
- **Quantile crossing:** predict a base quantile + non-negative increments (softplus), or sort after prediction.
- **Lead-time demand:** $D_{LT} = \sum_{h=1}^{L} D_{t+h}$ with random $L$. Quantiles don't add, so draw sample paths (needs a joint model or a copula) or forecast the aggregate horizon directly.
- **Scaling:** divide by the series mean (or mean absolute scale) so a global model fits all magnitudes; rescale the outputs.

**Ablations:** event covariates on / off (peak-week wQL), de-censoring on / off (bias on frequently stocked-out items), global vs per-category models, foundation-model cold start vs attribute model (new items, first 8 weeks).

---

## 7. System sketch (only what constrains the science)

```
nightly: as-of features ─► global quantile model (GPU batch, ~100M series × 52 h × 9 q)
       ─► guardrails (crossing, bounds, volatility) ─► lead-time demand (sample paths)
       ─► newsvendor / RL policy (constraints) ─► POs ─► log forecasts + decisions + overrides
       actuals joined daily ─► backtest metrics ─► weekly retrain
```

- Batch, direct multi-horizon output fits the 3 h window.
- Logging forecasts *by creation date* is what makes honest backtests possible.
- Infra: [README §7](README.md#7-deployment-architecture).

---

## 8. Evaluation, error analysis and experiment design

**Offline (rolling-origin backtests):**
- wQL at P50 / P90, coverage, bias.
- Slices: horizon, fast vs slow, new vs mature, promo vs regular, peak weeks.
- **Decision simulation:** replay buying with the new vs old forecasts through an inventory simulator → holding + lost-sales $, in-stock rate.

**Error analysis:**

| Bucket | Example | Fix |
|---|---|---|
| Event under-forecast | Prime Day deal sells 5× | promo depth / type covariates; similar-event priors |
| Chronic bias on popular items | stockouts suppress the target | de-censoring |
| New-item misses | launch spikes | attribute / launch-curve model; wider intervals |
| Intermittent over-forecast | P50 > 0 for a 1-per-month item | quantile loss / count likelihood; check calibration of the zero mass |
| Volatile revisions | P90 swings ±40% week to week | revision penalty; smoothing; MQ-Transformer volatility work |

**Experiment design:**
- **Unit: SKU clusters** (or regions). FC capacity, budgets and shared vendors create **interference** between SKUs, so cluster-randomize.
- **Metrics:** in-stock rate (glance-view weighted), inventory holding $, lost-sales estimate, PO volatility.
- **Duration:** ≥ lead time + sell-through (often **2–3 months**), avoiding a switch right before peak.
- **Power** (in-stock rate p ≈ 0.92, MDE 0.5 pp):
  $n_{eff} \approx 16\,p(1-p)/\delta^2 = 16 \times 0.074/(0.005)^2 \approx 47\text{k}$ SKU-weeks per arm.
  Multiply by the design effect $1+(m-1)\rho$ for clustering.
- **Pre-check:** the decision simulation should predict the direction and size.

---

## 9. Production trade-offs that change the model

| Trade-off | Decision |
|---|---|
| Accuracy vs stability | penalize revisions; vendors and FCs need stable orders |
| Joint sample paths vs direct quantiles | direct quantiles for most items; sample paths where lead-time sums matter |
| Global vs specialized | one global model + category fine-tunes where data justifies |
| Automation vs planner overrides | allow overrides with reasons; measure human vs model |
| Model refresh near peak | freeze before Prime Day / Q4 |

---

## 10. Monitoring, iteration and next experiments

- **Monitoring:** daily wQL / coverage / bias by slice; drift in covariates; run SLAs; override rate; stockout share among high-traffic items.
- **Retrain triggers:** a weekly cadence plus calibration drift (coverage outside 75–85%), regime shifts, new categories.
- **Next experiments:**
  1. End-to-end RL buying (Direct Backprop) vs newsvendor.
  2. Chronos-2 as the cold-start default.
  3. Joint price + inventory optimization.
  4. Hierarchical reconciliation for national vs regional consistency.

---

## Leadership Principles to weave in

| LP | Where |
|---|---|
| Customer Obsession | in-stock on what customers view; avoid stockouts on popular items |
| Frugality | holding cost and markdowns; Spot batch compute |
| Dive Deep | censored-demand analysis; error buckets |
| Are Right, A Lot | backtests + decision simulation before experiments |
| Think Big | from forecast accuracy to end-to-end decision learning |

---

## Science deep-dive drills

| Probe | Short answer |
|---|---|
| Why predict quantiles, not the mean? | Asymmetric costs → optimal order = the critical-ratio quantile. |
| Derive why the pinball loss yields a quantile. | First-order condition: F(q) = τ. |
| Sales during stockouts? | Censored: mask, impute from views, or censored likelihood. |
| P90 for a week + P90 for the next week = P90 for two weeks? | No. Quantiles aren't additive; use sample paths or a direct aggregate forecast. |
| Coverage is 70%, not 80%. | Intervals too narrow → recalibrate (conformal / quantile recalibration), check the drift period. |
| How do you test a new forecast online? | SKU-cluster randomization, months-long, in-stock + $ cost; decision simulation first. |

**Final checklist:** Customer → Scale (constraints) → Formulation → Data & targets → Features → Models & losses → System sketch → Evaluation & experiments → Trade-offs → Iteration.
