# Amazon Demand Forecasting — System Design

> Probabilistic demand forecasts for hundreds of millions of products × regions, up to a year ahead. They drive how much to buy, where to place it, and how many people and trucks to plan for. The forecast is only half the system: the other half turns quantiles into **cost-optimal buying decisions**.
> **Status:** as of Nov 2026. Medium depth: general mechanisms first, with a few headline Amazon facts cited. Internals that aren't public are **labeled assumptions** ([Facts vs assumptions](#14-facts-vs-assumptions)).
> **Interview script:** [ml-interview.md](ml-interview.md) is the 10-step Amazon ML / science application version · [cheatsheet.md](cheatsheet.md) is the in-the-room version.

| Offline: data, models & training | Online: forecast → buying decision | Deployment on AWS |
|---|---|---|
| ![offline](offline.svg) | ![online](online.svg) | ![deployment](deployment.svg) |

**Clean single-page view** (the whole online path, the decision math and the feedback loops on one light page):

![online-clean](online-clean.svg)

---

## Contents
1. [30-second summary](#1-30-second-summary)
2. [What changed recently](#2-what-changed-recently)
3. [Requirements](#3-requirements)
4. [Scale & back-of-envelope](#4-scale--back-of-envelope)
5. [Offline components](#5-offline-components)
6. [Online components](#6-online-components)
7. [Deployment architecture](#7-deployment-architecture)
8. [Request walkthrough (1–9)](#8-request-walkthrough-19)
9. [Key design decisions & trade-offs](#9-key-design-decisions--trade-offs)
10. [Failure modes & mitigations](#10-failure-modes--mitigations)
11. [Metrics & experimentation](#11-metrics--experimentation)
12. [How it evolves](#12-how-it-evolves)
13. [Likely interview questions](#13-likely-interview-questions)
14. [Facts vs assumptions](#14-facts-vs-assumptions)
15. [References](#15-references)

---

## 1. 30-second summary

> "Inventory decisions need a **distribution** of future demand, not a point forecast. Running out costs a lost sale; holding too much costs storage and markdowns. So the system has two parts.
> - **Forecasting:** one **global** deep model is trained across hundreds of millions of series (SKU × region). It's an MQ-style encoder–decoder that emits **all horizons × quantiles at once**, trained with **quantile (pinball) loss**.
>   - Inputs: history, known-future covariates (planned price, promos, holidays, Prime Day) and static attributes.
>   - The training target is **unconstrained demand**: stockout periods are de-censored, because sales during a stockout understate demand.
>   - New and sparse items use attribute-based cold start or a zero-shot foundation model like **Chronos-2**.
> - **Decisions:** forecasts over the lead time become a lead-time demand distribution. The order quantity is the **critical-ratio quantile** (newsvendor), q* = F⁻¹(cu / (cu + co)), or an RL policy trained in a simulator.
>
> Evaluation uses rolling-origin backtests on weighted quantile loss, plus a **decision simulation** in dollars. Launches are tested by randomizing SKU clusters."

**Five things to remember:**
1. **Quantiles, not means:** the pinball loss for quantile τ is exactly the newsvendor cost with τ = cu / (cu + co).
2. **Global model:** cross-learning across series handles cold start, scale and intermittency better than per-series ARIMA.
3. **Censored demand:** sales ≠ demand when out of stock → de-censor the target.
4. **Known-future covariates:** price and promo plans are inputs, so the forecast is conditional on the plan (what-if).
5. **Forecast → decision:** evaluate in $ cost via simulation, not just forecast error.

---

## 2. What changed recently

Amazon's own account (Amazon Science, 2021) of how the forecasting model evolved:

| Era | Method | Limitation it fixed |
|---|---|---|
| 2008 | Textbook per-series time series (+ seasonality, elasticity add-ons) | — (failed on new and seasonal items) |
| ~2010s | **Sparse Quantile Random Forest** (one model across products) | Cross-product learning; still manual features |
| 2013–15 | Feed-forward NN with **multi-horizon quantile loss** | Reported 15× accuracy improvement over the prior system |
| 2016–18 | **MQ-RNN / MQ-CNN** (multi-horizon quantile recurrent / convolutional forecaster) | Learned features; beat a dozen legacy systems |
| 2017–20 | **MQ-Transformer**: horizon-specific attention, learns from its own past errors, lower forecast volatility (~3.9% P90 loss gain reported) | Event effects, volatility |
| 2021+ | **Deep RL for inventory** (Deep Inventory Management, Direct Backprop with a differentiable simulator) | Optimize cost directly, not forecast error |
| 2024–25 | **Chronos** (2024) and **Chronos-2** (Oct 2025; 120M-param encoder, covariates, multivariate, zero-shot; open weights) | Foundation models for sparse / new series and fast prototyping |

---

## 3. Requirements

### Functional
| # | Requirement |
|---|---|
| F1 | Probabilistic forecasts (e.g. P10 … P90) per SKU × node × week, horizons 1–52 weeks |
| F2 | Condition on planned price, promotions, events (what-if scenarios for planners) |
| F3 | Forecast new products with no history |
| F4 | Forecasts at different levels (SKU, category, region, national) must be consistent |
| F5 | Convert forecasts into buy quantities, placement and labor plans under constraints (MOQ, case packs, capacity) |
| F6 | Planner overrides with audit trail |

### Non-functional
| Property | Target (illustrative) |
|---|---|
| Throughput | ~100M+ active series nightly within a ~3 h window |
| Freshness | Daily forecasts; models retrained weekly |
| Stability | Forecasts shouldn't swing day to day (re-ordering costs) |
| Availability | On failure, use the last good forecast; never miss a buying cycle |
| Cost | Batch GPU on Spot; inference cost per series is tiny |

---

## 4. Scale & back-of-envelope

*All numbers are assumptions unless cited.*

| Quantity | Estimate | Implication |
|---|---|---|
| Products | 400M+ sold (Amazon, 2019 talk) | Global model, not per-series models |
| Active series | ~100M SKU × region | Batch inference, sharded by series |
| Output size | 100M × 52 horizons × 9 quantiles × 4 B | **~190 GB per daily run** → S3, DynamoDB for lookups |
| Inference | ~1 ms per series batched on GPU → 100M × 1 ms = 28 GPU-hours | ~30–50 GPUs for ~1 h; Spot capacity |
| Training data | 100M series × ~3 years × weekly ≈ 15B points | Sample windows; FSx for fast reads; multi-GPU |
| Lead-time sampling | 100M series × 1k Monte Carlo paths | CPU batch; vectorized |

**Takeaway:** compute is cheap per series. The hard parts are **targets (censoring), covariates, evaluation, and the decision layer**.

---

## 5. Offline components

### 5.1 Data
Sales history, availability / stockouts, prices and promos, catalog attributes, calendar and events, inventory and lead times.

### 5.2 Targets & features
- **Unconstrained demand:** during stockouts, observed sales are a lower bound. Options:
  - Impute from glance views × conversion.
  - Treat the period as censored in the likelihood.
  - Drop the period and mask the loss.
- **Known-future covariates:** planned price, promos, holidays, Prime Day.
- **Static covariates:** type, brand, region, embeddings.
- **Hierarchy:** SKU → category → total; FC → region → country.
- **As-of snapshots:** features exactly as known on each forecast-creation date, for honest backtests.
- **Scaling:** per-series normalization so one model fits 1 and 10⁶ units/week.

### 5.3 Global representation
- **Global model** across all series: cross-learning, cold start, scale.
- **Cold start:** attributes + similar items' launch curves.
- **Intermittent demand:** many zeros → quantile loss handles it; or a negative-binomial likelihood (DeepAR style).
- **Event encodings:** event indicators as positional encodings (MQ-Transformer).
- **Foundation models:** Chronos tokenizes scaled values and pretrains on many datasets → zero-shot. Chronos-2 adds covariates and multivariate inputs via group attention.
- **Reconciliation:** bottom-up, MinT, or learned, so the levels add up.

### 5.4 Forecast models
| Model | Idea | When |
|---|---|---|
| Seasonal naive / ETS | baseline | sanity check, MASE denominator |
| Quantile random forest | trees per quantile across products | strong tabular baseline |
| **MQ-RNN / MQ-CNN** | encoder over history; global + local MLP decoders output every horizon × quantile | production workhorse (2016–) |
| **MQ-Transformer** | decoder–encoder attention per horizon; feedback from past errors | events, less volatility |
| DeepAR | autoregressive RNN with a parametric likelihood (sample paths) | when you need joint sample paths |
| **Chronos-2** | pretrained encoder; zero-shot quantiles | sparse / new series, quick baselines |

**Pinball loss:** L_τ(y, q) = τ (y − q)⁺ + (1 − τ)(q − y)⁺, summed over quantiles and horizons.

### 5.5 Decision models
- **Newsvendor:** single period; q* = F⁻¹(cu / (cu + co)).
- **Lead-time demand:** sum over lead time + review period using **sample paths**. Quantiles don't add: P90(A + B) ≠ P90(A) + P90(B).
- **Placement:** multi-echelon (national buy → regional placement) trading transport vs delivery speed.
- **RL (Direct Backprop):** build a differentiable simulator from history and optimize the policy's cost by gradient. Amazon reports it beats newsvendor baselines in simulation and deployments.
- **Constraints:** MOQs, case packs, capacity, budgets.
- **Volatility control:** penalize forecast revisions as the target date approaches.

### 5.6 Evaluation & release
- **Rolling-origin backtests** at many creation dates.
- **Metrics:** weighted quantile loss (wQL) at P50 / P90, coverage, bias, MASE.
- **Slices:** new vs mature, fast vs slow, promo vs non-promo, peak weeks.
- **Decision simulation:** replay buying with the new forecast → holding + stockout $ and in-stock rate.
- **Online:** SKU-cluster or region experiments (months-long because of lead times); category-by-category rollout; no switch right before peak.

---

## 6. Online components

"Online" here is a **nightly planning run** plus on-demand what-if APIs.

1. **Consumers & access:** buying, placement, labor, transport, pricing, vendors. Access via API Gateway, Cognito, QuickSight, schedulers.
2. **Planning context:** SKU, node, horizon, lead-time distribution, inventory position, planned price and events, cost parameters.
3. **Forecast models:** MQ-Transformer for mature items, Chronos-2 / cold-start for sparse and new items, event uplift, reconciliation, intermittent handling. Batch GPU inference.
4. **Guardrails:** bounds vs history and peers, quantile crossing, volatility limits, anomaly flags, stockout awareness, logged overrides, last-good fallback.
5. **Lead-time demand:** Monte Carlo over sample paths and random lead times.
6. **Buy policy:** newsvendor or RL, with constraints and placement.
7. **Cost trade-off:** critical ratio → target quantile per SKU × node.
8. **Outputs:** POs, transfers, labor plans, alerts, what-if results, vendor forecasts.
9. **Publish & log:** versioned forecasts and decisions; actuals joined daily for metrics and the next training set.

**Fallbacks:**

| Failure | Fallback |
|---|---|
| Model run fails | Last good forecast |
| Data late | Skip the run, hold buys |
| Guardrail trips | Planner review |
| New item | Cold-start model |

---

## 7. Deployment architecture

| Layer | Services | Why |
|---|---|---|
| Access | Cognito / IAM, API Gateway, internal ALB, QuickSight, MWAA schedulers | Internal users and systems; scheduled runs |
| Compute | **AWS Batch / SageMaker Batch Transform on GPU Spot** (nightly inference), SageMaker endpoint (Chronos-2 what-if), optimizer + simulator on Batch | Batch-first; elastic, cheap |
| Services | EKS: planning orchestrator, forecast API, guardrails, buy policy, order generator, audit logger | Planner-facing APIs + run DAG |
| Stores | S3 lake, Redshift, DynamoDB (forecast lookup), Aurora (planning parameters), FSx for Lustre (training I/O), in-house inventory system | Columnar history + fast lookups |
| Data pipeline | Kinesis → Firehose → S3; Glue / EMR ETL to demand tables; AppFlow for vendor / external feeds | Daily demand + covariates |
| Training | EMR (windows, as-of snapshots), SageMaker Training (P5 / Trainium), Model Registry, Batch backtests, CodePipeline, MWAA | Weekly retrain with backtest gates |
| Ops | CloudWatch (run SLAs), QuickSight accuracy dashboards, cluster experiments, Spot autoscaling, IAM / KMS, last-good fallback | Reliability of the daily cycle |

### GCP ↔ AWS mapping
| Role | AWS | GCP |
|---|---|---|
| Batch inference | AWS Batch / SageMaker Batch Transform | Cloud Batch / Vertex AI batch prediction |
| What-if endpoint | SageMaker (JumpStart Chronos-2) | Vertex AI endpoints (e.g. TimesFM) |
| Warehouse / lake | Redshift, S3 | BigQuery, Cloud Storage |
| Lookups / params | DynamoDB, Aurora | Bigtable, Cloud SQL / AlloyDB |
| ETL | Glue, EMR, AppFlow | Dataproc, Dataflow, Data Fusion |
| Orchestration | MWAA, Step Functions | Cloud Composer, Workflows |
| BI | QuickSight | Looker |
| Training | SageMaker on P5 / Trainium | Vertex AI on TPU / GPU |

---

## 8. Request walkthrough (1–9)

Nightly run for a phone charger (SKU) in the US-West region, with Prime Day 6 weeks out.

1. **Scheduler (MWAA)** triggers the run; planners can also call the forecast API for what-ifs.
2. **Context:** 2 years of history (3 weeks stocked out last month → de-censored), planned 20% Prime Day discount, vendor lead time ~4 weeks (variable), 1,200 units on hand, 800 inbound.
3. **Forecast:** MQ-Transformer emits P10 … P90 for 52 weeks; the Prime Day week shows a 3–4× uplift from the event + price covariates.
4. **Guardrails:** quantiles monotone; uplift within the range of similar past events; revision vs yesterday within limits.
5. **Lead-time demand:** sample paths over 4 weeks of lead time + 1 week of review, with random lead time → demand distribution.
6. **Buy policy:** cu = $6 lost margin, co = $0.80 holding → critical ratio 0.88 → order up to the P88 of lead-time demand, rounded to case packs and the MOQ.
7. **Cost trade-off check:** the expected $ cost under the policy is logged for audit.
8. **Outputs:** a PO for 5,400 units to the vendor; placement split across 3 FCs; labor plan updated.
9. **Publish & log:** forecast + decision versions → S3 / Redshift; actual sales joined daily; Prime Day accuracy reviewed after the event.

---

## 9. Key design decisions & trade-offs

| Decision | Chosen | Why | Cost |
|---|---|---|---|
| Output | Quantiles per horizon (direct multi-horizon) | Decisions need distributions; no error accumulation | Quantile crossing; no joint paths |
| Model scope | Global model across series | Cold start, scale, shared seasonality | Needs scaling; can underfit idiosyncratic series |
| Target | Unconstrained (de-censored) demand | Sales during stockouts understate demand | Imputation error |
| Covariates | Known-future plans as inputs | What-if; promo effects | Forecast depends on plan accuracy |
| Decision | Newsvendor → RL with a simulator | Simple, optimal for one period → richer policy | Simulator fidelity |
| Aggregation | Sample paths for lead-time sums | Quantiles don't add | Monte Carlo cost |
| Stability | Penalize revisions | Avoid whipsaw ordering | Slower response to real shifts |

---

## 10. Failure modes & mitigations

| Failure | Symptom | Mitigation |
|---|---|---|
| Censored demand treated as demand | Chronic under-forecast for popular items → more stockouts (a vicious cycle) | De-censor targets; monitor bias on items with stockouts |
| Leakage in backtests | Great offline, poor live | As-of snapshots; rolling origin; covariates "as planned" not "as happened" |
| Promo / event misses | Huge errors on Prime Day | Event encodings, similar-event priors, planner review for big events |
| Quantile crossing | P90 < P50 | Monotone heads or post-sort; guardrails |
| Adding quantiles | Over / under-buy across lead time | Sample paths for sums |
| Forecast volatility | Order churn, vendor friction | Revision penalty; smoothing; volatility-aware loss |
| Regime shift (e.g. pandemic) | All models wrong together | Short-window models, human overrides, fast retrain, wider intervals |
| Bad run | Missing forecasts | Last good forecast; hold buys; alerts |

---

## 11. Metrics & experimentation

- **Forecast:**
  - **wQL** at P50 / P90 = 2 Σ ρ_τ(y, q) / Σ |y|
  - coverage (share of actuals within P10–P90 ≈ 80%)
  - bias (Σ(q₅₀ − y) / Σ y)
  - MASE vs seasonal naive
- **Decision / business:** in-stock rate (availability), holding cost, lost-sales estimate, inventory turns, markdowns, PO volatility.
- **Slices:** new vs mature, fast vs slow, promo vs regular, peak weeks, categories.
- **Experimentation:**
  - Randomize **SKU clusters** (or regions) between old and new forecast / policy.
  - Clusters, because FC capacity and budgets are shared → interference.
  - Readouts take **months** (lead times + sell-through).
  - Decision simulation first.

---

## 12. How it evolves

- **Foundation forecasters** (Chronos-2) as a strong default for sparse series and covariate-rich what-ifs.
- **End-to-end decision learning:** train for $ cost (RL / differentiable simulators) rather than forecast error.
- **LLM-assisted planning:** planners query "what if Prime Day moves a week?" with natural language over the what-if API.
- **Joint pricing + inventory** optimization.

---

## 13. Likely interview questions

| Question | Short answer |
|---|---|
| Why quantile forecasts? | Inventory cost is asymmetric; the optimal order is a quantile of demand (newsvendor). |
| Prove the pinball loss gives a quantile. | dE/dq = −τ P(Y > q) + (1 − τ) P(Y < q) = 0 ⇒ F(q) = τ. |
| Global vs per-series models? | Global: cross-learning, cold start, scale; needs normalization; per-series only as a baseline. |
| Sales during stockouts? | Censored → impute or mask; otherwise you under-forecast exactly the items that sell out. |
| How do you evaluate? | Rolling-origin backtests, wQL / coverage / bias by slice, plus a $ decision simulation. |
| New product with no history? | Attributes + similar-item launch curves; zero-shot foundation model; widen intervals. |
| How do you sum quantiles over lead time? | You can't. Use sample paths (or a model that outputs the aggregate horizon directly). |
| How do you A/B a forecast? | Randomize SKU clusters / regions; months-long; in-stock and cost; simulate first. |

---

## 14. Facts vs assumptions

**Facts (public):**
- The Amazon Science history: 2008 textbook methods, SQRF, feed-forward quantile NN (15× improvement), MQ-RNN / MQ-CNN beating a dozen legacy systems, MQ-Transformer, and the team grown to ~200.
- 400M+ products (2019 re:MARS, as cited there).
- MQ-Transformer: horizon-specific attention, ~3.9% P90 gain, volatility work.
- Deep Inventory Management: Direct Backprop beats newsvendor / model-free RL in simulation and deployments.
- Chronos (2024); Chronos-2 (Oct 2025, 120M params, covariates, open weights, SageMaker JumpStart).

**Assumptions:** series counts, horizons / quantile sets, run windows, cadences, cost parameters, experiment design details, and the AWS mapping (Amazon uses in-house systems).

---

## 15. References

1. *The history of Amazon's forecasting algorithm*, Amazon Science 2021 — https://www.amazon.science/latest-news/the-history-of-amazons-forecasting-algorithm
2. Wen et al., *A Multi-Horizon Quantile Recurrent Forecaster* (MQ-RNN), 2017 — https://arxiv.org/abs/1711.11053
3. Eisenach et al., *MQTransformer: Multi-Horizon Forecasts with Context Dependent and Feedback-Aware Attention*, 2020 — https://arxiv.org/abs/2009.14799
4. Salinas et al., *DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks*, 2017 — https://arxiv.org/abs/1704.04110
5. Ansari et al., *Chronos: Learning the Language of Time Series*, 2024 — https://arxiv.org/abs/2403.07815
6. Ansari et al., *Chronos-2* technical report, 2025 — https://arxiv.org/abs/2510.15821
7. Chronos-2 model card (Hugging Face) — https://huggingface.co/amazon/chronos-2
8. Madeka et al., *Deep Inventory Management*, 2022 — https://arxiv.org/abs/2210.03137
9. GluonTS (probabilistic time-series library, AWS Labs) — https://github.com/awslabs/gluonts
10. Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (3rd ed.) — https://otexts.com/fpp3/
11. Wickramasuriya et al., *Optimal Forecast Reconciliation (MinT)*, 2019 — https://robjhyndman.com/publications/mint/
