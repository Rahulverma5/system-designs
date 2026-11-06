# Google Search Ads — ML System Design Interview Script

> **Prompt:** *"Design the system that picks, prices and serves ads on Google Search, including CTR prediction."*
> **Round style: Google ML System Design.** The grade is on the end-to-end system: how data becomes a model, how the model serves under ~60 ms at 250k QPS, and how clicks, conversions and money flow back without loss or double counting. Modeling matters, but keep it to what drives system decisions.
> For depth, see [README.md](README.md) and the diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

---

## 0. Game plan

| Block | Min | What to land |
|---|---|---|
| Requirements + scale | 7 | parallel to organic; ~60 ms p99; ~115k avg / ~250k peak QPS; ~1k candidates → 100M+ predictions/s |
| ML formulation + data | 8 | pCTR / pConv as **calibrated** probabilities; exactly-once impression↔click join; delayed conversions |
| Architecture + model | 15 | **draw it:** query path (retrieve → eligibility → predict → bid → auction → creative), event path (join → counters → billing → labels), training path (continuous) |
| Evaluation | 7 | log loss + calibration per slice → auction simulation → A/B + long-term holdbacks |
| Serving + monitoring | 8 | TPU batching, fail-open to no ads, budget counters, churn, calibration drift, rollback |

**What the interviewer grades (Google ML SD):**
1. Requirements and scale numbers that **drive** architecture choices.
2. A clean diagram with **three loops**: serving, events/billing, training.
3. Data correctness: joins, labels, sampling, skew.
4. Serving under latency: batching, caching, timeouts, degradation.
5. Evaluation that respects the marketplace (auction simulation, holdbacks).
6. Monitoring and safe rollout.

**Spoken opener (30 s):**
> "Ads run in parallel with organic search and must never slow it down or break it, so I'd budget ~60 ms p99 and fail open to no ads.
> - **Query path:** query understanding → keyword and semantic retrieval (~10k) → eligibility on targeting, budget and policy (~1k) → batched pCTR / pConv on TPUs → Smart Bidding turns targets into per-query bids → Ad Rank auction with thresholds → creative assembly.
> - **Event path:** impressions and clicks are joined exactly once, feeding billing, budget counters and training labels.
> - **Training path:** the CTR model trains continuously because the data drifts by the hour. Calibration is monitored per slice because price depends on pCTR.
>
> Let me confirm scope and size it."

---

## 1. Clarify the problem

| Question | Assumed answer |
|---|---|
| Surface? | Google Search results page (top / bottom slots). Shopping, YouTube and AI Overviews share components but are out of scope. |
| Which part? | End to end: retrieval → prediction → bidding → auction → serving → logging / billing / training. |
| Pricing model? | Cost per click (CPC); second-price-like (pay the minimum to keep the position). |
| Latency? | ~60 ms p99 for ads, in parallel with organic; timeout → organic only. |
| Freshness? | Campaign edits live in minutes; models reflect new clicks within minutes to hours. |
| Correctness? | **Exactly-once billing**; refunds for invalid clicks; budgets not overspent beyond policy. |
| Privacy? | Consent-aware conversion measurement; hashed PII only. |

- **Online vs batch:** prediction is online per query (context-dependent); creative assets and LLM-derived features are generated offline.
- **Out of scope:** advertiser UI, invoicing, display / video ads.

---

## 2. Estimate scale

$$QPS_{avg} = \frac{10\text{B ad requests/day}}{86{,}400} \approx 115\text{k}, \quad QPS_{peak} \approx 250\text{k}$$

| Quantity | Math | Result → architecture decision |
|---|---|---|
| Predictions | 1k candidates × 115k QPS | **~115M/s avg** (~250M/s peak) → batched TPU inference, distilled model, µs per candidate |
| Model compute | 250M/s × ~2 MFLOP | ~500 TFLOP/s → tens of TPU chips per region before redundancy. **Embedding-lookup bandwidth usually binds**, not FLOPs |
| Embeddings | billions of params × 4 B | tens of GB per model → sharded across TPU host memory / HBM |
| Impression logs | 10B × ~2 KB | **~20 TB/day** → Pub/Sub → Dataflow → BigQuery; downsample non-clicks |
| Clicks | ~2% of ~30B impressions | ~600M/day ≈ 7k/s → click server + exactly-once join + ledger writes |
| Training data | 100B+ examples over months | continuous training over a stream, not full retrains |
| Campaign DB | hundreds of millions of keywords / ads | sharded, strongly consistent (Spanner / F1); serving index rebuilt within minutes |
| Budget counters | millions of campaigns, 7k+ clicks/s | in-memory counters + async reconciliation to the ledger |
| Latency | QU 5 · retrieval 10 · eligibility 3 · predict 15 · bid + auction + creative 8 · slack 19 | **≈ 60 ms p99** |

---

## 3. ML formulation and metrics

- **Core models:**
  - **pCTR(query, ad, slot, context):** binary classification, log loss. Output must be a **calibrated probability**, because it multiplies the bid.
  - **pConv / value:** feeds Smart Bidding; labels are delayed by days.
  - **Quality components:** ad relevance and landing-page experience.
  - **Invalid-click classifier.**
- **Ranking rule (not learned end to end):** Ad Rank ≈ f(bid × quality, thresholds, context, asset impact). Smart Bidding: bid ≈ tCPA × pConv, or E[value] / tROAS.
- **Offline metrics:** log loss, AUC, **calibration bias** = Σp / Σy − 1 per slice, prediction churn between retrains.
- **Business metrics:** RPM (revenue per 1k queries), advertiser conversions at target CPA / ROAS, user ad CTR.
- **Guardrails:** long-term ad blindness (holdback CTR), bad-ad rate, latency, spend stability.

**Why calibration, not AUC:** the auction uses the *value* of pCTR. A model that ranks perfectly but over-predicts by 10% overcharges or misallocates every auction.

---

## 4. Data collection and labeling

- **Logging contract (serving side):** every impression logs query, ad, slot, format, **served pCTR / pConv**, price, model version, the features used, and a unique impression ID.
- **Click labels:**
  - Click server → gclid → **exactly-once stream join** of impression ↔ click (Photon-style), possibly across datacenters.
  - The same join feeds billing *and* training, so labels and money agree.
- **Conversion labels:** they arrive days or weeks later (attribution windows up to 90 days).
  - Train on fresh data with a **delay model** (P(converted by now | converts eventually)) or importance weighting.
  - Validate calibration on mature cohorts.
- **Invalid traffic:** removed before labels and before billing; refunds are issued for clicks caught later.
- **Sampling:** downsample non-clicks at rate *r*, weight kept negatives by 1/*r* to stay calibrated.
- **Splits:** progressive validation (evaluate each example before training on it); never random splits on a stream.
- **Leakage:** features must be the values *served at impression time* (logged), not recomputed later.
- **Bias:** only shown ads get labels (selection bias), and slot position drives CTR (position bias). Model position as a separate factor; use exploration.
- **Privacy:** consent mode → cookieless pings → modeled conversions; enhanced conversions use hashed first-party data.

---

## 5. Feature engineering and storage

| Group | Examples | Freshness | Serving store |
|---|---|---|---|
| Sparse IDs | query, keyword, ad, advertiser, domain (hashed embeddings) | model-embedded | TPU memory |
| Query ↔ ad text | attention encoders over query, keyword, headline, landing page; n-gram crosses | per request | computed in model |
| LLM signals | query intent, landing-page understanding (distilled encoders) | offline → daily | feature store |
| Historical stats | smoothed CTR by advertiser / domain / query class | **real-time counters** | Bigtable / Memorystore |
| Context | device, geo, time, slot, format, page layout | per request | request |
| Campaign | bids, targets, budgets, pacing state | minutes / per click | Spanner + Memorystore |

- **Point-in-time correctness:** train on the *logged* served features to remove skew.
- **Freshness tiers:** request-time features (free), seconds (counters from the stream), daily (batch embeddings).
- **Fallbacks:** missing counters → back-off hierarchy (ad → ad group → advertiser → domain); missing store → defaults + "missing" flag.
- **Feature store:** justified here. Many models share features, and freshness tiers vary.

---

## 6. Model architecture and training

| Version | Model | Why | System cost |
|---|---|---|---|
| **Baseline** | logistic regression + FTRL-Proximal on hashed crosses | fast, online, sparse; the 2013 production design | weak on text interactions |
| **v1** | DNN: embeddings + feature crosses (DCN-V2) | learns interactions | TPU serving |
| **v2** | + attention over query / ad text; position / format factor | relevance; position-independent quality | more compute → distill |
| **v3** | large teacher → **distilled** serving model; Shampoo optimizer; SmeLU for reproducibility | accuracy at fixed serving cost; low churn | two training pipelines |

- **Loss:** weighted log loss; position handled by a separate factor, so quality is comparable across slots.
- **Training:** **continuous** on the stream, warm-started; checkpoints pushed every few hours with validation gates.
- **Why continuous:** CTR is non-stationary (news, seasonality, new advertisers, auction dynamics). A daily batch model is stale by afternoon.
- **Reproducibility:** identical retrains can disagree per ad and hurt advertiser trust. Mitigate with smooth activations (SmeLU), ensembles and warm starts.

---

## 7. End-to-end architecture

```
 ┌────────────────────────── QUERY PATH (≈60 ms, fail open) ───────────────────────────────┐
 │ GFE ─► ads mixer ─► QU ─► retrieval (keyword index · ANN broad match · AI Max) ~10k     │
 │      ─► eligibility (targeting · negatives · budget gate · policy) ~1k                   │
 │      ─► predict (TPU, batched: pCTR · pConv · quality) ─► Smart Bidding ─► Ad Rank        │
 │      ─► creative assembly ─► response + impression log ─► Pub/Sub                         │
 └──────────────────────────────────────────────────────────────────────────────────────────┘
 ┌────────────────────────── EVENT / MONEY PATH ───────────────────────────────────────────┐
 │ click server (gclid) ─► Pub/Sub ─► exactly-once join (Dataflow / Photon-style)           │
 │      ─► invalid-traffic filter ─► budget counters (Memorystore) ─► ledger (Spanner/F1)   │
 │      ─► labels ─► BigQuery / GCS                                                         │
 │ conversions (tag · offline import · enhanced) ─► delayed-label join                     │
 └──────────────────────────────────────────────────────────────────────────────────────────┘
 ┌────────────────────────── TRAINING PATH (continuous) ───────────────────────────────────┐
 │ stream ─► TPU training (warm start) ─► gates: log loss · calibration · churn             │
 │      ─► auction simulator ─► registry ─► canary ─► serving                                │
 └──────────────────────────────────────────────────────────────────────────────────────────┘
 ADVERTISER PLANE: Ads UI / API ─► Spanner (F1) ─► index builder (minutes) · policy review (Gemini)
```

- **Isolation:** the advertiser plane (write-heavy CRUD + policy review) is separate from the query path.
- **Consistency choices:**
  - Strongly consistent: campaigns, ledger.
  - Eventually consistent: spend counters, reconciled and bounded by published overdelivery rules.
  - Exactly once: impression↔click joins.
- **Model serving:** batched TPU node pools per region; versioned models; shadow scoring for new versions.
- **Feedback:** the event path produces both money and labels, so the training data matches what was billed.
- Full walk-through: [README §6–9](README.md#6-offline-components).

---

## 8. Evaluation and experimentation

| Layer | For this design |
|---|---|
| Data validation | join completeness (clicks without impressions), label-rate drift, IVT rate, schema checks on the stream |
| Offline | progressive-validation log loss, AUC, **calibration per slice** (advertiser, query class, device, slot), churn vs the previous model |
| Auction simulation | replay logged auctions with the new model → revenue, CPC, advertiser value, user CTR. Needed because changing one score changes everyone's price |
| Online A/B | query- or user-hashed; RPM, advertiser conversions at target, user CTR; power on per-query variance |
| Long-term | **holdbacks for months** to measure ad blindness |
| Marketplace | per-segment effects (small vs large advertisers); spend stability |

---

## 9. Production optimization and reliability

| Constraint | Technique here |
|---|---|
| 100M+ predictions/s | one batched TPU call per query; distilled model; cache embeddings for hot ads |
| p99 ≤ 60 ms | per-stage deadlines; hedged calls; **lite model fallback**; **timeout → organic only** |
| Double / lost billing | idempotent writes with impression / click IDs; exactly-once join; ledger reconciliation |
| Budget overspend | fast in-memory counters + pacing multipliers; conservative throttling if the counter service is down |
| Click fraud spikes | edge defenses (Cloud Armor), real-time IVT model, offline detection + refunds |
| Bad model push | shadow → canary with **calibration and churn gates** → auto-rollback |
| Region outage | multi-region active-active; counters reconcile globally |
| Index staleness | serve the last good snapshot; alert on builder lag |

- **Cost per prediction** is the main efficiency KPI. Distillation, low precision and feature pruning all target it.

---

## 10. Monitoring and iteration

- **System:** QPS, p99 per stage, timeouts → organic-only rate, TPU utilization, join lag, counter lag, index-builder lag.
- **Data / model:** **calibration bias per slice (hourly)**, log loss on fresh traffic, feature drift, prediction churn, delayed-conversion calibration on mature cohorts.
- **Product / marketplace:** RPM, ad coverage, user ad CTR (holdbacks), advertiser CPA / ROAS vs target, invalid-click rate, bad-ad rate.
- **Retraining:** continuous by design. Fresh data is the trigger, with **gates** (calibration, churn, log loss) deciding whether a checkpoint ships.
- **Rollback criteria:** calibration bias beyond ±x% on a major slice, latency over SLO, RPM or advertiser-value regression in canary.

---

## Drill follow-ups

| Probe | Short answer |
|---|---|
| Clicks arrive in another datacenter minutes later. How do you join? | Exactly-once stream join keyed by impression ID with a bounded wait window and dedup state (Photon-style); feeds billing and labels. |
| How do you keep budgets from overspending at 7k clicks/s? | In-memory counters per campaign + pacing multipliers; async reconciliation to the strongly consistent ledger; throttle if counters lag. |
| What happens when the TPU pool is slow? | Deadline → lite model; then organic only. Never block search. |
| How do you ship a new pCTR model safely? | Progressive-validation gates → auction simulation → shadow → canary with calibration and churn gates → ramp → long-term holdback. |
| How do you train pConv when conversions arrive 30 days late? | Delay model / importance weighting on fresh data; check calibration on mature cohorts. |
| Where do LLMs fit under 60 ms? | Offline: intent, landing pages, assets, policy. Online: only distilled small encoders. |
| How does Ad Rank pricing work? | You pay about the minimum needed to keep your position above the next ad and the thresholds; higher quality → lower CPC. |

**Final checklist:** Requirements → Scale → Objective → Data → Features → Model → Architecture → Evaluation → Serving → Monitoring.
