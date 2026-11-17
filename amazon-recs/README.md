# Amazon Product Recommendations — System Design

> Recommendations on the homepage, product detail pages, cart and email ("Customers who bought this also bought", "Frequently bought together", "Buy again", "Inspired by your browsing"). Each page shows ~8 widgets of ~10 items, chosen from hundreds of millions of products, in ~120 ms.
> **Status:** as of Nov 2026. Medium depth: general mechanisms first, with a few headline Amazon facts cited. Internals that aren't public are **labeled assumptions** ([Facts vs assumptions](#14-facts-vs-assumptions)).
> **Interview script:** [ml-interview.md](ml-interview.md) is the 10-step Amazon ML / science application version · [cheatsheet.md](cheatsheet.md) is the in-the-room version.

| Offline: data, models & training | Online: serving one page | Deployment on AWS |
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

> "Recommendations differ from search because there's **no query**: intent has to be inferred from the seed item, the session and the customer's history.
> - **Candidates (~2k)** come from several sources in parallel:
>   - **item-to-item collaborative filtering:** items bought by buyers of X, more than chance; precomputed daily
>   - a **two-tower** customer/item model with ANN
>   - a **sequential** next-item model over the session
>   - a **complement** model ('camera → memory card') that predicts complementary *types* first
>   - **buy-again** for consumables
>   - **trending / new** for exploration
> - **Filters** drop owned durables, out-of-stock items and dismissed items.
> - A **multi-task ranker** predicts click, add-to-cart, purchase and return, combined by a value model.
> - On the homepage, a **contextual bandit** decides which widgets to show and in what order.
> - **Labels** come from purchases attributed to widgets. Because only shown items get labels, we log propensities and use exploration and off-policy evaluation.
>
> The hard parts: attribution, exposure bias, cold start, substitute-vs-complement confusion, and not recommending what you just bought."

**Five things to remember:**
1. **Seed vs feed:** detail-page lists are mostly **precomputed item → items tables**; homepage feeds are **scored live** per customer.
2. **Item-to-item CF scales:** cost depends on the number of items and co-purchases, not customers. Relatedness = co-buy rate vs the base rate.
3. **Substitutes ≠ complements:** co-view ≈ alternatives, co-buy ≈ add-ons. They are different widgets with different models.
4. **Labels are attributed and biased:** a purchase is credited to the widget that showed it within a window. Only shown items are labeled → propensities, exploration, IPS.
5. **Two decisions:** *which items* (ranker) and *which widgets* (bandit, explore/exploit).

---

## 2. What changed recently

| Area | Classic | Recent | Why it matters |
|---|---|---|---|
| Core similarity | Item-to-item CF (in production before the 2003 paper), updated daily | Still a backbone; plus learned embeddings (two-tower) and **sequential transformers** over sessions | Captures order and intent within a visit |
| Complements | Co-purchase counts | **P-Companion** (2020): predict complementary *product types*, then items; deployed for 200M+ products. LLM-based complement explanations | "Bought together" ≠ "goes together" (e.g. a phone + an unrelated gift card) |
| Commonsense | — | **COSMO** (SIGMOD 2024): LLM-mined intent knowledge from query→purchase and co-buy behavior; used for search and recs | Cold start, intent-level reasoning ("camping" → stove) |
| Homepage | Fixed widget order | **Contextual bandits** (Thompson sampling) choose and order widgets; causal-bandit work to reduce targeting bias (2022) | Explore/exploit across many content teams |
| Deep models | Matrix factorization | Autoencoders for Prime Video (re:MARS 2019: "once-in-a-decade leap"); multi-task rankers | Better personalization; one model, many objectives |
| Conversational | — | **Rufus** answers "what goes with this?", using the same candidate sources | Recs as a tool for an LLM |

---

## 3. Requirements

### Functional
| # | Requirement |
|---|---|
| F1 | Widgets per surface: homepage feed, detail page ("also bought", "bought together", "similar"), cart add-ons, buy again, email / push |
| F2 | Personalize by customer history and **current session** (views update recs within the same visit) |
| F3 | Don't recommend items the customer just bought (durables), out-of-stock items, undeliverable items, or dismissed items |
| F4 | Recommend new items (cold start) and serve new customers / logged-out visitors |
| F5 | Explain recs ("Because you viewed…"); honor personalization opt-out and history deletion |
| F6 | Leave slots for sponsored widgets (separate ads system) |

### Non-functional
| Property | Target (illustrative) |
|---|---|
| Latency | ~120 ms p99 server-side for the homepage; detail-page lists are mostly table lookups (<20 ms) |
| Throughput | Several × search QPS (every page view has widgets); 3–4× at Prime Day |
| Freshness | Session in seconds; related-item tables daily; models daily to weekly |
| Availability | Degrade to precomputed + popular lists; never an empty page |
| Privacy | Respect opt-outs, deletion, sensitive categories |

---

## 4. Scale & back-of-envelope

*All numbers are assumptions.*

| Quantity | Estimate | Implication |
|---|---|---|
| Page views with widgets | ~10B/day → **~115k QPS avg**, ~400k peak | Multi-region serving; precompute what you can |
| Catalog | ~300M+ ASINs | Item-to-item tables for the top ~50M items; content-based for the tail |
| Item-to-item table | 50M items × 100 neighbors × 12 B | **~60 GB** → DynamoDB / KV lookup; daily batch on EMR |
| Co-occurrence job | sparse: customers × items bought per customer² | Linear in purchases; heavy buyers capped (they inflate counts) |
| Ranker load | 300 items × 115k QPS | **~35M scorings/s** → batched Inf2 / GPU; pre-ranker cuts 1k → 300 |
| Embeddings | 300M × 128 × 2 B | ~77 GB → sharded HNSW |
| Impression logs | 10B × 80 items × 100 B | **~80 TB/day** raw → stream + sampling |

**Takeaway:** most of the recs value per dollar comes from **precomputed tables**. Live scoring is reserved for the homepage and other context-heavy surfaces.

---

## 5. Offline components

Format for each: **what → how → why → trade-off → interview angle.**

### 5.1 Data & logging
- **What:** widget impressions (widget, slot, position, seed, surface, **propensity**), engagement, sessions, baskets, explicit feedback, catalog / offers.
- **How:** Kinesis → Firehose → S3 (Parquet) → Glue catalog; Flink for streaming joins.
- **Why:** recs train on their own logs, and logging the propensity is what makes off-policy evaluation possible.
- **Trade-off:** ~80 TB/day → sample impressed-only rows (keeping weights).
- **Interview angle:** "What's your label?" A purchase attributed to the widget within a window (e.g. 24 h, same session), graded with add-to-cart and click.

### 5.2 Features & labels
- **Attribution:** last-touch within a window is simple but over-credits late widgets. Alternatives: multi-touch or **incrementality** (holdout widgets) to measure causal lift.
- **Exposure bias:** only shown items have labels. Fixes: IPW with logged propensities, exploration slots, position as a train-only feature.
- **Co-occurrence statistics:** for items A, B: compare P(B | bought A) with P(B). Correct for heavy buyers (each buyer's pairs are down-weighted), which Amazon describes as a large quality improvement.
- **Session features:** last N views, types, cart contents (streaming, seconds).
- **Repurchase cycles:** days since last purchase vs the typical cycle per consumable type.
- **Point-in-time joins** in the feature store prevent leakage.

### 5.3 Catalog & relations
- **Item embeddings** from text and images help cold start.
- **Substitute vs complement:** co-view ≈ substitutes ("similar items"); co-buy ≈ complements ("bought together"). Mixing them recommends a second TV to someone who just bought a TV.
- **Complementary types (P-Companion):** first predict which *types* complement the seed (camera → memory card, tripod, bag), then pick items within each type. This gives diversity and fixes "noisy co-buys".
- **COSMO:** commonsense intents mined by an LLM; helps intent-level recs and explanations.
- **Variant grouping:** collapse children to the parent ASIN.

### 5.4 Candidate models
| Source | Mechanism | Strength | Weakness |
|---|---|---|---|
| Item-to-item CF | related(A) = B with co-buy lift; precomputed daily | Cheap, explainable, robust for popular items | Needs history; popularity bias |
| Two-tower | customer tower · item tower; in-batch softmax + logQ | Personalized; ANN-servable | Weak on short-term intent |
| Sequential | transformer over the session → next item | Captures order ("viewed 3 tents") | Compute; short sessions |
| Complements | type-level model → items | Good add-ons; diversity | Needs type taxonomy |
| Buy again | hazard model on purchase intervals | Very high conversion for consumables | Only consumables |
| Trending / new | category trending, new releases | Cold start, exploration | Not personal |

### 5.5 Ranking & page models
- **Multi-task ranker:** click, ATC, purchase, dismiss, return heads (shared experts + task gates); IPW-weighted. **Why multi-task:** purchases are sparse; clicks are abundant but noisy.
- **Value model:** Σ wᵢ pᵢ with weights from A/B tests (purchase value, engagement, minus returns).
- **Widget bandit (homepage):** contextual Thompson sampling over widgets. Exploration is built in, and propensities are logged.
- **Diversity:** MMR / DPP re-rank so one brand or type doesn't dominate.
- **Calibration:** scores must compare across widgets and sources.

### 5.6 Evaluation & release
- **Offline:** recall@K per source; HR@10 / NDCG on next purchase (temporal split); coverage, novelty; calibration.
- **Counterfactual:** IPS / doubly robust estimates of a new policy on logged widget traffic, before A/B.
- **Online:** Weblab A/B on purchases / OPS per visit, widget CTR, returns, **cannibalization** (did search sales drop?).
- **Release:** tables, index, ranker and bandit priors versioned together; staged rollout.

---

## 6. Online components

1. **Surfaces & edge:** homepage, detail, cart, email, buy again, Rufus. Logged-out pages can be edge-cached.
2. **Request context (~10–15 ms):** customer, surface, seed, live session, history, cart, time.
3. **Candidate generation (~20–30 ms, ~2k):** six sources in parallel; detail-page lists come mostly from tables.
4. **Filters (~3 ms, ~1k):** owned durables, stock, deliverability, variants, dismissed, policy, the seed itself.
5. **Pre-ranker (~5–10 ms, ~300):** cheap model distilled from the ranker.
6. **Ranker (~30–40 ms):** one batched call on Inf2 / GPU.
7. **Value & widgets (~3 ms):** value score; the bandit samples widget values and orders the page.
8. **Page assembly (~5 ms):** dedupe across widgets, diversity, explanations, exploration slots, sponsored slots.
9. **Response & logging:** widgets with offers; impressions with propensities → Kinesis.

**Fallbacks:**

| Failure | Fallback |
|---|---|
| Ranker timeout | Pre-ranker order |
| ANN down | Item-to-item tables |
| Feature store miss | Popular in type |
| Logged out | Session + trending |

---

## 7. Deployment architecture

`deployment.svg` shows the AWS view. Amazon.com runs in-house equivalents, so the AWS services are the closest public analogs.

| Layer | Services | Why |
|---|---|---|
| Edge | Route 53, CloudFront, WAF + Shield, ALB | Latency routing; cache logged-out pages; bot control |
| Serving | EKS microservices (orchestrator, candidates, features, ranking, widget assembly, logger) | Stateless, HPA on QPS |
| Stores | DynamoDB (history, item→related tables), ElastiCache (sessions), SageMaker Feature Store, offer service, S3 | KV lookups dominate; tables are cheap to serve |
| Models | ANN index (in-house / OpenSearch k-NN), ranker + sequential model on Inf2 / GPU (SageMaker / Triton), bandit service | Batched inference; bandit posteriors refreshed hourly |
| Streaming | Kinesis → Managed Flink → online features + S3 / Redshift; EventBridge for catalog / order events | Session features in seconds; attribution joins |
| Training & batch | EMR (co-occurrence, sequences), SageMaker Training (P5 / Trainium), Model Registry, Pipelines, CodePipeline | Daily tables and periodic model retrains |
| Ops | CloudWatch, X-Ray, Weblab, autoscaling, IAM / KMS, multi-AZ cells | SLOs, experiments, privacy |

**Managed shortcut for smaller companies:** Amazon Personalize packages much of this (user-personalization, related items, re-ranking) as a service.

### GCP ↔ AWS mapping
| Role | AWS | GCP |
|---|---|---|
| KV / features | DynamoDB, ElastiCache, SageMaker Feature Store | Bigtable, Memorystore, Vertex AI Feature Store |
| ANN | OpenSearch k-NN | Vertex AI Vector Search |
| Model serving | SageMaker endpoints / Triton on Inf2 / GPU | Vertex AI endpoints |
| Managed recs | Amazon Personalize | Vertex AI Search for commerce (Recommendations AI) |
| Streaming | Kinesis, Managed Flink, EventBridge | Pub/Sub, Dataflow, Eventarc |
| Lake / batch | S3, Redshift, EMR | Cloud Storage, BigQuery, Dataproc |
| Training / pipelines | SageMaker Training / Pipelines | Vertex AI Training / Pipelines |
| Monitoring | CloudWatch, X-Ray | Cloud Monitoring, Cloud Trace |

---

## 8. Request walkthrough (1–9)

A customer opens the app's homepage after viewing tents yesterday and buying a sleeping bag.

1. **Client → edge → recs orchestrator** in the marketplace region.
2. **Context:** Prime member; zip; last session viewed 3 tents; purchased a sleeping bag; cart empty.
3. **Candidates (~2k):**
   - item-to-item from the tents and the sleeping bag
   - two-tower ANN
   - sequential next items (more tents, a camping stove)
   - complements of the sleeping bag (pad, pillow)
   - buy again (coffee pods, due this week)
   - trending outdoor deals
4. **Filters:** drop sleeping bags (just bought a durable), out-of-stock tents, dismissed items → ~1k.
5. **Pre-ranker** → ~300.
6. **Ranker:** P(click / ATC / purchase / return) for all 300 in one batch.
7. **Value + bandit:** widget values sampled. Order: "Continue shopping: tents" → "Buy again" → "Pairs with your sleeping bag" → "Deals in Outdoors".
8. **Assembly:** dedupe across widgets, brand diversity, explanations, one exploration slot.
9. **Response + logging:** impressions with propensities → Kinesis. A pad bought 2 hours later is attributed to the "Pairs with…" widget.

---

## 9. Key design decisions & trade-offs

| Decision | Chosen | Why | Cost |
|---|---|---|---|
| Precompute vs live | Tables for seed-based lists; live for homepage | Cheap, fast, robust | Staleness (daily) |
| Similarity | Item-to-item CF + embeddings + sequential | Robust head + personal + session intent | Merge complexity |
| Complements | Type-first (P-Companion style) | Diversity; avoids noisy co-buys | Taxonomy dependence |
| Label | Attributed purchase (graded) | Ties to customer value | Attribution bias; delayed |
| Bias | Logged propensities + exploration + IPS | Unbiased learning and evaluation | Exploration cost; variance |
| Widget order | Contextual bandit | Many content teams; explore/exploit | Non-stationary rewards |
| Objective | Value model Σ wᵢpᵢ minus returns | Purchases that stick | Weight tuning |

---

## 10. Failure modes & mitigations

| Failure | Symptom | Mitigation |
|---|---|---|
| Recommending what was just bought | "You bought a TV → here are TVs" | Owned-durable filter; type-level purchase cooldown |
| Substitute/complement confusion | Alternatives in "bought together" | Separate graphs; type-level complement model |
| Popularity feedback loop | Same bestsellers everywhere | Exploration, IPW, diversity re-rank, coverage metric |
| Cold-start items invisible | New items get no impressions | Content embeddings, complement types, exploration slots |
| Stale tables | Recs for out-of-stock items | Live stock filter; staleness alerts |
| Attribution inflation | Widget looks great but has no incremental value | Holdout-based incrementality tests |
| Cannibalization | Recs steal purchases that search would have made | Measure total purchases per visit, not widget sales |
| Sensitive inference | Recommending based on sensitive purchases | Sensitive-category suppression; opt-out; deletion |

---

## 11. Metrics & experimentation

- **North star:** purchases / OPS per visit (site-wide, to catch cannibalization).
- **Widget:** CTR, ATC rate, attributed purchases, **incremental** purchases (holdout).
- **Quality:** coverage (share of catalog recommended), novelty, diversity, return rate, dismiss rate.
- **Offline:** recall@K, HR@10, NDCG (temporal split), calibration; IPS / DR policy value.
- **Experimentation:**
  - Weblab A/B randomized by customer.
  - Off-policy evaluation as a pre-check.
  - Interleaving within a widget for ranker comparisons.
  - Long-term holdouts for loyalty / repeat visits.

---

## 12. How it evolves

- **Generative / semantic-ID recommenders:** tokenize items, then train a sequence model to generate the next items. This is the YouTube PLUM direction ([youtube-recsys](../youtube-recsys/)).
- **LLM-explained recs:** "Pairs with your tripod because…", already published for complements.
- **Conversational recs:** Rufus "what else do I need for camping?" calls the complement and COSMO sources.
- **Long-term objectives:** RL with off-policy correction for repeat purchase and loyalty.

---

## 13. Likely interview questions

| Question | Short answer |
|---|---|
| How does item-to-item CF work, and why does it scale? | For each item, count co-purchases and compare with the base rate. Offline cost grows with items and purchases, not customers; serve as a lookup. |
| Substitutes vs complements? | Co-view vs co-buy graphs. Complements need type-level reasoning (camera → card), else noisy. |
| What's the label for "bought together"? | Co-purchase within a window, de-noised by type compatibility; evaluate with human judgment on a sample. |
| How do you handle exposure bias? | Log propensities, explore, IPW in training, IPS / DR for evaluation. |
| Cold-start item? | Content embedding, type-level complements, exploration slots; CF once data accrues. |
| Cold-start customer? | Session-based sequential model + trending; ask nothing. |
| How do you order widgets? | Contextual bandit (Thompson sampling) on widget-level reward; log propensities. |
| How do you measure incrementality? | Randomized holdout of the widget; compare site-wide purchases per visit. |
| Why not just one big model? | Different surfaces need different intents (seed vs feed); tables are cheaper and robust; separate sources give recall diversity. |

---

## 14. Facts vs assumptions

**Facts (public):**
- Item-to-item CF: the 2003 paper (in use 6 years before it), daily related-item updates, differential-probability relatedness, the heavy-buyer correction (Amazon Science 2019).
- The 2017 retrospective.
- P-Companion: type-first complements, deployed for 200M+ products.
- COSMO (SIGMOD 2024).
- Causal-bandit content optimization for Amazon content (2022 workshop paper).
- The Prime Video autoencoder (re:MARS 2019).
- Amazon Personalize exists as a managed service.

**Assumptions:** all QPS, latency, funnel counts and storage numbers; the exact ranker architecture; attribution windows; the bandit refresh cadence; the AWS service mapping (Amazon.com uses in-house systems).

---

## 15. References

1. Linden, Smith, York, *Amazon.com Recommendations: Item-to-Item Collaborative Filtering*, IEEE Internet Computing 2003 — https://ieeexplore.ieee.org/document/1167344
2. Smith & Linden, *Two Decades of Recommender Systems at Amazon.com*, IEEE Internet Computing 2017 — https://ieeexplore.ieee.org/document/7927889
3. Hardesty, *The history of Amazon's recommendation algorithm*, Amazon Science 2019 — https://www.amazon.science/the-history-of-amazons-recommendation-algorithm
4. Hao et al., *P-Companion: A Principled Framework for Diversified Complementary Product Recommendation*, CIKM 2020 — https://www.amazon.science/publications/p-companion-a-principled-framework-for-diversified-complementary-product-recommendation
5. *Personalized Complementary Product Recommendation*, Amazon Science 2022 — https://www.amazon.science/publications/personalized-complementary-product-recommendation
6. *Explainable and coherent complement recommendation based on large language models*, Amazon Science — https://www.amazon.science/publications/explainable-and-coherent-complement-recommendation-based-on-large-language-models
7. *Building commonsense knowledge graphs to aid product recommendation (COSMO)*, Amazon Science — https://www.amazon.science/blog/building-commonsense-knowledge-graphs-to-aid-product-recommendation
8. *An application of causal bandit to content optimization*, Amazon (RecSys 2022 workshop) — https://cdn.amazon.science/7f/35/291bd5c54b7ca3cff4e234ffca69/an-application-of-causal-bandit-to-content-optimization.pdf
9. Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019 — https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/
10. Kang & McAuley, *Self-Attentive Sequential Recommendation (SASRec)*, ICDM 2018 — https://arxiv.org/abs/1808.09781
11. McAuley et al., *Inferring Networks of Substitutable and Complementary Products*, KDD 2015 — https://arxiv.org/abs/1506.08839
12. Amazon Personalize (AWS) — https://aws.amazon.com/personalize/
