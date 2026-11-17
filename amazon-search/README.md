# Amazon Product Search — System Design

> The search engine behind the amazon.com search bar (and the retrieval tool Rufus calls). For each query it picks ~16–60 products plus sponsored slots from a catalog of hundreds of millions of ASINs, in ~200 ms, at Prime Day peaks.
> **Status:** as of Nov 2026, based on Amazon Science publications, AWS blogs and talks up to 2025. These are cited inline. Where Amazon has not published a detail, the assumption is **labeled** (see [Facts vs assumptions](#15-facts-vs-assumptions)).
> **Interview script:** [ml-interview.md](ml-interview.md) is the 10-step Amazon ML / science application version.

| Offline: data, models & training | Online: serving one query | Deployment on AWS |
|---|---|---|
| ![offline](offline.svg) | ![online](online.svg) | ![deployment](deployment.svg) |

**Clean single-page view** (the whole online path, the decision math and the feedback loops on one light page):

![online-clean](online-clean.svg)

---

## Contents
1. [30-second summary](#1-30-second-summary)
2. [What changed recently (2019 → 2025)](#2-what-changed-recently-2019--2025)
3. [Requirements](#3-requirements)
4. [Scale & back-of-envelope](#4-scale--back-of-envelope)
5. [What "good" means: relevance vs purchase](#5-what-good-means-relevance-vs-purchase)
6. [Offline components](#6-offline-components)
7. [Online components (serving funnel)](#7-online-components-serving-funnel)
8. [Deployment architecture (cloud services)](#8-deployment-architecture-cloud-services)
9. [Request walkthrough (1–9)](#9-request-walkthrough-19)
10. [Key design decisions & trade-offs](#10-key-design-decisions--trade-offs)
11. [Failure modes & mitigations](#11-failure-modes--mitigations)
12. [Metrics & experimentation](#12-metrics--experimentation)
13. [How it evolves: search ↔ Rufus](#13-how-it-evolves-search--rufus)
14. [Likely interview questions](#14-likely-interview-questions)
15. [Facts vs assumptions](#15-facts-vs-assumptions)
16. [References](#16-references)

---

## 1. 30-second summary

**Spoken version:**
> "Amazon product search is a multi-stage funnel tuned for *purchases that are also relevant*.
> - **Query understanding** normalizes and spell-corrects the query. It predicts the product type and extracts attributes like brand, size and color. It also rewrites the query using synonyms and commonsense intents, for example from Amazon's **COSMO** knowledge graph.
> - **Matching** pulls ~10k candidates in parallel from several sources:
>   - a **lexical inverted index** (BM25 over title, brand and attribute fields)
>   - a **semantic two-tower embedding model** with ANN search
>   - an **extreme multi-label classifier** (PECOS) that maps queries directly to products
>   - a **behavioral table** of what people bought for this query
> - **Filters** remove anything that isn't buyable, in stock or deliverable to the user's zip.
> - A **GBDT LambdaMART L1 ranker** cuts the set to ~500.
> - A **multi-objective deep L2 ranker** predicts relevance, click, add-to-cart, purchase and return. Its relevance head is a cross-encoder **distilled from LLM judgments**.
> - A **blended score** gates out irrelevant items and orders the rest by expected purchase value.
> - **Page assembly** merges sponsored products from a separate ads auction, groups variants and computes facets.
>
> Every impression, click and purchase is logged. Those logs feed position-debiased labels that retrain the models.
> The hard parts:
> - **Freshness:** prices and stock change every minute.
> - **Tail queries:** behavioral data is sparse.
> - **Peak load:** Prime Day.
> - **Objectives:** keeping short-term purchases from eroding relevance and trust."

**Five things to remember:**
1. **Funnel:** query understanding → hybrid matching (recall) → eligibility filters → L1 GBDT → L2 multi-objective DNN (precision) → page blend with ads.
2. **Hybrid retrieval:** lexical gives precision on brands and model numbers. Semantic and XMC retrieval give recall on vague and tail queries. Behavioral matching gives precision on head queries.
3. **Labels are graded and debiased:** purchase > add-to-cart > click > impression. Position bias is corrected with propensities. The human **ESCI** scale (Exact / Substitute / Complement / Irrelevant) defines relevance.
4. **LLMs at Amazon mostly label, distill and understand; they don't score every candidate online.** An LLM judges relevance offline and is distilled into a small cross-encoder. It also extracts attributes, builds COSMO and generates query hints.
5. **Real-time eligibility:** offers, stock and delivery promises are joined at serve time. The index stays near-real-time through change streams.

---

## 2. What changed recently (2019 → 2025)

| Area | Classic (≈2016–2019) | Recent (2021–2025) | Why it matters |
|---|---|---|---|
| Ranking | Hand-tuned functions → GBDT ranking per category, plus blending across categories ("Joy of Ranking", SIGIR 2016) | GBDT stays as L1; **deep multi-objective** L2 with relevance, click, cart and purchase heads; multi-label LTR (2023) | Explicit trade-offs instead of one implicit "purchase" objective |
| Matching | Lexical index + behavioral data | **Semantic two-tower** (KDD 2019) + **XMC / PECOS, XR-Transformer** (2021–22) | Recall on paraphrased, vague and tail queries |
| Relevance labels | Human ESCI judgments; ESCI public dataset (2022) | **LLM judges with rationales**, distilled into cross-encoders for production (COLING 2025) | Labels at scale, a fraction of the human cost; a small model serves them |
| Query understanding | Spell correction, classifiers | LLM **attribute-value hints** generated in parallel with retrieval (2025); **COSMO** commonsense KG (SIGMOD 2024) | Handles "winter camping gear" or "gift for a 10 year old" |
| Conversational | — | **Rufus** (2024): custom shopping LLM + RAG over search, reviews and Q&A; RL from feedback. **>250M customers used it in 2025** | Search becomes a tool behind a conversational layer |
| LLM serving | — | Trainium / Inferentia2 with **Medusa-style parallel decoding**, about 2× faster with ~50% lower cost (Prime Day 2024). Multi-node vLLM across tens of thousands of Trainium chips (2025) | Makes LLMs affordable at Amazon's QPS |

**Reported impact:**
- Hint-augmented re-ranking: **+10.9 MAP** and **+5.9 MRR** points over baselines (offline).
- Rufus: Amazon expects **>$10B in incremental annual sales**, per Jassy on the Q3 2025 earnings call.
- Rufus's query planner had a **300 ms latency SLA** on Prime Day.

---

## 3. Requirements

### Functional
| # | Requirement |
|---|---|
| F1 | Keyword search returns relevant, buyable products ranked for this customer, in this marketplace |
| F2 | Facets (brand, price, Prime, rating, size …) and sorts (price, newest, rating); facet counts must be consistent |
| F3 | Handle typos, units ("15in"), model numbers, code-mixed language, long natural-language queries |
| F4 | Respect eligibility: in stock, deliverable to the user's zip, restricted / adult gating, recalls, regional compliance |
| F5 | Blend **sponsored products** from a separate ads auction with organic results, behind a relevance floor |
| F6 | Group variants (sizes and colors under one parent ASIN); dedupe offers from multiple sellers |
| F7 | New products are searchable within minutes; price and stock changes show up in near real time |
| F8 | Serve Rufus, voice (Alexa) and visual search through the same retrieval and ranking stack |

### Non-functional
| # | Requirement |
|---|---|
| N1 | **Latency:** ~200 ms p99 server-side for page 1 (assumption); autocomplete much tighter (~50 ms) |
| N2 | **Throughput:** peak at Prime Day / Black Friday, several times the normal day (assumption: 100k+ QPS globally) |
| N3 | **Availability:** 99.99%+; serve degraded results (lexical + cache) rather than an error page |
| N4 | **Freshness:** offers / stock within seconds to minutes; models retrained daily to weekly |
| N5 | **Cost:** per-query compute bounded; GPUs / accelerators only where they pay for themselves |
| N6 | **Trust:** no irrelevant ads, no misleading badges, no "pay-to-rank" organic results; seller fairness |

**Clarifying questions to ask:** Which surface: the search bar only, or also browse and Rufus? Organic only, or organic plus ads? One marketplace or all? What's the target: GMV, purchases, or relevance? What's the latency SLA? Is personalization required?

---

## 4. Scale & back-of-envelope

*All numbers are assumptions for sizing, not Amazon disclosures.*

| Quantity | Estimate | Reasoning |
|---|---|---|
| Catalog | ~300M+ ASINs per large marketplace | "hundreds of millions" is the common public description |
| Peak QPS | ~100k search QPS globally (Prime Day) | hundreds of millions of shoppers, a few searches per session |
| Inverted index | ~300M × ~2 KB indexed text ≈ **0.6 TB** + postings overhead → ~1–2 TB | doc-sharded across ~16–64 shards × replicas |
| Embeddings | 300M × 256-d × fp16 = **150 GB** (int8: 75 GB) | sits next to the inverted index on the same shards; HNSW graph adds ~30–50% |
| L1 GBDT | 3k candidates × ~500 trees ≈ 1.5M tree traversals/query → ~1–3 ms CPU on shards | runs where the data is, before the network hop |
| L2 DNN | 500 items × 100k QPS = **50M item-scorings/s** | a ~2 MFLOP MLP → 100 TFLOP/s ≈ a few accelerators. Cheap. |
| L2 cross-encoder | BERT-small (~30M params, 64 tokens) ≈ 2·30M·64 ≈ **4 GFLOP/pair** → 50M pairs/s ≈ 200 PFLOP/s | **≈ 3k+ accelerators**: too expensive for all 500. Options: run it on the top ~100 only, **cache (query, ASIN) scores** for head queries, or **precompute offline** for the top ~10M queries |
| Logs | 100k QPS × ~50 impressions × ~200 B ≈ **1 GB/s** of impressions at peak | Kinesis shards ~1 MB/s write each → ~1k shards; Firehose → S3 |
| Rufus LLM | "millions of queries per minute, billions of tokens" (Prime Day 2024) | dedicated Trainium / Inferentia2 fleet |

**Interview angle:** the cross-encoder math is the key insight. It explains why the cross-encoder is distilled, truncated to the top K, and cached, and why LLMs label offline rather than score online.

---

## 5. What "good" means: relevance vs purchase

- **Relevance (ESCI):** is the product **E**xact, a **S**ubstitute, a **C**omplement or **I**rrelevant to the query?
  - Judged by humans on samples; LLM-judged at scale.
  - Example: "iphone 15 case" → an iPhone 15 case is E, an iPhone 14 case is S, a screen protector is C, a phone is I.
- **Engagement / purchase:** clicks, add-to-carts and purchases per search. This is what the business ultimately sells.
- **Conflict:**
  - Purchase-optimized rankers drift toward cheap, popular, "clicky" items, even for specific queries.
  - Example: a cheap generic cable outranks the exact brand the user typed.
  - Relevance-only rankers miss *which* exact match people actually buy.
- **Resolution:** multi-objective ranking.
  - Relevance acts as a **gate / constraint**; purchase probability orders the items that pass.
  - Amazon's published work frames this as multi-label LTR: maximize purchases subject to a relevance floor (ε-constraint), or weighted scalarization. Stochastic label aggregation (2020) trades off relevance against purchase likelihood.
- **Long-term guardrails:** returns, search **reformulation / exit rate** (a sign of failure), customer trust, and seller ecosystem health.

---

## 6. Offline components

Format for each: **what → how → why → benefit → trade-off → interview angle.**

### 6.1 Data & logging
- **What:** search logs, catalog, offers / inventory, reviews, human labels, Rufus logs.
- **How:** services emit events (impression with position, click, add-to-cart, purchase) to Kinesis. Firehose lands them in S3 as Parquet, cataloged in Glue. Purchases are joined back to the originating search session with an attribution window.
- **Why:** search is trained on its own logs. Logging *what was shown and where* (not only clicks) is what makes debiasing possible.
- **Benefit:** a single source of truth for training, offline evaluation and analytics.
- **Trade-off:**
  - Purchase labels are **delayed** (users buy hours later) and **sparse** (≪ clicks).
  - Bigger attribution windows give more labels but more noise.
- **Interview angle:** "What do you log?"
  - Answer: the full shown list with positions, scores, model versions and features. That enables **counterfactual / off-policy evaluation** and feature replay.

### 6.2 Features & labels
- **Engagement labels:** graded gain, e.g. purchase = 3 (or weighted by price), add-to-cart = 2, click = 1, impressed-only = 0.
  - Query × ASIN aggregates are smoothed with Bayesian priors, so tail items aren't zeroed out.
- **Position-bias correction:**
  - Users click top results regardless of quality. Estimate examination propensity per position from small randomized swaps (e.g. RandPair or intervention harvesting).
  - Weight clicks by 1/propensity (unbiased LTR, Joachims 2017). Position can also be a train-only feature, set to a constant at serve time.
- **LLM relevance labels:** an LLM judges (query, product) pairs and writes a rationale.
  - Amazon's COLING 2025 paper uses those rationales to train small cross-encoders. The LLM itself is too slow for production: tens of millions of pairs take days on a GPU.
  - Humans audit stratified samples.
- **Real-time features:** price, buy box, stock and delivery promise for the user's zip; session clicks. Computed by streaming (Managed Flink) into the online store.
- **Feature store:** one definition, offline and online (SageMaker Feature Store or in-house). **Point-in-time joins** prevent leakage, e.g. you can't use tomorrow's sales rank.
- **Trade-off:** realtime features improve relevance but add online dependencies and skew risk.
- **Interview angle:**
  - "How do you avoid train/serve skew?" Same feature code paths; log the served features and train on them.
  - "How do you handle position bias?" Propensities plus IPW, or a position feature.

### 6.3 Catalog & query understanding
- **Attribute extraction:** NER and LLMs fill brand, color, size, material and compatibility from titles, bullets and images. This powers facets, filters and attribute-match features. Seller-provided data is noisy.
- **Product-type classifier:** maps queries and ASINs to product types / browse nodes.
  - Strongest single relevance signal: query type ≠ product type → almost certainly Irrelevant.
  - Also routes to category-specific ranking ("Joy of Ranking": ranking within categories, then blending).
- **COSMO:** an LLM mines commonsense relations from query → purchase and co-purchase behavior, with human-annotated seeds and an instruction-tuned COSMO-LM.
  - Example: "winter camping" *used for* → sleeping bag, stove.
  - Used for query intent and expansion in search (SIGMOD 2024).
- **Spelling & rewrites:** noisy-channel or seq2seq spell correction; synonyms; rewrites mined from session reformulations (q1 → q2 → purchase means q1 ≈ q2).
- **Variant grouping:** parent / child ASINs, so one shirt in 12 sizes doesn't fill the page.
- **Multilingual:** per-marketplace models plus cross-lingual encoders (ESCI covers EN / ES / JP; code-mixed queries in India).
- **Trade-off:** aggressive rewriting raises recall but risks **precision loss**, e.g. "apple" the fruit vs the brand. Gate rewrites by confidence.
- **Interview angle:** "Query understanding is cheap and has huge leverage." A correct product type fixes many ranking errors upstream.

### 6.4 Retrieval (matching) models
- **Lexical index (BM25F):**
  - An inverted index over title, brand, bullets, backend keywords and attribute fields, with per-field weights.
  - **Why:** exact matches on brands, model numbers ("WH-1000XM5"), sizes. It's interpretable, cheap and freshly updatable.
  - **Weakness:** vocabulary mismatch ("sneakers" vs "running shoes").
- **Semantic two-tower (Nigam et al., KDD 2019):**
  - Query tower and product tower, trained on purchases.
  - Key idea: a **3-part hinge loss** separating purchased > impressed-but-not-purchased > random negatives, with n-gram average pooling and hashing for OOV tokens.
  - Reported in online A/B tests at Amazon. Served via ANN (HNSW / FAISS).
- **XMC / PECOS (Amazon, open-sourced):**
  - Treats retrieval as **extreme multi-label classification**: query → which of millions of products.
  - Hierarchical label clustering → matcher → ranker. XR-Transformer fine-tunes a transformer on coarse-to-fine label clusters.
  - KDD 2021 applies XMC to semantic product search.
  - **Benefit:** fast tree inference and strong tail recall. **Cost:** label space must be rebuilt as the catalog changes.
- **Behavioral matching:** a lookup of query → products historically bought or clicked for it (and for similar queries). Very strong for head queries; useless for the tail and new products.
- **LLM-based encoders:** larger encoders for long natural-language queries (Rufus-style). Too costly for every keyword query, so route by query length and type.
- **Hard negatives:** impressed-not-purchased items plus ANN neighbors labeled Irrelevant. **Pitfall:** false negatives, i.e. relevant but unbought items. Filter them with the relevance model.
- **Trade-off:** more sources raise recall but cost merge time and latency. Each source must earn its place through recall@K against a held-out purchase set.
- **Interview angle:** "Why hybrid instead of only dense?" Dense fails on exact tokens (model numbers, SKUs). Lexical fails on paraphrases. Union plus a learned ranker gets both.

### 6.5 Ranking models
- **L1 GBDT (LambdaMART):**
  - Hundreds of cheap features: BM25 per field, embedding similarity, product-type match, sales rank, stars, review count, price, Prime.
  - Optimizes NDCG with purchase-weighted gains. Runs on the index shards (µs per item).
- **L2 multi-objective DNN:**
  - Shared bottom plus task towers (MMoE-style): relevance (ESCI), P(click), P(add-to-cart), P(purchase), P(return).
  - Input features: query × product × user × context (zip, device, time, price, deals, delivery speed).
- **Relevance cross-encoder:**
  - A small BERT-style model that sees query and product text jointly; distilled from LLM labels and rationales.
  - **Why separate:** relevance must hold for queries with no engagement (tail). It also acts as a safety gate for ads.
- **Objective trade-offs (MLLTR):** linear scalarization, weighted Chebyshev or ε-constraint. Product managers pick an operating point on the Pareto front: purchases vs relevance.
- **Personalization:** recent views, purchase history, price band, brand affinity, Prime.
  - Applied gently: search is mostly query-driven.
  - Strongest for ambiguous queries ("shoes"), with re-buy boosts ("coffee pods").
- **Query-hint re-rank (2025):**
  - An LLM decomposes the query into attribute-value hints ("brand=Sony, type=headphones, feature=noise-cancelling") *in parallel with retrieval*. The hints feed the ranker as features.
  - The LLM call is off the critical path. Reported +10.9 MAP.
- **Interview angle:**
  - "Why two rankers?" Cost: L1 is cheap on many items; L2 is expensive on few.
  - "Why GBDT for L1?" Fast on CPU, handles heterogeneous features, strong baseline.

### 6.6 Evaluation & release
- **Offline:**
  - NDCG@K on purchase-graded labels; recall@K per retrieval source.
  - Share of Exact (ESCI) on page 1; calibration of P(purchase).
  - Counterfactual eval on logged data.
- **Human audits:** side-by-side judging on stratified head / torso / tail samples; defect rate per category.
- **Interleaving:**
  - Team-draft interleaving merges two rankers' lists for the same user and credits clicks and purchases. Amazon's paper reports "orders of magnitude" more sensitivity than A/B (WWW 2023 workshop).
  - Used as a cheap gate before A/B.
- **Weblab A/B:**
  - Purchases and revenue per search, search exit / reformulation rate, add-to-cart rate.
  - Guardrails: latency, returns, ads relevance.
- **Release:**
  - Model → registry, then re-embed all ASINs → rebuild the ANN index (blue/green).
  - Staged rollout: one marketplace / 1% → ramp; auto-rollback on guardrail regressions.
  - Change freeze before Prime Day.
- **Interview angle:** "Offline NDCG went up but A/B is flat. Why?"
  - Possible causes: label mismatch (clicks vs purchases), position bias in the eval set, a feature unavailable or stale online, or saturation on head queries.

### 6.7 Continuous training & feedback
- Rankers retrain daily to weekly on fresh logs. Seasonal features matter: holidays, back-to-school, Prime Day.
- The index is **near-real-time**: catalog, price and stock change events → index updater → searchable in minutes.
- **Cold start:** new ASINs rank on content, semantic embeddings and attribute match. Behavioral features are zero, so the model needs signals that don't depend on history.
- **Breaking the feedback loop:** what's shown gets bought, which gets shown more. A small exploration budget plus propensity logging lets new and tail products earn signal.

---

## 7. Online components (serving funnel)

### 7.1 Surfaces & edge
- Search bar, autocomplete (a separate low-latency service), Rufus (calls search as a tool), Alexa voice (ASR → same stack), visual search, browse.
- Edge path: Route 53 latency routing → CloudFront → WAF + Shield (scrapers are a real load problem) → ALB → search fleet in the marketplace's region.

### 7.2 Query understanding (~10–20 ms)
- Normalize → spell-correct → product type → attribute slots → intent (navigational "kindle", broad "gifts", spec "usb-c 100w cable 2m") → rewrites.
- Context added: zip, Prime, device, locale.
- **Head-query cache:** the top queries are a large share of traffic. Cache query understanding output, and even candidate lists, in ElastiCache, keyed by (query, marketplace, coarse context). Offers and stock are still joined live.

### 7.3 Matching (~30–50 ms, ~10k candidates)
- **Scatter-gather:** the query fans out to all doc-partitioned index shards. Each shard runs lexical + vector + behavioral matching **and the L1 GBDT locally**, then returns its top-N.
- XMC and personal / re-buy run as side services. Ads come from a separate Sponsored Products service (its own retrieval + auction).
- **Why doc-partitioned:** each shard is self-contained (a shard holds all fields of its products), so local scoring works and adding catalog means adding shards. Query latency is the slowest shard → hedged requests and replicas.

### 7.4 Filters (~5 ms, ~10k → ~3k)
- Collapse variants to the parent ASIN; buyable + in stock; deliverable to the zip.
- User facets (Prime, price, brand); restricted / adult gating; recalls; suppressed listings.
- Implemented as **bitset filters inside the index** where possible, so filtering happens *during* retrieval. Post-filtering ANN results can starve recall, e.g. "Prime only" plus a narrow facet.

### 7.5 L1 ranker (~10–15 ms, ~3k → ~500)
- GBDT on shards over cheap features. Its goal is to approximate L2 ordering cheaply. It's trained on the same labels, sometimes distilled from L2.

### 7.6 L2 ranker (~40–60 ms p99, ~500 items)
- One batched call to model servers (Inferentia2 / GPU, Triton, dynamic batching).
- Features fetched from DynamoDB / Feature Store / ElastiCache and the offer service.
- Cross-encoder relevance runs on the top ~100–200, or comes from the (query, ASIN) score cache.

### 7.7 Blended score (~2 ms)
- `s = 1[rel ≥ τ] · Σ wᵢ pᵢ`
- The relevance gate removes Irrelevant items. Then a weighted sum: P(purchase) × value, P(click), P(ATC), minus P(return), plus a delivery-speed factor.
- Weights and τ are tuned via Weblab against the guardrail metrics.

### 7.8 Page assembly (~5–10 ms)
- Merge sponsored products into reserved slots (top / middle / bottom) **only if they pass the relevance floor**.
- Add widgets (editorial, video, "Highly rated"); diversify brands and product types for broad queries.
- Compute facet counts; add badges ("Best Seller", "Amazon's Choice"); paginate.

### 7.9 Response & logging
- Return ranked ASINs with offer, price and badges; images come from CloudFront.
- **Asynchronously**, the impression logger writes query, ASINs, positions, scores, model versions and the features used → Kinesis. Downstream clicks, carts and purchases are joined in Flink.

### 7.10 Latency budget & fallbacks
| Stage | Budget (illustrative) | Fallback |
|---|---|---|
| Query understanding | 15 ms | raw query, skip rewrites |
| Matching (fan-out) | 45 ms | partial results if a shard is slow (hedge to replica) |
| Filters | 5 ms | — |
| L1 | 15 ms | — |
| L2 | 55 ms | **L1 order** on timeout |
| Page | 10 ms | organic only if ads time out |
| Offers + network | 55 ms | cached offer snapshot |
| **Total** | **≈ 200 ms p99** | overload → **cached head-query results**, lexical-only |

---

## 8. Deployment architecture (cloud services)

`deployment.svg` shows the AWS view. **Amazon.com runs largely on in-house services** (custom search engine, Weblab, Apollo deployments, cell-based fleets). The AWS services shown are the closest public analogs, and they are what you'd say in an interview.

### 8.1 Layers (matching `deployment.svg`)
1. **Edge & clients:** Route 53 (latency routing) → CloudFront (TLS at the edge, static content, origin shield) → AWS WAF + Shield (bots, scrapers, DDoS) → ALB (L7, multi-AZ). Product images: S3 → CloudFront.
2. **Search serving (EKS / EC2, multi-AZ per region):**
   - *Microservices:* orchestrator (fan-out, budget, fallbacks), query understanding, retrieval fan-out, ranking service, page assembly, impression logger. Stateless, HPA-scaled on QPS / latency.
   - *Index & model serving:*
     - **Search index cluster:** doc-sharded inverted + HNSW, with L1 on shards. AWS analog: OpenSearch Service with k-NN. At Amazon scale the engine is custom.
     - **Ranker model servers** on Inf2 / GPU (SageMaker endpoints or Triton on EKS).
     - **LLM tier** on Trainium / Inferentia2 (NxDI + vLLM, Medusa-style decoding, multi-node over EFA).
   - *Data stores:* DynamoDB (catalog attributes, user history, behavioral tables), ElastiCache (query cache, hot features), SageMaker Feature Store, the offer & delivery service, S3 (artifacts, snapshots), Sponsored Products service.
3. **Streaming & catalog pipeline:**
   - Client events → Kinesis Data Streams → Managed Flink (sessionize, join, aggregate) → online features (seconds) and S3 / Redshift (training).
   - Catalog / offer changes → EventBridge / SQS → **index updater** → searchable in minutes.
4. **Training & batch:**
   - EMR Spark builds point-in-time training sets.
   - SageMaker Training on Trainium / P5 trains two-tower, XMC, L2 and LLM fine-tunes.
   - Model Registry (approval gates); batch jobs (re-embed all ASINs → ANN rebuild; LLM relevance labels via Bedrock batch); CodePipeline + ECR; SageMaker Pipelines DAGs.
   - Deploy arrow ⑧ → serving.
5. **Ops:** CloudWatch (per-stage p99, null-result rate), X-Ray traces across the shard fan-out, Weblab, Karpenter / HPA with **pre-scaling for Prime Day**, IAM / KMS / VPC endpoints, multi-AZ **cell-based** fleets (limit blast radius).

### 8.2 Why these choices
| Choice | Why | Alternative |
|---|---|---|
| Doc-partitioned index with ranking on shards | local L1 scoring; scale catalog by adding shards | term-partitioned: fewer shards per query, but no local multi-field scoring |
| Lexical + vector in the **same** index shards | one fan-out, one filter path (bitsets), consistent freshness | separate vector DB: simpler to adopt, but two fan-outs and post-filter recall loss |
| DynamoDB for catalog / behavioral tables | single-digit-ms key lookups at any scale, global tables | Aurora: richer queries, harder to scale writes |
| Inferentia2 for L2 / cross-encoders | cost per inference for small transformers | GPU (g5 / g6): more flexible, more expensive |
| Trainium for LLM tier | Amazon's published Rufus path; cost at extreme scale | GPU p5: mature tooling |
| Kinesis + Flink | ordered per-key streams, exactly-once aggregates | MSK (Kafka): more ecosystem, more ops |
| Pre-scaling + cells | Prime Day is predictable; cells limit failures | pure reactive autoscaling: too slow for step loads |

### 8.3 GCP ↔ AWS equivalents
| Role | AWS (shown) | GCP | Amazon internal (public names) |
|---|---|---|---|
| DNS / CDN / WAF | Route 53 / CloudFront / WAF + Shield | Cloud DNS / Cloud CDN / Cloud Armor | — |
| Load balancing | ALB (+ Global Accelerator) | Cloud Load Balancing | — |
| Containers | EKS / ECS + Karpenter | GKE + autoscaler | Apollo deployments, cell-based fleets |
| Search index | OpenSearch Service (lexical + k-NN) | Vertex AI Vector Search + Elastic on GKE | in-house search engine (A9 heritage) |
| KV / features | DynamoDB, ElastiCache, SageMaker Feature Store | Bigtable, Memorystore, Vertex AI Feature Store | — |
| Event bus / streaming | Kinesis, Managed Flink, EventBridge / SQS | Pub/Sub, Dataflow, Eventarc | — |
| Lake / warehouse / batch | S3, Redshift, Athena, EMR | Cloud Storage, BigQuery, Dataproc | — |
| Training | SageMaker on Trainium / P5 | Vertex AI on TPU / GPU | — |
| Model serving | SageMaker endpoints / Triton on Inf2 / GPU | Vertex AI endpoints / GKE GPU | — |
| LLM serving | Trainium / Inferentia2 + NxDI / vLLM | TPU + JetStream / vLLM | Rufus serving stack |
| Pipelines / CI-CD | SageMaker Pipelines, CodePipeline + ECR | Vertex AI Pipelines, Cloud Build / Deploy | Brazil builds, Apollo |
| Experiments | — | — | **Weblab** |
| Monitoring | CloudWatch, X-Ray | Cloud Monitoring, Cloud Trace | — |

---

## 9. Request walkthrough (1–9)

These match the badges in `online.svg`. The deployment badges are coarser: ①–③ request, ④ index & model calls, ⑤–⑥ events, ⑦ training, ⑧ deploy.

1. **Client → edge.** The user types "noise cancelling headphones sony" on the app. Route 53 → CloudFront → WAF → ALB → search orchestrator in the US region.
2. **Query understanding.** Normalize; no typo. Product type = HEADPHONES; brand = Sony; feature = noise-cancelling; intent = specific. A head query, so the QU output comes from ElastiCache. Context added: zip 98109, Prime member.
3. **Matching.** Fan out to index shards. Each runs BM25F (matches "Sony" in the brand field, "noise cancelling" in bullets), HNSW semantic matching (also finds "ANC over-ear" listings), behavioral matching (WH-1000XM5 bought most) and local L1. XMC and re-buy sources run in parallel; the ads service returns sponsored candidates. Merged and deduped: ~10k.
4. **Filters.** Variants collapse to the parent; the out-of-stock colorway drops; one ASIN can't deliver to the zip; the "Prime" facet isn't set. ~3k remain.
5. **L1.** GBDT (already run on shards) → top ~500.
6. **L2.** Features come from DynamoDB / Feature Store, offers from the offer service. One batched call to Inf2: heads for relevance, click, ATC, purchase, return.
7. **Blend.** Gate on relevance; a non-Sony "compatible ear pads" listing scores *Complement*, so it is demoted. Then order by Σ wᵢpᵢ.
8. **Page assembly.** Two sponsored slots (both pass the relevance floor), a "Top brands" widget, facet counts (brand, price, color), badges. ~48 items.
9. **Response & logging.** The client renders the grid; images come from CloudFront. Impressions with positions, scores and model versions → Kinesis → Flink joins the later click and purchase → features in seconds; training data lands in S3 overnight.

---

## 10. Key design decisions & trade-offs

| Decision | Chosen | Why | Cost / risk |
|---|---|---|---|
| Retrieval | Hybrid: lexical + dense + XMC + behavioral | each covers different failure modes | merge complexity, more latency |
| L1 location | on index shards | avoid shipping 10k items over the network | shard CPU sizing; model deploy coupled to index |
| Ranker objective | multi-objective with relevance gate | purchases without relevance erosion | weight tuning; Pareto choice is a product decision |
| Relevance model | cross-encoder distilled from LLM | LLM quality at small-model cost | teacher bias propagates; needs human audits |
| LLM usage | offline labeling, QU hints off the critical path, Rufus | latency and cost at 100k QPS | less "magic" in keyword search |
| Labels | graded purchase > ATC > click + IPW | aligns with business, corrects position bias | delayed, sparse purchases; propensity variance |
| Index freshness | streaming partial updates | price / stock change constantly | segment merges, consistency across replicas |
| Ads | separate auction, blended with relevance floor | revenue without trust loss | organic vs ads tension; slot cannibalization |
| Personalization | light, feature-level | search is intent-driven; privacy | less gain on broad queries |
| Caching | head queries (QU + candidates) | head ≈ large share of traffic | stale results unless offers joined live |

---

## 11. Failure modes & mitigations

| Failure | Symptom | Mitigation |
|---|---|---|
| Slow / dead shard | p99 spike, partial results | replicas + hedged requests; return partial with a "quality" flag; cell isolation |
| L2 model server overload | timeouts | fall back to L1 order; load-shed widgets; pre-scale before events |
| Bad model push | conversion drop in one marketplace | canary + guardrail auto-rollback; registry pins the previous version |
| Stale offers / stock | out-of-stock items on page 1, bad UX | live offer join at serve time; index updater lag alerts |
| Train / serve skew | offline gain, online loss | log served features; shared feature code; skew dashboards |
| Rewrite gone wrong | "apple" → only fruit | confidence gating; per-rewrite A/B; null / low-result monitoring |
| Dense retrieval drift | relevance drops on tail queries | recall@K on golden sets per release; lexical always in the union |
| Feedback loop / popularity bias | same items everywhere; new sellers starve | exploration slots; propensity logging; cold-start features |
| Spam / keyword stuffing | irrelevant items with stuffed titles | relevance cross-encoder; title-quality features; suppression |
| Ads relevance erosion | irrelevant sponsored items, trust loss | relevance floor for ads; separate ads-quality guardrail |
| Prime Day surge | queues, cascading timeouts | pre-scale, cache warmup, change freeze, circuit breakers, degrade to lexical + cache |
| LLM tier slow (Rufus / hints) | first-chunk latency up | hints are optional features; Medusa decoding; fall back to keyword search |

---

## 12. Metrics & experimentation

**Online (Weblab A/B):**
- **North star:** purchases (or GMV / OPS) per search session.
- **Engagement:** CTR, add-to-cart rate, **search exit rate**, **reformulation rate**, time to first add-to-cart.
- **Quality / trust:** share of Exact on page 1 (sampled human / LLM judging), return rate, ads relevance defect rate.
- **System:** p50 / p99 latency per stage, null-result rate, low-recall rate, error rate, cost per 1k queries.

**Offline:**
- NDCG@K (purchase-graded), MRR, recall@K per source, ESCI accuracy / F1, calibration (ECE) of P(purchase).

**Methods:**
- Interleaving as a fast, sensitive gate. Then A/B with CUPED-style variance reduction.
- Long-term holdouts for slow effects (trust, repeat purchase).
- Segment readouts: head / torso / tail, category, marketplace, new vs returning.

**Interview angle:** "Why reformulation and exit rate?" They're direct failure signals. Purchases are sparse and confounded by price and inventory.

---

## 13. How it evolves: search ↔ Rufus

- **Rufus** (2024 →) is a custom shopping LLM with RAG over the catalog, reviews, Q&A and search results, trained with RL from customer feedback.
  - A **query planner** model decides what to retrieve; it had a 300 ms SLA on Prime Day.
  - Keyword search becomes **one of its tools**.
- **Serving path:**
  - Trainium / Inferentia2 with Medusa-style heads for ~2× faster decoding and ~50% lower cost (Prime Day 2024).
  - Then multi-node vLLM on tens of thousands of Trainium chips for a larger model (2025).
- **Where it goes next (assumption):**
  - Generative retrieval / semantic IDs, as YouTube does (see [youtube-recsys](../youtube-recsys/)).
  - LLM rankers distilled down to the L2 budget.
  - Agentic flows: Rufus "buy for me" with price targets (announced Nov 2025).

---

## 14. Likely interview questions

| Question | Short answer |
|---|---|
| Design Amazon search from scratch. | QU → hybrid retrieval → filters → GBDT L1 → multi-objective L2 → blend + ads → log. Then dive into labels, bias and latency. |
| Lexical or semantic retrieval? | Both. Lexical for exact tokens (brands, SKUs), dense for paraphrase and tail, behavioral for head. Union + learned ranker. |
| How do you get relevance labels at scale? | Human ESCI on samples → LLM judge with rationales → distill to a cross-encoder; audit by stratified sampling. |
| Clicks are biased. What do you do? | Log positions; estimate propensities via randomization; IPW or a position feature; evaluate counterfactually. |
| Purchases vs relevance conflict? | Relevance as a gate / constraint; purchase probability orders the rest; pick a Pareto point via A/B. |
| Why GBDT then DNN? | Cost funnel: GBDT is µs per item on CPU over 3k items; the DNN / cross-encoder is ms per batch over 500. |
| Cold-start products? | Content embeddings, attribute match, product type; exploration slots; no reliance on behavioral features. |
| Price and stock change every minute. How is the index fresh? | Change events → index updater (partial updates); live offer join at serve time; don't bake price into the index alone. |
| How do you serve a cross-encoder at 100k QPS? | Top-K only, distill smaller, INT8 on Inferentia, cache (query, ASIN) scores for head queries, precompute for top queries. |
| Filtering kills ANN recall? | Filter inside the index (bitsets / filtered HNSW), not after; raise efSearch for narrow filters. |
| Prime Day? | Pre-scale, warm caches, change freeze, load shedding, cell isolation, degrade to lexical + cache. |
| Ads blending? | Separate auction (bid × relevance × pCTR); a relevance floor; fixed slots; guardrails on organic relevance. |
| Offline gain, online flat? | Label mismatch, skew, stale features, position bias in eval, head-query saturation; check segments. |
| Where would you use an LLM? | Offline labeling, attribute extraction, COSMO, query hints off the critical path, conversational Rufus. Not per-item online scoring at full QPS. |
| Measuring success? | Purchases per search + exit / reformulation rate, Exact@page-1, latency guardrails, long-term holdouts. |

**Amazon LP tie-in (for behavioral follow-ups):**
- *Customer Obsession:* relevance gate over pure GMV.
- *Frugality:* distill the LLM instead of serving it.
- *Dive Deep:* position-bias analysis.
- *Insist on the Highest Standards:* human audits plus guardrails.

---

## 15. Facts vs assumptions

**Facts (published by Amazon / AWS):**
- Semantic two-tower product search with a 3-part hinge loss, A/B tested at Amazon (KDD 2019).
- PECOS / XR-Transformer XMC framework from Amazon; XMC for semantic product search (KDD 2021).
- ESCI labels and the Shopping Queries Dataset (130k queries, 2.6M judgments, EN / ES / JP).
- COSMO commonsense KG from query-purchase and co-purchase behavior, deployed in search (SIGMOD 2024).
- Multi-objective / multi-label LTR for product search (2019–2023 Amazon Science papers).
- LLM rationale-guided distillation into cross-encoders for relevance (COLING 2025).
- LLM query-decomposition hints for re-ranking, +10.9 MAP / +5.9 MRR (2025).
- Earlier ranking moved from hand-tuned functions to ML ranking within categories + blending (SIGIR 2016).
- Rufus: custom LLM + RAG + RL from feedback; Trainium / Inferentia2; parallel decoding ≈ 2× faster, ~50% cheaper; 300 ms QP SLA; multi-node vLLM on Trainium; >250M users in 2025; >$10B incremental sales expected.
- Weblab is Amazon's experimentation platform; Apollo is its deployment system.

**Assumptions (reasonable, not disclosed):**
- Exact funnel counts, latency budgets, QPS, catalog size, shard counts.
- That L1 is GBDT on shards and L2 is an MMoE-style DNN *in today's production*. The papers show the methods, not the current config.
- The internal search engine architecture (doc-partitioned, lexical + vector co-located) and the specific AWS services. Amazon.com uses in-house systems; AWS names are analogs.
- Label weights, blend formula, relevance thresholds, retraining cadences.
- How deeply LLM encoders and hints sit in the keyword-search path today.

---

## 16. References

All links checked to resolve (Nov 2026).

**Retrieval & matching**
1. Nigam et al., *Semantic Product Search*, KDD 2019 — https://arxiv.org/abs/1907.00937
2. Yu et al., *PECOS: Prediction for Enormous and Correlated Output Spaces*, JMLR 2022 — https://arxiv.org/abs/2010.05878 · code: https://github.com/amzn/pecos · blog: https://www.amazon.science/blog/amazon-open-sources-library-for-prediction-over-large-output-spaces
3. Zhang et al., *Fast Multi-Resolution Transformer Fine-tuning for XMC (XR-Transformer)*, NeurIPS 2021 — https://arxiv.org/abs/2110.00685
4. Chang et al., *Extreme Multi-label Learning for Semantic Matching in Product Search*, KDD 2021 — https://arxiv.org/abs/2106.12657

**Relevance, ranking & labels**

5. Reddy et al., *Shopping Queries Dataset: A Large-Scale ESCI Benchmark*, 2022 — https://arxiv.org/abs/2206.06588 · data: https://github.com/amazon-science/esci-data
6. Sorokina & Cantú-Paz, *Amazon Search: The Joy of Ranking Products*, SIGIR 2016 — https://www.amazon.science/publications/amazon-search-the-joy-of-ranking-products
7. Mahapatra et al., *Multi-label Learning to Rank through Multi-objective Optimization*, 2023 — https://www.amazon.science/publications/multi-label-learning-to-rank-through-multi-objective-optimization
8. Carmel et al., *Multi-objective Ranking Optimization for Product Search Using Stochastic Label Aggregation*, WWW 2020 — https://www.amazon.science/publications/multi-objective-ranking-optimization-for-product-search-using-stochastic-label-aggregation
9. Agrawal et al., *Rationale-Guided Distillation for E-Commerce Relevance Classification*, COLING 2025 Industry — https://aclanthology.org/2025.coling-industry.12
10. *Hint-augmented re-ranking: Efficient product search using LLM-based query decomposition*, Amazon Science 2025 — https://www.amazon.science/publications/hint-augmented-re-ranking-efficient-product-search-using-llm-based-query-decomposition
11. Joachims et al., *Unbiased Learning-to-Rank with Biased Feedback*, WSDM 2017 — https://arxiv.org/abs/1608.04468

**Knowledge & query understanding**

12. *Building commonsense knowledge graphs to aid product recommendation (COSMO, SIGMOD 2024)*, Amazon Science — https://www.amazon.science/blog/building-commonsense-knowledge-graphs-to-aid-product-recommendation

**Experimentation**

13. Bi et al., *Interleaved Online Testing in Large-Scale Systems*, WWW 2023 workshop — https://www.amazon.science/publications/interleaved-online-testing-in-large-scale-systems

**Rufus & LLM serving**

14. *The technology behind Amazon's GenAI-powered shopping assistant, Rufus*, Amazon Science — https://www.amazon.science/blog/the-technology-behind-amazons-genai-powered-shopping-assistant-rufus
15. *How Rufus doubled their inference speed and handled Prime Day traffic with AWS AI chips and parallel decoding*, AWS ML Blog, May 2025 — https://aws.amazon.com/blogs/machine-learning/how-rufus-doubled-their-inference-speed-and-handled-prime-day-traffic-with-aws-ai-chips-and-parallel-decoding/
16. *How Amazon scaled Rufus by building multi-node inference using AWS Trainium chips and vLLM*, AWS ML Blog, Aug 2025 — https://aws.amazon.com/blogs/machine-learning/how-amazon-scaled-rufus-by-building-multi-node-inference-using-aws-trainium-chips-and-vllm/
17. Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, 2024 — https://arxiv.org/abs/2401.10774
18. Fortune, *Amazon's Rufus … $10 billion in sales*, Nov 2025 — https://fortune.com/2025/11/02/amazon-rufus-ai-shopping-assistant-chatbot-10-billion-sales-monetization/

**Infrastructure**

19. Werner Vogels, *The Story of Apollo — Amazon's Deployment Engine*, 2014 — https://www.allthingsdistributed.com/2014/11/apollo-amazon-deployment-engine.html
20. AWS Well-Architected, *Reducing the Scope of Impact with Cell-Based Architecture* — https://docs.aws.amazon.com/wellarchitected/latest/reducing-scope-of-impact-with-cell-based-architecture/reducing-scope-of-impact-with-cell-based-architecture.html
