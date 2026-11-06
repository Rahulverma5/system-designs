# Google Search Ads — CTR Prediction, Smart Bidding & Auction (System Design)

> For every search: find relevant ads, predict click and conversion probabilities, compute auction-time bids, run the Ad Rank auction, assemble creatives, and charge only valid clicks. All in tens of milliseconds, at ~100k+ QPS.
> **Status:** as of Nov 2026, based on Google papers (2013–2022), Google Ads Help pages, and Google's 2025 announcements (AI Max, Smart Bidding Exploration, 2025 Ads Safety Report). Training and serving internals that aren't public are **labeled assumptions** (see [Facts vs assumptions](#15-facts-vs-assumptions)).
> **Interview script:** [ml-interview.md](ml-interview.md) is the 10-step Google ML system design version.

| Offline: logs, labels & models | Online: one query → auction | Deployment (GCP + AWS) |
|---|---|---|
| ![offline](offline.svg) | ![online](online.svg) | ![deployment](deployment.svg) |

---

## Contents
1. [30-second summary](#1-30-second-summary)
2. [What changed recently (2022 → 2025)](#2-what-changed-recently-2022--2025)
3. [Requirements](#3-requirements)
4. [Scale & back-of-envelope](#4-scale--back-of-envelope)
5. [The three-sided objective: users, advertisers, Google](#5-the-three-sided-objective-users-advertisers-google)
6. [Offline components](#6-offline-components)
7. [Online components](#7-online-components)
8. [Deployment architecture (cloud services)](#8-deployment-architecture-cloud-services)
9. [Request walkthrough (1–9)](#9-request-walkthrough-19)
10. [Key design decisions & trade-offs](#10-key-design-decisions--trade-offs)
11. [Failure modes & mitigations](#11-failure-modes--mitigations)
12. [Metrics & experimentation](#12-metrics--experimentation)
13. [Auction theory you should know](#13-auction-theory-you-should-know)
14. [Likely interview questions](#14-likely-interview-questions)
15. [Facts vs assumptions](#15-facts-vs-assumptions)
16. [References](#16-references)

---

## 1. 30-second summary

**Spoken version:**
> "Search ads is a real-time **retrieve → predict → bid → auction** pipeline that runs in parallel with organic search.
> 1. **Query understanding:** the query is normalized and embedded.
> 2. **Retrieval:** ads are matched by keyword match types (exact, phrase, broad via semantic embeddings) and by **AI Max** keywordless matching against landing pages. **Eligibility** filters then apply targeting, budget pacing, policy and one-ad-per-advertiser.
> 3. **Prediction:** for ~1k eligible ads, a large **pCTR DNN** with embeddings, attention and feature crosses predicts click probability per slot and format. Conversion and value models predict what happens after the click. The models are **trained continuously** because CTR is non-stationary, and **calibration** is critical because prices depend on the predictions.
> 4. **Smart Bidding:** turns advertiser goals into auction-time bids, e.g. bid = target CPA × pConv, with budget pacing and exploration.
> 5. **Auction:** **Ad Rank** combines bid, quality (expected CTR, ad relevance, landing-page experience), expected asset impact and context. Ads must clear per-position **thresholds**, and the winner pays roughly the minimum needed to keep its position.
> 6. **Logging and labels:** impressions, clicks and conversions are joined exactly-once into training labels and the billing ledger. Invalid clicks are filtered so advertisers aren't charged.
>
> The hard parts are calibration at scale, delayed and modeled conversions, non-stationarity, the latency budget, and balancing user experience, advertiser ROI and revenue."

**Five things to remember:**
1. **Expected value ranking:** roughly *bid × pCTR × quality*, so a **calibrated** pCTR is money.
2. **Online learning:** the data drifts by the hour, so models train continuously on the stream.
3. **Auction-time bidding:** Smart Bidding sets a bid **per query** from pConv and value.
4. **Ad Rank thresholds and pricing:** quality lowers your price; thresholds keep bad ads off the page.
5. **Exactly-once joins** of impressions, clicks and conversions feed both **training** and **billing**.

---

## 2. What changed recently (2022 → 2025)

| Area | Before | Recent | Why it matters |
|---|---|---|---|
| CTR model | Large-scale logistic regression with FTRL-Proximal (2013 "view from the trenches") | Large DNNs: embeddings + attention + feature crosses; **Shampoo** second-order optimization, **distillation**, **SmeLU** for reproducibility (Factory Floor, 2022) | Higher accuracy at a fixed serving cost; stable predictions across retrains |
| Matching | Keyword match types; broad match by lexical expansion | Semantic broad match; **AI Max for Search** (GML 2025): one-click search-term matching (broad + **keywordless** from landing pages and assets), text customization, final-URL expansion | Ads reach intent, not just keywords. Google claims ~14% more conversions at similar CPA/ROAS (~27% for mostly exact/phrase campaigns) |
| Bidding | Smart Bidding (tCPA, tROAS, Max conversions) | **Smart Bidding Exploration** (2025): opt-in flexible tROAS (−5…30%) to win new query categories. Google reports **+18%** unique converting query categories and **+19%** conversions | Builds an explore/exploit trade-off into bidding |
| Creatives | Advertiser-written RSA assets | **Gemini-generated** headlines and images (text customization, PMax assets) | More combinations to test; the system picks the best asset combination per query |
| Ads safety | Classifiers + human review | **Gemini-powered** enforcement. 2025 Ads Safety Report: **8.3B ads** blocked or removed, **24.9M accounts** suspended, >99% stopped before running, **80% fewer** incorrect suspensions (Google's figures) | LLMs judge intent and context, not just keywords |
| Measurement | Cookie-based conversion tracking | **Consent mode** + **modeled conversions**, **enhanced conversions** (hashed first-party data) | Training labels survive privacy changes |
| New surfaces | Search results page only | Ads in **AI Overviews** and tests in **AI Mode** | New layouts and contexts for pCTR and auction |

---

## 3. Requirements

### Functional
| # | Requirement |
|---|---|
| F1 | For each query, show 0–N relevant ads (top and bottom of page, Shopping, AI Overviews) or none when quality is too low |
| F2 | Support advertiser controls: keywords + match types, negatives, targeting (geo, device, schedule, audiences), budgets, bid strategies (manual CPC, tCPA, tROAS, Max conversions / value) |
| F3 | Charge per valid click; never exceed budget limits beyond published rules; refund invalid clicks |
| F4 | Track conversions (tag, offline import, enhanced conversions) and attribute them to clicks |
| F5 | Policy: block disallowed ads, sites and advertisers; honor sensitive-query restrictions |
| F6 | Reporting and diagnostics for advertisers (Quality Score, search terms, auction insights) |

### Non-functional
| Property | Target (illustrative) |
|---|---|
| Latency | Ads must not slow search: ~60 ms p99 ads budget in parallel with organic |
| Throughput | ~100k+ QPS average, 2–3× at peak |
| Freshness | Campaign edits live in minutes; new clicks affect models within minutes to hours |
| Correctness | **Exactly-once** billing; calibrated predictions per slice |
| Availability | Failing open = **no ads** (organic still works); never fail search because of ads |
| Fairness & stability | Reproducible predictions; no sudden swings in advertiser spend |
| Privacy | Consent-aware; aggregated measurement; hashed PII only |

---

## 4. Scale & back-of-envelope

*Public estimates put Google at roughly 10B searches per day (estimates vary). Everything else is an **assumption** for interview math. The Factory Floor coverage cites billions of weights, 100B+ training examples and 100k+ inference QPS.*

| Quantity | Estimate | Implication |
|---|---|---|
| Ad requests | ~10B/day → **~115k QPS** average, ~250k+ peak | Multi-region, horizontally scaled ads mixer |
| Candidates scored | ~1k per query → **~100M+ pCTR predictions per second** | Batching on TPU; distillation; cheap features |
| Ads shown | ~1–4 per query with ads | Most candidates lose |
| Clicks | ~a few % of impressions → billions per day | Click server must be highly available |
| Training data | 100B+ examples, retained over months | Sampling with importance weights |
| Impression logs | 10B × ~2 KB ≈ **~20 TB/day** | Streaming join + warehouse |
| Campaign DB | Hundreds of millions of keywords and ads | Sharded, strongly consistent DB (F1 on Spanner) |
| Budget counters | Millions of active campaigns updated per click | In-memory counters + periodic reconciliation |

**Takeaway:** every candidate's prediction must cost microseconds, and **all money paths (clicks, spend, billing) must be exactly-once**.

---

## 5. The three-sided objective: users, advertisers, Google

- **Users:** relevant, non-annoying ads.
  - Low-quality ads train users to ignore ads (**ad blindness**), which costs long-term revenue.
  - Mechanisms: quality components in Ad Rank, **thresholds**, and "no ads" when nothing is good enough.
- **Advertisers:** conversions at their target cost (CPA / ROAS) and predictable spend.
  - Mechanisms: Smart Bidding, calibrated predictions, invalid-click protection, reproducible models, budget pacing.
- **Google:** revenue = Σ price per click over valid clicks, but only sustainable if users and advertisers stay.
  - Mechanisms: an auction that rewards quality (higher quality → lower CPC), long-term holdbacks that measure user ad CTR over months.

**Interview line:** *"Rank by expected value, bid × pCTR, adjusted by quality and user-experience terms. Set thresholds so low-quality ads never show. Evaluate with long-term user metrics and advertiser ROI, not just short-term RPM."*

---

## 6. Offline components

For each: **What → How → Why → Benefit → Trade-offs → Interview angle.**

### 6.1 Data & logs
- **What:** query and impression logs (with **served predictions, positions, prices, model version**), click logs (click server, **gclid**), conversions (Google tag, offline imports, enhanced conversions), advertiser data (campaigns, keywords, bids, budgets, targets), crawled landing pages, policy and invalid-traffic labels.
- **How:** events → **Pub/Sub** → **Dataflow** → **BigQuery** / **GCS**. Internally the ads warehouse was **Mesa** and its successor **Napa**; the campaign database is **F1** on Spanner.
- **Why:** labels are clicks and conversions, and logging the *served* scores enables calibration checks and counterfactual evaluation.
- **Trade-offs:** volume (~20 TB/day); privacy requires retention limits, consent handling and aggregation.

### 6.2 Joins & labels
- **Impression ↔ click join:** clicks arrive seconds to minutes after impressions, possibly in a different datacenter.
  - **Photon** (Google, 2013) is a fault-tolerant, exactly-once stream joiner built for this. It feeds both **billing** and **training**.
  - **Why exactly-once:** a duplicate join overcharges an advertiser; a missing one undercounts.
- **Delayed conversion labels:** conversions can arrive days or weeks later (attribution windows up to 90 days).
  - Treating "not yet converted" as negative biases pConv **down**.
  - Fixes: delay models, label-correction or importance weighting; Google has studied **many conversions per click** with delayed feedback (2021).
- **Invalid traffic (IVT):** bot and fraudulent clicks are removed before they become labels or charges, both in real time and offline.
- **Attribution:** data-driven attribution splits conversion credit across touchpoints.
- **Consent & privacy:** when users decline cookies, **consent mode** sends cookieless pings and Google reports **modeled conversions**. **Enhanced conversions** match hashed first-party data.
- **Sampling:** downsample non-clicks, then re-weight each kept example by 1/rate so the model stays **calibrated**.
- **Interview angle:** *"How do you train a conversion model when labels arrive 30 days late?"* → don't wait 30 days. Train on fresh data with a delay model (P(converted by now | converts eventually)), or use importance weighting and label correction. Monitor calibration on mature cohorts.

### 6.3 Features & representations
- **Sparse IDs:** query, keyword, ad, advertiser and domain IDs feed huge hashed embedding tables with billions of parameters.
- **Query ↔ ad text:** attention / Transformer encoders and n-gram crosses over the query, keyword, headline and landing page. The Factory Floor paper discusses attention layers and bigram features for efficiently representing query-ad pairs.
- **LLM signals:** Gemini-class understanding of query intent and landing pages powers semantic broad match and AI Max. At serving time it is **distilled into small encoders** (assumption about the exact setup) to fit latency.
- **Context:** device, location, time, **slot position**, ad format, assets shown, page layout (top of page vs AI Overview).
- **Historical stats:** smoothed CTR by advertiser, domain and query class, with **real-time counters** updated from the stream.
- **Feature store:** the same definitions serve offline training and online inference.
- **Trade-off:** huge embedding tables bring memory and serving cost, plus cold start for new IDs. Mitigations: hierarchical back-off (ad → ad group → advertiser → domain), content features.

### 6.4 Click & conversion models
- **pCTR model:**
  - A DNN with embeddings, attention and feature crosses (DCN-style), trained with log loss, sometimes plus rank losses.
  - Reported scale: billions of weights and 100B+ examples.
- **Continuous / online learning:** CTR is **non-stationary** (news, seasonality, new advertisers, auction dynamics), so models train **continuously** on the stream and push often. In 2013 this was logistic regression with **FTRL-Proximal** and per-coordinate learning rates; today the same principle applies to DNNs.
- **Efficiency (Factory Floor):** a large fraction of cost is serving and training compute, so Google uses:
  - **Shampoo**, a second-order optimizer, for faster convergence.
  - **Distillation** from larger teachers into the serving model.
  - Low-precision arithmetic and careful feature selection.
- **Reproducibility (Factory Floor):** identical retrains can give noticeably different predictions per ad, which hurts advertisers and A/B tests. **SmeLU** (a smooth ReLU) and ensembles reduce this prediction churn.
- **pConv and value models:** used by Smart Bidding. They predict conversion probability and value per auction and are delayed-feedback-aware.
- **Position and format bias:** P(click) depends on slot and format, so their effect is modeled separately (a factorized or "position" term). Quality is then position-independent and can be compared across slots in the auction.
- **Interview angle:** *"Why not just maximize AUC?"* → the auction uses the **absolute probability** (bid × pCTR). A model with better AUC but worse calibration misprices ads, so you track **calibration bias per slice** and **log loss**, not only AUC.

### 6.5 Quality, bidding & safety models
- **Quality components:** ad relevance and **landing-page experience** models, combined with expected CTR. Advertisers see these as a **Quality Score** (1–10) *diagnostic*. Google states that Quality Score itself is not an auction input; the underlying auction-time signals are.
- **Smart Bidding models:** auction-time conversion-rate and value prediction with context (device, location, time, audience, query), plus seasonality adjustments.
- **Budget pacing:** forecast spend, then use bid landscapes and pacing multipliers so a daily budget lasts all day and isn't spent at 9 a.m.
- **Exploration:** Smart Bidding Exploration lets tROAS go 5–30% lower so the system can try new query categories (explore/exploit).
- **Invalid-click models:** real-time and offline detectors; advertisers aren't charged for invalid clicks.
- **Ads safety (Gemini):** LLM-based review of ads, sites and advertisers. Google reports 8.3B ads blocked or removed and 24.9M accounts suspended in 2025.

### 6.6 Eval, calibration & release
- **Offline:**
  - Log loss, AUC.
  - **Calibration bias** = Σ predictions / Σ labels − 1, overall and per slice (advertiser, query class, device, position).
  - **Prediction churn** between retrains.
- **Calibration:** calibration layers (e.g. isotonic / Platt-style, or per-slice correction) plus monitoring. A 5% overestimate of pCTR means ~5% mispricing.
- **Auction simulation:** replay logged auctions with the new model to estimate revenue, CPC, advertiser value and user metrics *before* live traffic. This is essential because auctions are **interactive**: changing one ad's score changes everyone's prices.
- **Live A/B + holdbacks:** user ad CTR and long-term **ad blindness**, advertiser ROI and conversions, **RPM**. Long-term holdbacks reveal user-learning effects.
- **Release:** shadow scoring → canary → ramp; continuous small updates with auto-rollback.

### 6.7 Continuous learning & market feedback
- New clicks reach the model within minutes to hours; late conversions keep updating bidding models.
- **Advertisers adapt** (bids, budgets, creatives), so the market is non-stationary *and* strategic.
- Exploration reduces selection bias: you only observe clicks on ads you showed.

---

## 7. Online components

### 7.1 Surfaces & edge
- **Surfaces:** Google Search (top / bottom), **AI Overviews / AI Mode**, Shopping (product listing ads), Maps (local), Search partners. YouTube and Display use separate stacks that share models and bidding.
- **Edge:** Cloud DNS → Global HTTPS LB (GFE) → **Cloud Armor** (first line against bots) → Google Web Server, which calls the **ads mixer in parallel** with organic search.
- **Click server:** logs the click (gclid) and redirects to the advertiser's site.

### 7.2 Query understanding (~5 ms)
- Normalize and spell-correct.
- Classify **commercial intent** and category.
- Compute an **LLM-distilled query embedding**.
- Gather context: device, location, time, signed-in signals where allowed, page layout.
- Sensitive queries may get no ads.

### 7.3 Ad retrieval & matching (~10 ms, ~10k candidates)
| Source | How | Notes |
|---|---|---|
| Exact / phrase | Inverted index keyword → ads + close variants | Precise, cheap |
| Broad match | **Semantic** match via query / keyword embeddings (ANN) | Recall on intent |
| **AI Max** | Keywordless: landing pages + assets ↔ query intent | Google-claimed conversion lift |
| Shopping | Product-feed match (Merchant Center) | Structured attributes |
| Dynamic Search Ads | Ads generated from advertiser site content | No keywords needed |
| Audiences | Remarketing and customer lists as bid signals | Privacy-gated |

### 7.4 Eligibility (~3 ms, ~10k → ~1k)
- Targeting (geo, schedule, device), **negative keywords**.
- **Budget pacing gate:** does the campaign have spend left at this moment?
- Policy (approved ads only), one ad per advertiser, age / consent rules, restricted categories.

### 7.5 Prediction (~15 ms p99)
- For each eligible ad and candidate slot / format: **pCTR**, **pConv**, expected **value**, and quality components (ad relevance, landing-page experience).
- One **batched TPU call** for ~1k ads; features from Bigtable / Memorystore.
- **Calibration** applies here.

### 7.6 Smart Bidding (~3 ms)
- **tCPA:** bid ≈ tCPA × pConv.
- **tROAS:** bid ≈ E[conv value] ÷ tROAS.
- **Max conversions / value under a budget:** bid ≈ λ-scaled value, with λ (the pacing multiplier) tuned so spend matches the budget. This is the Lagrangian of "max conversions s.t. spend ≤ budget".
- **Exploration** (flexible tROAS), seasonality adjustments, signals (device, time, audience).
- **Manual CPC:** the advertiser's max CPC (optionally adjusted).

### 7.7 Auction (~2 ms)
- **Ad Rank** = f(bid, quality of ad + landing page, Ad Rank thresholds, competitiveness of the auction, context of the search, expected impact of assets and formats). These are the **6 factors** Google lists.
- **Thresholds:** minimum Ad Rank per position, so top-of-page needs more. Ads below every threshold don't show.
- **Allocation:** fill top and bottom slots by Ad Rank.
- **Pricing:** the advertiser usually pays **less than the max bid**, roughly the minimum needed to keep its position and clear thresholds (second-price-like). Higher quality → lower CPC for the same position.

### 7.8 Creative assembly (~3 ms)
- **Responsive Search Ads:** choose the best headline / description combination for this query (asset-combination ranking).
- Add assets (sitelinks, callouts, images, prices) that are expected to raise CTR *and* fit the slot.
- **AI-generated assets** (Gemini) are pre-generated offline and selected online.

### 7.9 Response, click & billing
- Render with a "Sponsored" label; log impressions with predictions and prices → **Pub/Sub**.
- **Click** → click server → gclid → advertiser site.
- **Invalid-click** filtering (real-time + offline) → valid clicks only → **budget counters** (Memorystore, cross-region aggregation) → **billing ledger** (Spanner / F1, exactly-once) → invoices.

### 7.10 Conversions & feedback
- Google tag fires on the advertiser's site; offline CRM uploads via gclid; enhanced conversions (hashed); consent mode → modeled conversions; data-driven attribution.
- Conversions become **training labels** days later.

### 7.11 Latency budget & fallbacks
| Stage | Budget (illustrative) |
|---|---|
| Query understanding | 5 ms |
| Retrieval | 10 ms |
| Eligibility | 3 ms |
| Prediction | 15 ms |
| Bidding + auction + creative | 8 ms |
| Network / slack | ~19 ms |
| **Total** | **~60 ms p99** |

| Failure | Fallback |
|---|---|
| Model servers slow | Lighter / distilled model |
| Ads timeout | Show **organic only** (never block search) |
| Pacing service down | Conservative throttling |
| Index stale | Last good snapshot |

---

## 8. Deployment architecture (cloud services)

Google runs on internal infrastructure (Borg, Spanner/F1, Bigtable, Photon, Mesa/Napa, Colossus, Monarch). The diagram maps the design to **GCP managed services**, with official icons, and shows the **AWS equivalent** under every tile.

### 8.1 Layers (matching `deployment.svg`)
1. **Users, edge & clicks:** Cloud DNS → Global HTTPS LB → Cloud Armor → Search frontend → ads mixer. The **Click server** logs gclid and redirects.
2. **Online ad serving (GKE, multi-region):**
   - **Microservices:** ads mixer, retrieval & eligibility, prediction, Smart Bidding, auction & creative, impression logger.
   - **Model serving:** Vertex AI Vector Search (semantic retrieval), **TPU node pools** (pCTR / pConv / quality), distilled LLM encoders.
   - **Stores:** **Spanner (F1)** for campaigns, bids and budgets; **Memorystore** for spend counters; an ad serving index; Vertex AI Feature Store; Bigtable; Cloud Storage.
3. **Events, invalid traffic & billing:** Pub/Sub → **Dataflow join** (Photon-style, exactly-once) → Bigtable counters (seconds) and BigQuery (Mesa / Napa). Pub/Sub also feeds the **invalid-traffic filter** → **billing ledger**.
4. **Advertiser & policy plane:**
   - Google Ads UI / API writes to Spanner (F1); the **ad index builder** rebuilds the serving index within minutes.
   - **Policy review (Gemini)**, landing-page crawler, **conversion APIs**, Gemini asset generation.
5. **Training & eval (TPU):** training data on GCS → TPU pods (continuous) → **auction simulator** → Model Registry → CI/CD → Vertex AI Pipelines → deploy.
6. **Ops, experiments, privacy & governance:** Cloud Monitoring (Monarch), Logging + Trace (Dapper), A/B platform, consent & DLP, IAM / VPC-SC / CMEK, multi-region resilience.

### 8.2 Why these choices
| Choice | Why |
|---|---|
| **Spanner (F1)** for campaigns, bids, budgets, ledger | Money and advertiser settings need **strong consistency** and global replication. F1 was built for AdWords |
| **Memorystore** spend counters + periodic reconciliation | Per-click budget checks must be sub-ms. Eventual consistency is acceptable within published overdelivery rules, reconciled to the ledger |
| **Pub/Sub + Dataflow exactly-once join** | Clicks and impressions arrive out of order across regions. Billing and labels must not double-count (Photon's job internally) |
| **TPU batched inference** | ~100M+ predictions per second; batching amortizes cost; same hardware family as training |
| **Vector Search** for broad match / AI Max | Semantic retrieval at low latency over hundreds of millions of keywords and ads |
| **Separate advertiser plane** | Write-heavy, user-facing CRUD plus policy review must not affect query-path latency |
| **Fail open to "no ads"** | Ads must never break search |

### 8.3 AWS equivalents
| GCP (internal) | AWS |
|---|---|
| Cloud DNS / Global LB / Cloud Armor | Route 53 / ALB + Global Accelerator / WAF + Shield |
| GKE (Borg) | EKS |
| Spanner (F1) | Aurora DSQL (or DynamoDB with transactions) |
| Memorystore | ElastiCache |
| Bigtable | DynamoDB |
| Vertex AI Vector Search | OpenSearch k-NN |
| Vertex AI Feature Store / Model Registry / Pipelines / endpoints | SageMaker Feature Store / Model Registry / Pipelines / endpoints |
| TPU v5p / Trillium | Trainium (Trn2) for training; Inferentia / GPU for serving |
| Pub/Sub | Kinesis Data Streams / MSK |
| Dataflow (Photon-style join) | Managed Service for Apache Flink |
| BigQuery (Mesa / Napa) | Redshift / Athena |
| Cloud Storage (Colossus) | S3 |
| Gemini on Vertex AI (policy, assets) | Bedrock |
| Invalid-traffic models | Fraud Detector / SageMaker |
| Cloud DLP / consent tooling | Macie + Lake Formation |
| Cloud Monitoring / Trace | CloudWatch / X-Ray |
| Cloud Build / Artifact Registry / Cloud Deploy | CodeBuild / ECR / CodePipeline |

---

## 9. Request walkthrough (1–9)

Example: a user searches **"running shoes for flat feet"** on mobile.

| Step | What happens |
|---|---|
| **1** | Query → DNS → GFE → Cloud Armor → search frontend → **ads mixer** (in parallel with organic) |
| **2** | **Query understanding:** commercial intent (shopping), category = footwear, query embedding, mobile, location |
| **3** | **Retrieval:** exact / phrase keywords ("running shoes"), broad match (semantic: "stability running shoes"), AI Max (landing pages about flat-feet shoes), Shopping feeds → ~10k ads |
| **4** | **Eligibility:** geo / device targeting, negatives (e.g. "-kids"), budget pacing, policy, one ad per advertiser → ~1k |
| **5** | **Prediction:** pCTR per slot and format, pConv, value, quality for all ~1k on TPU |
| **6** | **Smart Bidding:** e.g. a tCPA = $20 advertiser with pConv = 4% bids ≈ $0.80 for this query; a tROAS advertiser bids from E[value] |
| **7** | **Auction:** Ad Rank from bid × quality, asset impact, context; per-position thresholds; 3 ads win top, 1 bottom; each pays ≈ the minimum to hold its position |
| **8** | **Creative:** best RSA headline combo ("Stability Shoes for Flat Feet"), sitelinks, price assets |
| **9** | Response rendered with "Sponsored"; impressions logged → Pub/Sub. On click: click server → gclid → site, IVT check, spend counter, ledger. A purchase 3 days later → conversion → label |

---

## 10. Key design decisions & trade-offs

| Decision | Chosen | Alternative | Why | Cost |
|---|---|---|---|---|
| Ranking objective | **Bid × pCTR × quality (+ asset impact, thresholds)** | Bid only | Rewards relevance; protects users; long-term revenue | Requires calibrated, robust quality signals |
| Pricing | **Second-price-like (minimum to keep position)** | First-price (Ad Manager moved to first-price in 2019) | Encourages truthful-ish bidding; simple for advertisers | Not exactly incentive-compatible (GSP ≠ VCG) |
| Bidding | **Auction-time Smart Bidding** | Manual CPC | Uses per-query signals advertisers can't see; optimizes their goal | Less transparency; needs trust and controls |
| Model training | **Continuous / online** | Daily batch | Non-stationary CTR; fresh ads | Pipeline complexity; harder reproducibility |
| Model family | **Large DNN + distillation** | Logistic regression (FTRL) | Accuracy on text and context interactions | Serving cost → distillation, TPU batching |
| Calibration | **Explicit layer + per-slice monitoring** | Trust the raw model | Price = f(pCTR); errors become money | Extra components; slices can be sparse |
| Matching | **Keywords + semantic + keywordless (AI Max)** | Keywords only | Captures intent; more conversions | Less advertiser control → search-term reports, negatives, brand controls |
| Budget enforcement | **Fast counters + async reconciliation** | Synchronous strongly consistent check per click | Latency | Small overdelivery, bounded by policy |
| Joins | **Exactly-once stream join** | Batch join | Billing correctness + fresh labels | Hard distributed-systems problem |
| Failure mode | **Fail open → no ads** | Block or slow search | Search UX comes first | Lost revenue during incidents |

---

## 11. Failure modes & mitigations

| Failure | Cause | Mitigation |
|---|---|---|
| Miscalibrated pCTR | Distribution shift, sampling bugs | Calibration layer, per-slice bias monitors, auto-rollback |
| Prediction churn | Non-determinism in training | SmeLU, ensembles, warm starts, reproducibility metrics |
| Underestimated pConv | Delayed labels treated as negatives | Delay modeling, label correction, mature-cohort checks |
| Click fraud / bots | Adversaries | Cloud Armor, real-time + offline IVT detection, refunds |
| Double charging / lost clicks | Join failures across datacenters | Exactly-once join with dedup IDs (Photon), ledger reconciliation |
| Budget blow-through | Counter lag, traffic spikes | Pacing gates, conservative throttling, reconciliation |
| Ad blindness | Too many / low-quality ads | Quality thresholds, long-term holdbacks, no-ads option |
| Policy violations / scams | Malicious advertisers | Gemini policy review, account-level enforcement, appeals |
| Feedback loop / selection bias | Only shown ads get labels | Exploration (Smart Bidding Exploration), position modeling, randomization |
| Cold-start ads | No history | Back-off to ad group / advertiser / domain features, text and landing-page features |
| Latency spikes | TPU queueing, slow stores | Batching, timeouts, lite model, organic-only fallback |
| Privacy regression | Consent changes, PII leaks | Consent mode, hashing, DLP scans, aggregation thresholds |

---

## 12. Metrics & experimentation

- **User:** ad CTR, ad coverage (how often ads show), long-term ad blindness (holdback CTR trend), "bad ad" rate, page latency.
- **Advertiser:** conversions, CPA / ROAS vs target, spend stability, invalid-click rate.
- **Platform:** revenue, **RPM** (revenue per 1,000 queries), cost per prediction.
- **Model:** log loss, AUC, **calibration bias per slice**, prediction churn, freshness lag.

**Experimentation:**
- Auction simulation first, then A/B with query- or user-level hashing.
- Guardrails on user CTR, advertiser ROI and latency.
- Long-term holdbacks for user learning.
- Marketplace effects mean a change helps some advertisers and hurts others; analyze by segment.

---

## 13. Auction theory you should know

- **VCG:** each winner pays the externality it imposes on others. Truthful bidding is dominant, but VCG is complex and revenue can be lower.
- **GSP (generalized second price):** each slot winner pays the minimum bid needed to beat the next advertiser's Ad Rank, adjusted for quality.
  - Not truthful in general, but has stable equilibria (locally envy-free).
  - Search ads historically used GSP-style pricing. Google's help pages say you **usually pay less than your max bid**, without publishing the exact formula.
- **Reserve prices / thresholds:** Google uses per-position **Ad Rank thresholds**. They raise revenue in thin auctions and keep low-quality ads off the page.
- **First-price:** Google Ad Manager (display) moved to a unified first-price auction in 2019. Bidders then need **bid shading**.
- **Autobidding changes the game:** when Smart Bidding bids on advertisers' behalf against tCPA / tROAS constraints, the auction becomes a constrained-optimization market. Pacing multipliers λ are the dual variables.

---

## 14. Likely interview questions

1. **Design a CTR prediction system for search ads.**
   Data and labels (joins, sampling with weights) → features → DNN → continuous training → calibration → serving (batched TPU) → eval (log loss, calibration, auction sim, A/B).
2. **Why is calibration more important than AUC here?**
   The auction multiplies bid × pCTR; mispredicted probabilities misprice ads and change who wins.
3. **How do you handle position bias?**
   Model the position / format effect separately (factorized term); estimate position-independent quality; use randomization for unbiased estimates.
4. **How do you train with delayed conversions?**
   Delay modeling, importance weighting, label correction, mature-cohort calibration, fast click models plus slower conversion models.
5. **How does Smart Bidding compute a bid?**
   bid ≈ tCPA × pConv, or E[value] / tROAS. With a budget: Lagrangian pacing multiplier. Plus exploration.
6. **Explain Ad Rank and pricing.**
   Six factors (bid, quality, thresholds, competition, context, asset impact); pay about the minimum to keep the position; higher quality → lower CPC.
7. **How do you prevent double billing?**
   Exactly-once stream join with unique IDs, idempotent ledger writes, reconciliation.
8. **How do you detect click fraud?**
   Edge defenses, real-time rules and models, offline graph and behavioral analysis, refunds, labels removed from training.
9. **How do you evaluate a new pCTR model safely?**
   Offline log loss and calibration → auction simulation (revenue, CPC, advertiser value) → shadow → small A/B with guardrails → long-term holdback.
10. **New ad with no history?**
    Back-off features (ad group, advertiser, domain), text and landing-page understanding, exploration.
11. **How would you use LLMs here?**
    Query intent and landing-page understanding (distilled), semantic / keywordless matching (AI Max), asset generation, policy enforcement (Gemini). Keep the hot path small.
12. **Where does each piece run in the cloud?**
    Section 8: Spanner for campaigns and ledger, Memorystore counters, Pub/Sub → Dataflow join, TPU serving, Vector Search, Vertex AI; plus the AWS mapping.

---

## 15. Facts vs assumptions

**Public (papers, Help pages, official reports):**
- FTRL-Proximal online LR (2013).
- Factory Floor themes: online learning, efficiency, reproducibility, calibration, Shampoo, distillation, SmeLU, attention for query-ad pairs.
- Photon, Mesa, Napa, F1.
- Ad Rank's 6 factors and per-position thresholds; you pay less than the max bid; Quality Score is a diagnostic, not an auction input.
- Smart Bidding strategies; Smart Bidding Exploration (5–30%, +18% / +19% per Google).
- AI Max (GML 2025; Google-claimed lifts).
- Consent mode, modeled and enhanced conversions.
- 2025 Ads Safety Report numbers.

**Reported by secondary coverage:** billions of weights, 100B+ examples, 100k+ QPS for the CTR model.

**Assumptions:**
- All QPS, latency, funnel counts and storage numbers.
- Exact model architectures in production today; how LLMs are distilled for serving.
- Exact pricing formula (Google doesn't publish it).
- The GCP / AWS mapping, since Google uses internal infrastructure.

---

## 16. References

**Papers**
- McMahan et al., *Ad Click Prediction: a View from the Trenches* (KDD 2013) — https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/
- Anil et al., *On the Factory Floor: ML Engineering for Industrial-Scale Ads Recommendation Models* (2022) — https://arxiv.org/abs/2209.05310
- Gupta, Koren, Singer, *Shampoo: Preconditioned Stochastic Tensor Optimization* (ICML 2018) — https://arxiv.org/abs/1802.09568
- Shamir, Lin, Coviello, *Smooth Activations and Reproducibility in Deep Networks* (SmeLU) — https://arxiv.org/abs/2010.09931
- *Handling Many Conversions per Click in Modeling Delayed Feedback* (Google, 2021) — https://arxiv.org/abs/2101.02284
- Wang et al., *DCN V2: Improved Deep & Cross Network* — https://arxiv.org/abs/2008.13535

**Google infrastructure papers**
- Photon: fault-tolerant joining of continuous data streams — https://research.google/pubs/photon-fault-tolerant-and-scalable-joining-of-continuous-data-streams/
- Mesa: geo-replicated near-real-time data warehousing — https://research.google/pubs/mesa-geo-replicated-near-real-time-scalable-data-warehousing/
- Napa: scalable data warehousing at Google — https://research.google/pubs/napa-powering-scalable-data-warehousing-with-robust-query-performance-at-google/
- F1: a distributed SQL database that scales — https://research.google/pubs/f1-a-distributed-sql-database-that-scales/

**Google Ads Help & announcements**
- About Ad Rank — https://support.google.com/google-ads/answer/1722122
- Auction — https://support.google.com/google-ads/answer/142918
- About Quality Score — https://support.google.com/google-ads/answer/6167118
- About Smart Bidding — https://support.google.com/google-ads/answer/7065882
- About Target CPA bidding — https://support.google.com/google-ads/answer/6268632
- About Smart Bidding Exploration — https://support.google.com/google-ads/answer/16294686
- Smart Bidding Exploration (Google blog) — https://blog.google/products/ads-commerce/smart-bidding-exploration-ai/
- Google Marketing Live 2025 roundup (AI Max, ads in AI Overviews / AI Mode) — https://support.google.com/google-ads/answer/16290177
- About consent mode — https://support.google.com/google-ads/answer/10000067
- About modeled online conversions — https://support.google.com/google-ads/answer/10081327
- About enhanced conversions — https://support.google.com/google-ads/answer/9888656
- 2025 Ads Safety Report (PDF) — https://services.google.com/fh/files/blogs/global_2025_adssafetyreport.pdf
