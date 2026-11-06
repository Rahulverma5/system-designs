# YouTube Recommendations — System Design

> The recommender behind YouTube Home, Watch Next, Shorts, and personalized search. It picks ~20–40 videos for each request from a corpus of billions, for 2B+ users.
> **Status:** as of Nov 2026, based on YouTube / Google DeepMind publications and talks up to 2025. These are cited inline, with **labeled assumptions** where details aren't public (see [Facts vs assumptions](#15-facts-vs-assumptions)).
> **Interview script:** [ml-interview.md](ml-interview.md) is the 10-step Google ML system design version.

| Offline: data, models & training | Online: serving one request | Deployment on Google Cloud |
|---|---|---|
| ![offline](offline.svg) | ![online](online.svg) | ![deployment](deployment.svg) |

---

## Contents
1. [30-second summary](#1-30-second-summary)
2. [What changed recently (2023 → 2025)](#2-what-changed-recently-2023--2025)
3. [Requirements](#3-requirements)
4. [Scale & back-of-envelope](#4-scale--back-of-envelope)
5. [What "good" means: optimizing for the viewer](#5-what-good-means-optimizing-for-the-viewer)
6. [Offline components](#6-offline-components)
7. [Online components (serving funnel)](#7-online-components-serving-funnel)
8. [Deployment architecture (cloud services)](#8-deployment-architecture-cloud-services)
9. [Request walkthrough (1–9)](#9-request-walkthrough-19)
10. [Key design decisions & trade-offs](#10-key-design-decisions--trade-offs)
11. [Failure modes & mitigations](#11-failure-modes--mitigations)
12. [Metrics & experimentation](#12-metrics--experimentation)
13. [How it evolves](#13-how-it-evolves)
14. [Likely interview questions](#14-likely-interview-questions)
15. [Facts vs assumptions](#15-facts-vs-assumptions)
16. [References](#16-references)

---

## 1. 30-second summary

**Spoken version:**
> "YouTube recommendations is a multi-stage funnel.
> - **Candidate generation** pulls about 10k videos from billions using several sources in parallel. The newest is a **Gemini-based generative retriever** (YouTube calls it the LRM, published as PLUM) that represents each video as a **Semantic ID** (discrete tokens learned from the video's content) and generates the IDs of videos to watch next. Alongside it run a classic **two-tower embedding model with ANN search**, subscriptions, fresh-content and exploration sources.
> - After **policy and quality filters**, a cheap **pre-ranker** narrows to about 500.
> - A **multitask MMoE ranker** on TPUs then predicts many outcomes: click, watch time, like, dislike, share, survey satisfaction, dismiss.
> - A **value model** combines them into one score that rewards *valued* watch time and satisfaction rather than raw clicks. It also boosts authoritative sources and demotes borderline content.
> - A **re-ranker** adds diversity, freshness and exploration.
>
> Everything is logged, so it continuously retrains the models. The main challenges are latency, at hundreds of thousands of QPS with ~150 ms budgets; freshness, since hundreds of hours are uploaded every minute; feedback loops; and optimizing for long-term satisfaction rather than clickbait."

**Five things to remember:**
1. **Funnel:** retrieval (recall) → filter → pre-rank → rank (precision) → re-rank (page quality).
2. **Semantic IDs + LLM retrieval** (2023–25): videos become tokens, so a Gemini model can "speak YouTube". This helps cold start and long-tail videos.
3. **Multitask ranking** (MMoE) plus a **value model** that weighs engagement against satisfaction.
4. **Satisfaction ≠ watch time:** surveys, negative feedback and long-term surrogates guard against clickbait.
5. **Continuous training plus exploration:** fresh content and corpus health are first-class goals.

---

## 2. What changed recently (2023 → 2025)

| Area | Classic (2016–2020) | Recent (2023–2025) | Why it matters |
|---|---|---|---|
| Video representation | Random **hashed video IDs** → embedding tables | **Semantic IDs**: RQ-VAE tokens from multimodal content embeddings (title, description, transcript, audio, frames) | New and rare videos share parameters with similar content, which helps cold start and generalization; embedding tables get smaller |
| Retrieval | Two-tower DNN + ANN (Covington 2016; sampling-bias-corrected two-tower 2019) | **Generative retrieval with an LLM**: PLUM / "Large Recommender Model" built from a **Gemini** checkpoint, which *generates* Semantic IDs | Uses world knowledge; reported to be strongest for new users, fresh videos and hard cases |
| LLM adaptation | — | **Continued pre-training (CPT)** on text↔SID pairs and masked watch sequences, then **task fine-tuning** per surface | The model becomes "bilingual" in English and YouTube's video vocabulary |
| LLM serving cost | — | Smaller / Flash-class and MoE models, plus an **offline batch table** (seed video → recs for the top ~20M videos daily); a reported >95% serving-cost cut | Makes an LLM affordable at 2B+ users |
| Ranking | Multitask **MMoE** + shallow position tower (RecSys 2019) | Still the backbone, now with **SID features**; LRM ranking experiments ongoing | Generalization to new videos |
| Negative feedback | Mostly positives | **"Not-to-recommend" loss** on dislikes and dismissals (RecSys 2023) | The feed actually reacts when a user pushes back |
| Long-term objectives | Watch time + clicks | **Satisfaction surveys → "valued watch time"**, long-term **surrogate rewards** (KDD 2022), **exploration value** (WSDM 2024), fresh-content multi-funnel (KDD 2023) | Optimizes viewer satisfaction and corpus health, not just the next click |

**Reported impact:** PLUM in the Shorts candidate pool gave about **+4.96% panel CTR** in live A/B tests, and about +0.76% for long-form. These figures come from a secondary write-up of the paper. The speaker in the 2025 talk called the LRM "the biggest improvement to recommendation quality … in the last few years".

---

## 3. Requirements

### Functional
| # | Requirement |
|---|---|
| F1 | Personalized feeds for **Home**, **Watch Next** (seeded by the current video), **Shorts** (sequential swipe feed), search personalization, subscriptions and Music |
| F2 | Use explicit and implicit signals: watches, % watched, likes and dislikes, shares, comments, subscribes, "Not interested", surveys |
| F3 | **New uploads** become recommendable within hours (cold start) |
| F4 | Respect user controls: pause or delete history, "Don't recommend channel", "Not interested" |
| F5 | Enforce policy: removed, age-restricted and geo-blocked videos; borderline content not proactively recommended; authoritative sources boosted for news |
| F6 | Logged-out and new users get sensible recommendations |
| F7 | Leave slots for ads (handled by a separate Ads system) |

### Non-functional
| Property | Target (illustrative) |
|---|---|
| Latency | ~150 ms p99 server-side for a feed request |
| Throughput | Hundreds of thousands of QPS globally at peak |
| Freshness | User actions reflected within **seconds** (session features); new videos within **hours** |
| Availability | 99.99%; degrade gracefully to cached or popular recs |
| Cost | TPU-heavy serving, so funnel design, batching and caching are mandatory |
| Responsibility | Measurable reduction in borderline exposure; teen protections; no clickbait optimization |
| Experimentation | Every change goes through A/B tests with guardrails and long-term holdbacks |

---

## 4. Scale & back-of-envelope

*Public anchors: YouTube reports 2B+ logged-in monthly users, and the frequently cited figure is 500+ hours uploaded per minute. Everything else here is an **assumption** for interview math.*

| Quantity | Estimate | Reasoning / implication |
|---|---|---|
| Daily active users | ~1B+ | Assumption |
| Recommendation requests | ~20 per user per day → **~20B/day** | Home opens, Watch Next, Shorts pages |
| Average QPS | 20B / 86,400 ≈ **230k QPS**; peak ~2–3× ≈ **500k–700k QPS** | Needs a multi-region, horizontally scaled serving layer |
| Corpus | ~10B+ videos (assumption); a few hundred million "active" | Exhaustive scoring is impossible, hence retrieval + ANN |
| Items scored by heavy ranker | 500 × 500k QPS ≈ **250M item-scorings per second** | Explains the pre-ranker, batching and TPUs |
| New uploads | 500 h/min × 60 × 24 ≈ **720k hours/day** | Continuous embedding + SID tokenization pipeline |
| Impression logs | 20B requests × ~30 items ≈ **600B impressions/day**; at ~200 B each ≈ **~120 TB/day** raw | Streaming pipeline + warehouse + sampling for training |
| Watch history store | 1B users × ~1,000 recent events × ~50 B ≈ **~50 TB** | Wide-column store (Bigtable) keyed by user |
| LRM batch table | ~20M seed videos × ~100 recs × ~16 B ≈ **~32 GB/day** | Fits easily in Bigtable; served as a lookup |

**Takeaway:** compute per request is the binding constraint, so **cheap models score many items and expensive models score few**. The LLM runs **offline** where possible.

---

## 5. What "good" means: optimizing for the viewer

This is the core product question, and interviewers probe it heavily.

1. **Clicks alone → clickbait.** CTR rewards misleading thumbnails. YouTube moved to **watch time** around 2012.
2. **Watch time alone → binge-worthy but not valuable.** So YouTube added **satisfaction**:
   - **In-app surveys:** a sampled set of viewers rate a watched video 1–5★. YouTube describes watch time from videos rated 4–5★ as **"valued watch time"**.
   - Only a small sample is surveyed, so a **satisfaction model** predicts survey response for *every* watch. That prediction becomes a label and ranking feature everywhere.
   - **Explicit negatives:** dislikes, "Not interested", "Don't recommend channel", fast skips. These train a **not-to-recommend** objective and act as negative terms in the value model.
3. **Responsibility layer:**
   - **Authoritative** sources are boosted for news, science and medical topics, based on human-rater evaluations of expertise and reputation.
   - **Borderline** content (close to violating policy) is **not proactively recommended** unless the user subscribes to the channel.
4. **Long-term over short-term:**
   - **Surrogate metrics:** short-term signals that predict long-term retention and satisfaction, used as RL rewards.
   - **Exploration:** fresh and diverse content grows the creator corpus. That has long-term value even if short-term CTR dips.
5. **User control:** history pause and delete, topic chips, "Not interested". The **responsiveness** of the feed to these is measured explicitly.

**Interview line:** *"I'd optimize a weighted value function of predicted outcomes. The weights are tuned by A/B tests on long-term metrics (retention, satisfaction surveys), with guardrails on negative feedback and borderline exposure, not on CTR."*

---

## 6. Offline components

For each: **What → How → Why → Benefit → Trade-offs → Interview angle.**

### 6.1 Data & logging
- **What:**
  - **Engagement events:** impressions with **position**, clicks, watch time, % watched, Shorts swipes and skips, likes, shares, comments, subscribes.
  - **Negative feedback** and **surveys.**
  - **Uploads:** frames, audio, title, description, ASR transcript.
  - **Rater labels:** authoritative, borderline.
  - **Context:** surface, device, locale, time.
- **How:** clients batch events → **Pub/Sub** (Google internal: event bus) → **Dataflow** streaming (internal: Flume / MillWheel) → **BigQuery** (internal: Dremel / **Procella**, YouTube's analytics engine) and **Cloud Storage** (internal: Colossus).
- **Why:** each recommendation is an experiment, and logs are its results. **Logging the position and surface** is essential for de-biasing later.
- **Benefit:** a single source of truth for training, analytics and experiments.
- **Trade-offs:** volume (~100+ TB/day), so training sets are **sampled** (e.g. downsampled negatives with importance weights). Privacy requires retention limits and honoring history deletion.
- **Interview angle:** *"What do you log?"* → the impression **with the served model version, position and scores**, so you can de-bias, run counterfactual evaluation and debug.

### 6.2 Features & labels
- **What:**
  - Streaming session features.
  - User history as a **sequence of Semantic IDs**.
  - Label joins (impression ↔ watch ↔ survey).
  - Satisfaction-model labels.
  - Bias handling.
  - A **feature store** shared by training and serving.
- **How:**
  - Dataflow jobs compute features. Online values go to **Bigtable** / **Vertex AI Feature Store**; offline snapshots go to BigQuery.
  - Labels wait for **delayed outcomes** (watch completion, survey response) before examples are emitted.
  - **Point-in-time joins** ensure training features equal what serving saw.
- **Why:** train/serve skew and label leakage are the most common silent recsys bugs.
- **Benefit:** consistent features; the feed reacts to in-session behavior within seconds.
- **Trade-offs:** delayed labels slow down feedback; streaming infrastructure adds operational cost.
- **Interview angle:** *"How do you handle position bias?"* →
  - Log the position.
  - Add a **shallow position tower** (inputs: position, device) whose output is added to the main logit **only during training**, then dropped at serving. This comes from the 2019 MMoE paper.
  - Alternatives: inverse propensity weighting, randomization buckets.

### 6.3 Content understanding & Semantic IDs
- **What:** a multimodal encoder turns each video into an embedding, and an **RQ-VAE** quantizes it into a short sequence of discrete codes, the **Semantic ID**. For example, `A228 B204 C196 D413`, where the first code is a coarse topic and later codes are more specific.
- **How:**
  - **Residual quantization:** level 1 picks the nearest codebook vector; the residual goes to level 2; and so on.
  - **SID-v2** (as reported for PLUM) uses multi-resolution codebooks (e.g. 2048 → 1024 …), fuses multiple modalities, and adds a **co-watch contrastive loss** so videos watched together get similar prefixes.
  - Every new upload is tokenized continuously. The tokenizer itself is retrained rarely, because IDs must stay **stable** for downstream models.
- **Why:**
  - Hashed IDs are arbitrary: a brand-new video has an untrained embedding.
  - SIDs give new and rare videos **shared parameters** with similar content (better generalization, shown in *Better Generalization with Semantic IDs*, 2023).
  - SIDs are also a **vocabulary an LLM can generate**.
- **Benefit:** better cold start and long tail; compact vocabulary (a few thousand codes per level instead of billions of IDs); enables generative retrieval.
- **Trade-offs:**
  - Collisions (different videos sharing a SID) need a disambiguation token or a lookup.
  - Quality depends on the content encoder.
  - Changing the tokenizer is a costly migration.
- **Policy classifiers** run here too (borderline, authoritative, age, spam). Their scores become filters and features.
- **Interview angle:** *"How do you recommend a video uploaded 10 minutes ago?"* → content-based Semantic IDs and embeddings (no interactions needed) + a fresh-content retrieval funnel + exploration traffic to gather signal quickly.

### 6.4 Retrieval models

**(a) LRM / PLUM: Gemini-based generative retrieval**
- **Pipeline:**
  1. Start from a **Gemini checkpoint**. Smaller Flash-class and **MoE** variants are used instead of the largest models, for cost.
  2. **CPT stage 1 (text ↔ SID):** synthetic pairs such as "SID → title / channel / topics" and the reverse, which make the model **bilingual** across English and SIDs.
  3. **CPT stage 2 (behavior):** masked prediction over users' watch histories expressed as SID sequences, which teaches co-watch structure.
  4. **Fine-tune per task or surface:**
     - The prompt contains user context (region, age band, device, surface), the context video (title, channel, SID) and recent watch history (SIDs + titles + % watched; reportedly ~100 items).
     - The model **generates next-video SIDs** via beam search.
- **Cadence:** CPT refreshes on the order of **hours to days**, unlike months for general LLMs, so the model knows new videos.
- **Why:** the LLM brings world knowledge and semantic reasoning. The talk's example: after a men's 400 m race it suggested women's sprint events, which collaborative filtering missed. It is strongest when interaction data is sparse.
- **Cost control:**
  - Smaller models.
  - An **offline batch table**: un-personalized "seed video → recs" for the top ~20M videos daily, served as a lookup.
  - Reported overall serving-cost reduction of **>95%**.
- **Trade-offs:**
  - Expensive TPU decode.
  - Over-training on SID tasks reportedly erodes English ability (MoE is being explored to address this).
  - Generated SIDs must map to real, policy-allowed videos.
  - Less controllable than ANN.

**(b) Two-tower retrieval (still a workhorse)**
- **Architecture:** a user tower (history, context) and a video tower (SID / content / ID features), producing embeddings that are compared by dot product.
- **Training:**
  - **In-batch softmax with logQ correction** (*sampling-bias-corrected* two-tower, 2019): in-batch negatives over-represent popular items, so their logits are corrected by the log of their estimated sampling frequency, tracked in streaming.
  - **Mixed negative sampling** (in-batch + uniform corpus negatives) improves recall on less popular items.
- **Serving:** precompute video embeddings, build a **ScaNN** ANN index (Vertex AI Vector Search), and compute the user embedding per request.
- **Why:** cheap, controllable, millisecond-scale; complements the LLM.

**(c) Not-to-recommend loss**
- Add a loss that **lowers the probability** of items with negative feedback (dislike, dismiss).
- YouTube measured **responsiveness**: does the feed change after a "Not interested"? (RecSys 2023).

**Interview angle:** *"Why multiple retrieval sources?"* → each has different recall properties: personalized (two-tower, LRM), social (subscriptions), fresh, popular/trending, co-watch. A union is more robust, and the ranker arbitrates.

### 6.5 Ranking & value models
- **Multitask MMoE ranker** (*Recommending What Video to Watch Next*, RecSys 2019):
  - **Experts and gates:** shared expert MLPs, with a **per-task gate** (softmax over experts) for each task. Tasks fall into **engagement** (click, watch time) and **satisfaction** (like, survey score, dismiss) groups.
  - **Why MMoE:** a shared-bottom network suffers when tasks conflict, and gates let each task choose experts.
  - **Shallow position tower:** absorbs selection bias during training and is dropped at serving.
- **Feature crosses:** DCN-V2-style cross layers on top of embeddings and dense features (Google's standard for large-scale ranking).
- **Semantic-ID features:** replace or augment hashed video IDs.
- **Value model:**
  - Formula: `score = Σ wᵢ · f(pᵢ)`. Positive terms are valued watch time and predicted satisfaction; negative terms are dislike and dismiss; there is a multiplicative **authoritative boost** and a **borderline demotion**.
  - Weights are tuned by **A/B tests on long-term metrics**.
- **RL & exploration:**
  - **Off-policy REINFORCE with top-K correction** (2019): treats recommendation as a policy and corrects for logged-policy bias.
  - **Surrogate rewards** for long-term experience (KDD 2022).
  - **Neural-linear bandit exploration** to measure and capture the long-term value of exploration (WSDM 2024).
- **Infra:** **TPU pods** (v5p / Trillium), TensorFlow Recommenders / JAX, **Vertex AI Training** (internal: TFX on Borg).
- **Trade-offs:** many heads mean complex weight tuning; RL is hard to evaluate offline; exploration costs short-term metrics.
- **Interview angle:** *"Watch time as a regression target?"* → YouTube's 2016 approach: **weighted logistic regression**, with positives weighted by watch time, so the learned odds approximate expected watch time.

### 6.6 Evaluation & release
- **Offline:**
  - Retrieval **recall@K**.
  - Ranker AUC, **normalized entropy**, **calibration** (calibration matters because predictions are combined in the value model).
  - Predicted satisfaction.
  - **Off-policy / counterfactual evaluation** on logged data.
  - **Responsiveness simulations** for negative feedback.
- **Responsibility checks:** borderline exposure, authoritative share on news queries, teen guardrails.
- **Online:** layered **A/B tests** with guardrails (latency, dislikes, survey satisfaction) and **long-term holdbacks** (a small group kept on the old system for weeks, to catch novelty effects and long-term drift).
- **Release artifacts:** model → **Vertex AI Model Registry**; ANN index rebuild → **Vector Search**; LRM batch table → **Bigtable**; staged canary rollout with auto-rollback.
- **Interview angle:** *"Offline metrics went up but online went down. Why?"* → train/serve skew, calibration drift, feedback-loop bias (offline data comes from the old policy), metric mismatch (AUC ≠ satisfaction), novelty effects.

### 6.7 Continuous training & feedback
- The ranker trains **continuously** on fresh logs, pushing new weights every few hours (assumption). LRM CPT runs on an hours-to-days cadence.
- The **fresh-content multi-funnel** (KDD 2023) gives new uploads dedicated retrieval paths and exploration traffic.
- **Feedback-loop risk:** the model trains on data it influenced. Mitigations: exploration, position de-biasing, randomized buckets, off-policy correction.

---

## 7. Online components (serving funnel)

### 7.1 Surfaces & edge
- **Surfaces:** Home (feed on open), Watch Next (seeded by the current video), Shorts (sequential, swipe signals), Search (relevance + personalization), Subscriptions, Music. Each has its own objectives and weights but **shares the platform**.
- **Edge:** **Cloud DNS** (anycast) → **global HTTPS load balancer** (Google Front End) with **Cloud Armor** (WAF, DDoS) → API layer (auth, quotas) → recs service over gRPC. Thumbnails and video come from **Cloud CDN / Google Global Cache** (caches inside ISPs).

### 7.2 Request context (~10–15 ms)
- **Fetch:** user features and recent watch history as SIDs from **Bigtable**; subscriptions and profile from **Spanner**; hot items from **Memorystore**; live session features (last swipes and skips) written by streaming Dataflow seconds ago.
- **Why:** everything downstream depends on this context. **Batch-get** and caching keep it in budget.

### 7.3 Candidate generation (~30–40 ms, ~10k candidates)
All six sources run **in parallel**:

| Source | How | Strength |
|---|---|---|
| **Generative (LRM)** | Gemini-based model beam-decodes SIDs → video IDs on TPU | Semantic, cold-start, hard cases |
| **Two-tower ANN** | User embedding → **ScaNN** top-K (Vertex AI Vector Search) | Fast, personalized, controllable |
| **LRM batch table** | Seed video → precomputed rec list (Bigtable lookup) | LLM quality at lookup cost (Watch Next) |
| **Subscriptions** | New uploads from subscribed channels | Explicit intent |
| **Fresh & explore** | New-upload funnel + bandit exploration slots | Corpus health, cold start |
| **Co-watch & trending** | Co-visitation graph, local / trending lists | Popular, timely, cheap |

The orchestrator merges and dedupes results, and applies a **timeout per source**: a slow source is skipped, not waited for.

### 7.4 Filters (~5 ms, ~10k → ~2k)
- Dedupe across sources and remove recently watched videos.
- **Policy service:** removed, age-gated, geo / copyright blocks.
- User controls ("Not interested" channels).
- **Borderline:** no proactive recommendation unless subscribed.
- Quality thresholds (spam, clickbait).
- **Why filter before ranking:** don't spend TPU on items that can never be shown.

### 7.5 Pre-ranker (~10 ms, ~2k → ~500)
- A light model (dot-product or small MLP), often **distilled from the heavy ranker**, scores ~2k items cheaply.
- **Why:** the heavy ranker can't score 2k items × 500k QPS within budget. This is the classic cascade.

### 7.6 Heavy ranker: MMoE (~40 ms p99, ~500 items)
- **Inputs:** user × video × context features, SID features, attention over watch history, policy scores.
- **Outputs (heads):** P(click), E[watch time], P(like), P(dislike), P(share), P(survey ≥ 4★), P(dismiss).
- **Serving:** one **batched TPU call** for all ~500 items, with model servers doing dynamic batching across requests.
- **Calibration** matters because the outputs are combined downstream.

### 7.7 Value model (~2 ms)
- `score = Σ wᵢ · pᵢ` (with transforms): **+** valued watch time, **+** predicted satisfaction, **−** dislike / dismiss, **×** authoritative boost, **×** borderline demotion.
- **Surface-specific weights:** Shorts weights completion and skip signals differently from long-form Home.
- **Why separate from the ranker:** the product team can retune the objective via A/B tests without retraining models.

### 7.8 Re-rank & page assembly (~5 ms)
- **Diversity:** limit repeats of a topic or channel; mix formats (a Shorts shelf among long-form).
- **Freshness boost** and **reserved exploration slots.**
- Ad slots are reserved and filled by the Ads system.
- Output: ~20–40 items.
- **Why:** a page of individually best items can be collectively bad (ten videos from one channel).

### 7.9 Response & logging
- Return ranked IDs + metadata; the client renders the feed; thumbnails come from the CDN.
- **Impression logging:** every shown item with position, scores and model version → **Pub/Sub** (async, off the critical path).
- **Feedback:** watch / skip / like / survey → Dataflow → **Bigtable** in seconds (session features) and **BigQuery** (training).

### 7.10 Latency budget & fallbacks
| Stage | Budget (illustrative) |
|---|---|
| Features | 15 ms |
| Retrieval | 40 ms |
| Filters | 5 ms |
| Pre-rank | 10 ms |
| Rank | 40 ms |
| Value + re-rank | 10 ms |
| Network / slack | 30 ms |
| **Total** | **~150 ms p99** |

| Failure | Fallback |
|---|---|
| Ranker timeout | Serve the pre-ranker order |
| LRM unavailable | ANN + LRM batch table only |
| Feature store miss | Cached popular / trending |
| Logged-out user | Context-only (seed video, locale) + popular |
| Region failure | Global LB shifts traffic; another region serves (active-active) |

---

## 8. Deployment architecture (cloud services)

YouTube runs on Google-internal infrastructure. For a design you could build, map it to **GCP managed services**. Internal equivalents are shown for interview credibility, and AWS equivalents follow below.

### 8.1 Layers (matching `deployment.svg`)

**① Edge & clients**
- Cloud DNS → **Global external HTTPS LB** (GFE) → **Cloud Armor** → API layer (OAuth / IAM, quotas) → gRPC to the recs orchestrator.
- **Cloud CDN / Google Global Cache** serves thumbnails and video bytes, off the recs path entirely.

**② Online serving (GKE, multi-region, internal: Borg)**
- **Stateless microservices** on GKE with **Horizontal Pod Autoscaling** on QPS and latency:
  - Orchestrator: fan-out, budget, fallbacks.
  - Candidate services: one per source.
  - Feature service.
  - Ranking service.
  - Re-rank & assembly.
  - Impression logger: async, writes to Pub/Sub.
- **Model serving on TPU:**
  - GKE **TPU node pools** (or Vertex AI endpoints) running the LRM (autoregressive SID decoding with beam search) and the ranker (batched inference).
  - Model servers do **dynamic batching**, keep warm replicas, and roll out canaries by model version.
- **Vertex AI Vector Search** (ScaNN): sharded ANN, with **streaming upserts** so new uploads are retrievable within minutes.
- **Data stores:**
  - **Bigtable:** watch history, features, LRM batch tables. Wide-column, single-digit-ms reads at huge QPS.
  - **Spanner:** users, subscriptions, video metadata. Globally consistent.
  - **Memorystore (Redis):** hot caches.
  - **Vertex AI Feature Store:** curated online features.
  - **Cloud Storage:** artifacts, index snapshots.
  - **Policy service:** video status.

**③ Streaming & content pipeline**
- Client events → **Pub/Sub** (durable, at-least-once) → **Dataflow streaming** (exactly-once sessionization, joins and aggregates; internal: Flume / MillWheel) → **Bigtable** (features in seconds) and **BigQuery** (log warehouse; internal: Dremel / Procella).
- **Upload pipeline:** GCS → Transcoder → content-embedding + **Semantic-ID** jobs on TPU → Vector Search upsert + Bigtable.

**④ Training & batch**
- **Vertex AI Pipelines** (TFX / Kubeflow) orchestrates data → train → eval → push.
- Training data is exported from BigQuery to TFRecord / ArrayRecord on GCS, with point-in-time features.
- **TPU pods** (v5p / Trillium slices; JAX / TF; internal: Pathways) handle LRM CPT and fine-tuning, plus continuous ranker training.
- **Model Registry** holds versions, eval reports and approval gates.
- **Batch prediction** produces the LRM seed → recs table daily into Bigtable.
- **CI/CD:** Cloud Build + Artifact Registry (Docker images) + Cloud Deploy (canary).

**⑤ Ops, experiments & governance**
- **Cloud Monitoring** (internal: Monarch) and **Cloud Trace** (internal: Dapper).
- **A/B platform:** layered experiments, guardrails, long-term holdbacks.
- **SLOs** with autoscaling and load shedding.
- **Security:** IAM, VPC Service Controls, CMEK.
- **Resilience:** multi-region active-active, degrading to cached recs.

### 8.2 Why these choices
| Choice | Why |
|---|---|
| **Bigtable** for history and features | Key-value / wide-column access by user ID, massive write rate from streaming, low-latency reads; no joins needed |
| **Spanner** for subscriptions and metadata | Needs strong consistency (a subscribe must show up immediately) and global replication |
| **Pub/Sub + Dataflow** | Decouples clients from consumers; replayable; exactly-once aggregation for features |
| **TPU** for LRM and ranker | Large batched matrix math; the same hardware family for training and serving; high perf per dollar |
| **ANN (ScaNN)** | Sub-linear top-K over hundreds of millions of embeddings |
| **Batch LRM table** | Moves the most expensive model offline; serving becomes an O(1) lookup |
| **Stateless microservices on GKE** | Independent scaling per stage; fast rollouts; failure isolation |

### 8.3 AWS equivalents
| GCP (internal) | AWS |
|---|---|
| Cloud DNS | Route 53 |
| Global HTTPS LB (GFE) | ALB + Global Accelerator |
| Cloud Armor | AWS WAF + Shield |
| Cloud CDN / GGC | CloudFront |
| GKE (Borg) | EKS |
| TPU v5p / Trillium | Trainium (training) / Inferentia or GPU (P5/G6) instances (serving) |
| Vertex AI Training / Pipelines | SageMaker Training / SageMaker Pipelines (or MWAA) |
| Vertex AI Model Registry | SageMaker Model Registry |
| Vertex AI Vector Search (ScaNN) | OpenSearch Service k-NN (or a self-hosted FAISS / ScaNN on EKS) |
| Bigtable | DynamoDB (or Keyspaces) |
| Spanner | Aurora DSQL / DynamoDB global tables |
| Memorystore | ElastiCache (Redis / Valkey) |
| Vertex AI Feature Store | SageMaker Feature Store |
| Pub/Sub | Kinesis Data Streams / MSK (Kafka) |
| Dataflow (Flume / MillWheel) | Managed Service for Apache Flink / EMR |
| BigQuery (Dremel / Procella) | Redshift / Athena |
| Cloud Storage (Colossus) | S3 |
| Cloud Build / Artifact Registry / Cloud Deploy | CodeBuild / ECR / CodePipeline |
| Cloud Monitoring / Trace (Monarch / Dapper) | CloudWatch / X-Ray |

---

## 9. Request walkthrough (1–9)

Example: **a user opens the app (Home feed)**.

| Step | What happens |
|---|---|
| **1** | Client → DNS → global LB → Cloud Armor → API layer → **recs orchestrator** (nearest region) |
| **2** | Orchestrator batch-gets **request context**: last ~100 watches as SIDs, subscriptions, session swipes, device and locale |
| **3** | **Six candidate sources in parallel** (LRM decode, two-tower ANN, LRM batch table, subscriptions, fresh/explore, co-watch/trending) → ~10k merged |
| **4** | **Filters** (dedupe, watched, policy, borderline, user controls) → ~2k |
| **5** | **Pre-ranker** → ~500 |
| **6** | **MMoE ranker** on TPU predicts click, watch time, like, dislike, share, survey, dismiss for all 500 in one batch |
| **7** | **Value model** combines the predictions (valued watch time + satisfaction − negatives, authoritative boost, borderline demotion) |
| **8** | **Re-rank:** diversity, Shorts shelf, fresh boost, exploration slots, ad slots → ~25 shown |
| **9** | Response to client; thumbnails via CDN; **impressions logged** → Pub/Sub; the user's next actions update session features within seconds and become training data |

---

## 10. Key design decisions & trade-offs

| Decision | Chosen | Alternative | Why | Cost |
|---|---|---|---|---|
| Funnel vs single model | **Multi-stage cascade** | Score everything with one model | Compute: billions × 500k QPS is impossible | Errors compound; early stages limit recall |
| Item representation | **Semantic IDs** (+ IDs) | Random hashed IDs | Generalization, cold start, LLM-generatable | Collisions, tokenizer migrations |
| Retrieval | **LLM generative + two-tower ANN + heuristics** | ANN only | LLM adds semantics and world knowledge; ANN is cheap and controllable | TPU decode cost; complexity |
| LLM serving | **Small / MoE models + offline batch table** | Online large-LLM per request | >95% cost reduction (reported); latency | Less personalization in the batch path |
| Ranking | **Multitask MMoE** | Separate models per task, or shared-bottom | Shared learning + task-specific gates; one serving call | Weight tuning across many heads |
| Objective | **Value model on valued watch time + satisfaction** | CTR or raw watch time | Avoids clickbait and binge traps; aligns with long-term retention | Hard to measure; needs surveys |
| Bias | **Position tower + logQ + exploration** | Ignore | Prevents rich-get-richer feedback loops | Short-term metric cost of exploration |
| Freshness | **Streaming features + continuous training** | Daily batch | Session-level responsiveness; new videos | Streaming ops complexity |
| Store for history | **Bigtable** | Relational DB | Write-heavy, key-based, petabyte scale | No ad-hoc joins (use BigQuery for that) |
| Policy | **Filter + demote in value model** | Model-only | Hard guarantees for removed content; soft control for borderline | Rules need maintenance |

---

## 11. Failure modes & mitigations

| Failure | Cause | Mitigation |
|---|---|---|
| Clickbait wins | Over-weighting CTR | Valued watch time, survey-based satisfaction, dislike / dismiss penalties |
| Filter bubble / repetitiveness | Exploitation-only feedback loop | Diversity in re-rank, exploration slots, topic chips, multiple retrieval sources |
| Popularity bias | In-batch negatives, position bias | logQ correction, mixed negative sampling, position tower, fresh-content funnel |
| Cold-start blind spots | No interactions for new videos / users | Semantic IDs, content embeddings, LRM, exploration, onboarding |
| Feed ignores negative feedback | Positive-only training | Not-to-recommend loss, responsiveness metric |
| Harmful / borderline amplification | Engagement optimization | Borderline demotion, authoritative boost, rater programs, policy filters |
| Train/serve skew | Different feature code paths | Feature store, point-in-time joins, logging served features |
| Latency spikes | Slow source or TPU queueing | Per-source timeouts, fallbacks, dynamic batching, autoscaling, load shedding |
| LRM cost blow-up | LLM decode per request | Batch table for head videos, smaller / MoE models, caching |
| Stale index | New uploads not in ANN | Streaming upserts, fresh funnel |
| Bad model push | Regression in a new version | Canary + guardrails + auto-rollback, long-term holdbacks |
| Region outage | Infra failure | Multi-region active-active, global LB failover, cached recs |
| Survey bias | Who answers surveys | Satisfaction model with debiasing, sampling design |

---

## 12. Metrics & experimentation

**North-star and guardrails (online):**
- **Engagement:** watch time, *valued* watch time, DAU / retention (day-7, day-28), sessions per user.
- **Satisfaction:** survey scores, like/dislike ratio, "Not interested" rate, responsiveness to feedback.
- **Responsibility:** borderline exposure share, authoritative share on news queries.
- **Ecosystem:** creator diversity, fresh-upload exposure, number of creators reaching first views (corpus growth).
- **System:** p50 / p99 latency, error rate, TPU utilization, cost per 1k requests.

**Offline:**
- Retrieval: recall@K, coverage.
- Ranker: AUC, normalized entropy (log loss vs baseline), calibration (predicted / observed).
- Counterfactual / off-policy estimates.
- Slices: new users, new videos, regions, languages.

**Experiment design:**
- Layered A/B tests (per-user hashing); guardrail metrics with automatic stops.
- **Long-term holdbacks** for weeks, to measure retention and novelty effects.
- **Interleaving** for faster ranking comparisons.
- Watch for **network effects:** creators react to algorithm changes.

---

## 13. How it evolves

- **Generative recommendation end to end:** LLM-based ranking on top of LRM retrieval (experiments reported), possibly unifying retrieval and ranking.
- **Larger, sparser models:** MoE scaling laws for recommendation (PLUM reports compute-efficient scaling).
- **Richer content understanding:** better multimodal encoders → better Semantic IDs.
- **Conversational / intent-aware feeds:** natural-language steering of recommendations.
- **Better long-term optimization:** RL with learned surrogates; user-wellbeing objectives.

---

## 14. Likely interview questions

1. **Design YouTube recommendations end to end.**
   Funnel + value model + continuous training (sections 7, 9); state scale assumptions first.
2. **Why two (or more) stages?**
   Compute: retrieval is cheap and recall-oriented; ranking is expensive and precision-oriented. Quantify with QPS × candidates.
3. **How does two-tower retrieval handle popularity bias?**
   In-batch softmax with **logQ correction** using streaming frequency estimates; mixed negative sampling.
4. **What are Semantic IDs, and why use them?**
   RQ-VAE codes from content embeddings. Hierarchical, shared across similar videos, cold-start friendly, LLM-generatable. Trade-off: collisions and stability.
5. **How would you use an LLM in recommendations without blowing the budget?**
   Tokenize items (SIDs), CPT + fine-tune a small / MoE model, generative retrieval, precompute batch tables for head items, distill.
6. **What objective would you optimize?**
   A value function of multitask predictions emphasizing valued watch time and satisfaction, with penalties for negatives; tune by long-term A/B tests.
7. **How do you handle position bias?**
   Log position; shallow position tower used only in training; IPW; randomization.
8. **How do you recommend a brand-new video?**
   Content embeddings + SIDs, fresh-content funnel, exploration bandits, creator subscriptions.
9. **How do you avoid filter bubbles and harmful amplification?**
   Diversity re-ranking, exploration, borderline demotion, authoritative boost, user controls, responsiveness to negative feedback.
10. **Offline AUC up, online watch time down. Why?**
    Skew, calibration, metric mismatch, feedback-loop data, novelty; check slices and holdbacks.
11. **How do you serve at 500k QPS within 150 ms?**
    Parallel retrieval with timeouts, ANN, pre-ranker, batched TPU ranking, caching, regional deployment, fallbacks.
12. **Where does each piece run in the cloud?**
    Section 8: Bigtable / Spanner / Memorystore, Pub/Sub → Dataflow → BigQuery, TPU pools on GKE, Vector Search, Vertex AI Pipelines; AWS mapping.

---

## 15. Facts vs assumptions

**Public (papers, official pages, talks):**
- Two-stage DNN design (2016).
- MMoE multitask ranking with a shallow position tower (2019).
- Sampling-bias-corrected two-tower (2019) and off-policy REINFORCE (2019).
- Semantic IDs for ranking (2023) and the PLUM / LRM Gemini-based generative retrieval with SIDs, CPT and fine-tuning, launched on YouTube (2025).
- Not-to-recommend loss (2023), long-term surrogates (2022), exploration value (2024), fresh-content multi-funnel (2023).
- Satisfaction surveys, authoritative boost and borderline policy (YouTube's official pages and blog).

**Reported by secondary write-ups of the paper or talk:**
- +4.96% Shorts panel CTR and +0.76% long-form.
- SID-v2 codebook sizes; >95% cost reduction.
- Batch table of the top ~20M videos daily.
- ~100-item watch history in prompts.
- CPT cadence of hours to days.

**Assumptions (for interview math and design):**
- All QPS, latency budgets, stage counts and storage sizes.
- Exact current production model mix and weights.
- GCP managed-service mapping (YouTube uses internal infrastructure).
- Retraining cadences beyond what is stated.

---

## 16. References

**YouTube / Google recommendation papers**
- Covington et al., *Deep Neural Networks for YouTube Recommendations* (RecSys 2016) — https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/
- Zhao et al., *Recommending What Video to Watch Next: A Multitask Ranking System* (RecSys 2019) — https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/
- Ma et al., *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts* (KDD 2018) — https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/
- Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* (RecSys 2019) — https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/
- Yang et al., *Mixed Negative Sampling for Learning Two-tower Neural Networks* — https://research.google/pubs/mixed-negative-sampling-for-learning-two-tower-neural-networks-in-recommendations/
- Chen et al., *Top-K Off-Policy Correction for a REINFORCE Recommender System* (WSDM 2019) — https://arxiv.org/abs/1812.02353
- Wang et al., *DCN V2: Improved Deep & Cross Network* (WWW 2021) — https://arxiv.org/abs/2008.13535
- Singh et al., *Better Generalization with Semantic IDs: A Case Study in Ranking for Recommendations* (2023) — https://arxiv.org/abs/2306.08121
- Rajput et al., *Recommender Systems with Generative Retrieval (TIGER)* (NeurIPS 2023) — https://arxiv.org/abs/2305.05065
- He et al., *PLUM: Adapting Pre-trained Language Models for Industrial-scale Generative Recommendations* (2025) — https://arxiv.org/abs/2510.07784
- Wang et al., *Learning from Negative User Feedback and Measuring Responsiveness for Sequential Recommenders* (RecSys 2023) — https://arxiv.org/abs/2308.12256
- *Surrogate for Long-Term User Experience in Recommender Systems* (KDD 2022) — https://research.google/pubs/surrogate-for-long-term-user-experience-in-recommender-systems/
- Su et al., *Long-Term Value of Exploration: Measurements, Findings and Algorithms* (WSDM 2024) — https://arxiv.org/abs/2305.07764
- Wang et al., *Fresh Content Needs More Attention: Multi-funnel Fresh Content Recommendation* (KDD 2023) — https://arxiv.org/abs/2306.01720
- Guo et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)* (ICML 2020) — https://arxiv.org/abs/1908.10396

**Talks & official pages**
- Devansh Tandon, *Teaching Gemini to Speak YouTube: Adapting LLMs for Video Recommendations to 2B+ DAU* (AI Engineer World's Fair 2025) — https://ai.engineer/talks/teaching-gemini-to-speak-youtube-adapting-llms-for-video-recommendations-to-2b-dau
- YouTube Blog, *On YouTube's recommendation system* — https://blog.youtube/inside-youtube/on-youtubes-recommendation-system/
- How YouTube Works: Recommendations — https://www.youtube.com/howyoutubeworks/product-features/recommendations/

**Google infrastructure papers**
- Borg — https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/
- Spanner — https://research.google/pubs/spanner-googles-globally-distributed-database-2/
- Procella (YouTube analytics) — https://research.google/pubs/procella-unifying-serving-and-analytical-data-at-youtube/
- Monarch — https://research.google/pubs/monarch-googles-planet-scale-in-memory-time-series-database/

**GCP docs**
- Vertex AI Vector Search — https://cloud.google.com/vertex-ai/docs/vector-search/overview
- Vertex AI Feature Store — https://cloud.google.com/vertex-ai/docs/featurestore/latest/overview
- Vertex AI Pipelines — https://cloud.google.com/vertex-ai/docs/pipelines/introduction
- Bigtable — https://cloud.google.com/bigtable/docs/overview
- Pub/Sub — https://cloud.google.com/pubsub/docs/overview
- Dataflow — https://cloud.google.com/dataflow/docs/overview
- Cloud TPU — https://cloud.google.com/tpu/docs/intro-to-tpu
- TPUs in GKE — https://cloud.google.com/kubernetes-engine/docs/concepts/tpus
