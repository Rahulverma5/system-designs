# YouTube Recommendations — ML System Design Interview Script

> **Prompt:** *"Design YouTube's home-feed recommendations."*
> **Round style: Google ML System Design.** The grade is on the end-to-end system: how logs become trained models, how a ~600k QPS funnel serves in ~150 ms, and how feedback reaches the next model in seconds (features) to hours (weights). Modeling depth ("Science depth" notes) is kept to what drives system decisions.
> For depth on any step, see [README.md](README.md) and the diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

---

## 0. Game plan

| Block | Min | What to land |
|---|---|---|
| Clarify + scale | 7 | Home feed only; ~230k avg / ~600k peak QPS; ~150 ms p99; billions of videos |
| Formulation + data | 8 | retrieval + multi-task ranking; "valued watch time" not CTR; position + selection bias |
| Architecture + model | 15 | multi-source retrieval (two-tower, generative SID retrieval) → pre-rank → MMoE → value model → re-rank |
| Evaluation | 7 | recall@K, AUC / NE, calibration → A/B + long-term holdbacks; satisfaction guardrails |
| Serving + monitoring | 8 | TPU batching, funnel cost, fallbacks, freshness, drift, continuous training |

**What the interviewer grades (Google ML SD):**
1. Scale numbers that **justify** the funnel (why a pre-ranker exists, why the LLM runs offline).
2. A clean diagram with **three loops**:
   - serving (request → features → retrieve → rank → response)
   - streaming features (event → feature store in seconds)
   - training (logs → continuous training → canary)
3. Data correctness: logging contract, point-in-time features, delayed labels.
4. Serving under latency: batching on TPU, per-source deadlines, fallbacks, multi-region.
5. Evaluation beyond AUC: calibration, holdbacks, responsiveness.
6. Monitoring and safe rollout.

Typical probes: *"How does a new upload get recommended within an hour?"* · *"The ranker's TPU pool is saturated. What degrades first?"* · *"A user clicks 'Not interested'. When does the feed change?"*

**Spoken opener (30 s):**
> "I'll design it as a funnel. Several retrieval sources pull ~10k candidates from billions: a two-tower model with ANN, a generative retriever over Semantic IDs, subscriptions, and fresh uploads. Filters and a cheap pre-ranker cut that to ~500. A multi-task MMoE ranker predicts click, watch time, like, dislike, share and survey satisfaction, and a value model combines them, optimizing *valued* watch time rather than clicks. A re-ranker adds diversity and freshness. Everything is logged and continuously retrains the models. Let me confirm the surface and the scale."

---

## 1. Clarify the problem

| Question | Assumed answer |
|---|---|
| Which surface? | Home feed. Watch Next (seeded by a video) and Shorts (sequential) are follow-ups with different objectives. |
| Logged in? | Mostly; logged-out falls back to context + popular. |
| Objective? | Long-term user satisfaction ≈ valued watch time + retention; **not** CTR. |
| Constraints? | ~150 ms p99; session actions reflected in seconds; new uploads recommendable in hours. |
| Policy? | Borderline content not proactively recommended; authoritative sources boosted on news. |
| Ads? | Separate system; leave slots. |

- **Input:** user id + context (device, time, surface). **Output:** ~20–40 ranked video IDs.
- **Out of scope:** search, ads, comments, creator analytics.

---

## 2. Estimate scale

$$QPS_{avg} = \frac{1\text{B DAU} \times 20\text{ req}}{86{,}400} \approx 230\text{k},\quad QPS_{peak} \approx 2\text{–}3\times \approx 600\text{k}$$

| Quantity | Math | Result → design implication |
|---|---|---|
| Corpus | billions of videos; hundreds of millions active | retrieval + ANN, never full scoring |
| Heavy-ranker load | 500 × 500k QPS | 250M scorings/s → pre-ranker, batching, TPUs |
| Uploads | 500 h/min × 1,440 | 720k h/day → continuous embedding + tokenization pipeline |
| Impressions | 20B req × 30 × 200 B | ~120 TB/day → streaming + sampled training data |
| Watch history | 1B × 1,000 events × 50 B | ~50 TB → wide-column store keyed by user (Bigtable) |
| Embeddings | 1B videos × 256 × 2 B | ~0.5 TB → sharded ANN (ScaNN) |
| Latency | features 15 · retrieval 40 · filter 5 · pre 10 · rank 40 · re-rank 10 · net 30 | ≈ 150 ms p99 |

---

## 3. Formulate the ML problem

| Stage | Task | Unit | Label | Loss | Offline metric |
|---|---|---|---|---|---|
| Retrieval (two-tower) | dense retrieval | (user, video) | watched (≥ X% or ≥ N s) | in-batch softmax + logQ | recall@K |
| Retrieval (generative) | next-token generation over Semantic IDs | user history → next SIDs | next watched video's SID | token CE | recall@K |
| Pre-ranker | distilled ranking | (user, video) | heavy-ranker scores | MSE / KL to teacher | rank correlation |
| Ranker (MMoE) | multi-task | (user, video, context) | click, watch time, like, dislike, share, survey | BCE + regression / weighted LR | AUC, NE, calibration |
| Value model | weighting | (user, video) | — | weights tuned by A/B | — |

- **Business metric:** valued watch time, DAU and retention (d7 / d28), survey satisfaction.
- **Guardrails:** dislike / "Not interested" rate, borderline exposure, creator diversity, latency.

**Science depth: picking the label.**
- CTR → clickbait.
- Watch time → long, binge-y content.
- So predict **satisfaction**. Surveys cover only a sample, so a satisfaction model imputes a survey score for every watch, and **valued watch time** = watch time weighted by predicted satisfaction.
- Expected watch time can be learned as **weighted logistic regression**: positives weighted by watch time, so the odds approximate $E[T]$ (Covington 2016).
- The value model is $V = \sum_i w_i \hat p_i$, with weights picked by long-term A/B tests rather than learned end to end, because the long-term target is too delayed to train on.

---

## 4. Data collection and labeling

- **Sources:** impressions with position and surface, clicks, watch time, % watched, likes / dislikes, shares, "Not interested", surveys, uploads (frames, audio, transcript), policy labels from raters.
- **Positives:** watches above a threshold; satisfaction-weighted. **Negatives:** impressed-not-clicked, fast skips, explicit dismissals (a "not-to-recommend" loss, RecSys 2023).
- **Human labels:** surveys (sampled, in-app) and quality raters (authoritativeness, borderline). **Implicit:** everything else.
- **Imbalance:** clicks ≪ impressions; sample negatives, keep weights.
- **Splits:** temporal; evaluate on the *next* day, because recency matters.
- **Leakage:** features computed after the impression (e.g. the video's later view count) are forbidden; use point-in-time snapshots.
- **Delayed labels:** watch time completes after the session, and surveys arrive later. Join with a wait window.

**Science depth: two biases.**
1. **Sampling bias in retrieval.** In-batch negatives oversample popular videos, so correct the logits:
   $s'(u,v) = s(u,v) - \log Q(v)$, where $Q(v)$ is the probability the video appears in a batch (streaming frequency estimate; Yi et al., RecSys 2019).
2. **Position / selection bias in ranking.** Add a **shallow position tower** whose output is added to the logit at training and dropped at serving (MMoE paper, RecSys 2019). It absorbs "clicked because it was on top". Exploration traffic gives less biased data.

**System depth:** the logging contract records shown items, positions, scores, model versions and served features. Session events reach the feature store via Pub/Sub → Dataflow in seconds.

---

## 5. Feature engineering and storage

| Group | Examples | Freshness | Where |
|---|---|---|---|
| User history | last ~100+ watches as video IDs / Semantic IDs, % watched, searches, subscriptions | seconds (streaming) | Bigtable |
| User profile | locale, age band, device, topic affinities | daily | Bigtable / feature store |
| Video content | multimodal embedding, Semantic IDs, topic, language, duration, upload age | at upload + daily | feature store |
| Video stats | CTR, avg % watched, like ratio, satisfaction score (smoothed) | minutes to hourly | Bigtable |
| User × video | channel affinity, topic match, seen-before | per request | computed online |
| Context | surface, time of day, device, network | per request | request |

- **Semantic IDs as features:** new and rare videos share embedding parameters with similar content, which helps cold start.
- **Point-in-time correctness:** training joins use features *as of* the impression timestamp.
- **Skew:** one feature definition offline and online (feature store), or log the served features.
- **Missing features:** new users get context + popular-in-locale; new videos rely on content embeddings / SIDs.

---

## 6. Model architecture and training

| Version | Model | Why | Cost |
|---|---|---|---|
| **Baseline** | popular-in-locale + co-watch (item-item) | strong, cheap, no ML training | no personalization depth |
| **v1** | two-tower retrieval + GBDT / DNN ranker on CTR | personalized; ANN-servable | CTR → clickbait |
| **v2** | MMoE multi-task ranker + value model + position tower | multiple objectives, bias handled | TPU serving |
| **v3** | + Semantic IDs + generative retrieval (Gemini-based LRM / PLUM) | cold start, long tail, world knowledge | LLM serving → batch tables + small MoE |
| **v4** | + RL / exploration (REINFORCE with off-policy correction, bandits) | long-term value, corpus growth | variance, careful evaluation |

**Science depth: losses and structure.**
- **Two-tower:** $\mathcal{L} = -\log \frac{e^{s'(u,v^+)}}{\sum_{v \in B} e^{s'(u,v)}}$ with logQ correction.
- **MMoE:** $y_k = h_k\left(\sum_i g_k(x)_i\, f_i(x)\right)$, with shared experts $f_i$ and per-task gates $g_k$. This avoids negative transfer between conflicting tasks (click vs satisfaction).
- **Generative retrieval:** RQ-VAE tokenizes the content embedding into a hierarchical Semantic ID (coarse → fine). The LLM is continued-pretrained on text↔SID and watch sequences, then fine-tuned to predict the next SIDs; beam search decodes them.
- **Off-policy REINFORCE:** importance weight $\frac{\pi_\theta(a|s)}{\beta(a|s)}$ (capped) to learn from logs collected by the old policy.

**Ablations to propose:** position tower on / off; SID features vs hashed IDs on new videos; each retrieval source's marginal recall; the value-model weights.

**Cost:** the pre-ranker exists because the heavy ranker can afford ~500 items per request. The LLM retriever is costly, so precompute **seed video → recs** for the top ~20M videos daily (batch table) and serve the long tail online.

---

## 7. End-to-end architecture

```
             ┌──────────────── OFFLINE ─────────────────────────────────────────────┐
 events ──►  Pub/Sub ─► Dataflow ─► Bigtable (features, seconds) + BigQuery (logs)  │
 uploads ─►  GCS ─► embed + Semantic-ID tokenizer (TPU) ─► ANN upsert              │
             │      label joins (watch, survey) ─► TFRecords ─► TPU training         │
             │      two-tower · LRM · pre-ranker · MMoE ─► eval ─► registry ─► canary│
             └────────────────────────────────────────────────────────┬───────────┘
                                                                      ▼ deploy
 user ─► GFE/LB ─► recs orchestrator ─► features (Bigtable/Redis)
         ─► retrieval: two-tower ANN · LRM / batch table · subs · fresh · trending (~10k)
         ─► filters (~2k) ─► pre-rank (~500) ─► MMoE (TPU, batched) ─► value model
         ─► re-rank (diversity, freshness, explore) ─► ~25 videos ─► response
                                                         └─► impression log ─► Pub/Sub (loop)
```

- **Streaming vs batch:** streaming for session features and new-upload indexing; batch for training sets, the LRM batch table, and tokenizer retraining (rare: IDs must stay stable).
- **Continuous training:** the ranker trains on fresh logs and pushes new weights every few hours.
- **Feedback:** impressions + outcomes → next training data; exploration slots grow the corpus.
- Full walk-through: [README §6–9](README.md#6-offline-components).

---

## 8. Evaluation and experimentation

| Layer | For this design |
|---|---|
| Data validation | schema, label-rate drift (watch rate per day), join coverage, survey sample health |
| Offline | recall@K per source; AUC + normalized entropy + calibration per head; counterfactual (off-policy) value |
| Slices | new users, new videos, regions / languages, Shorts vs long-form, kids / teen |
| Responsiveness | simulate "Not interested" → does the feed change? |
| Online A/B | valued watch time, DAU, survey satisfaction; per-user hashing; layered experiments |
| Long-term | **holdbacks for weeks** (novelty effects, retention, creator ecosystem) |

- **Feedback loop risk:** a model trained on its own exposures narrows the corpus. Use exploration traffic and off-policy evaluation.
- **Offline up, online flat?** Calibration drift, value weights mismatched, position bias in eval data, or retrieval is the bottleneck (the ranker can't rank what retrieval missed).

---

## 9. Production optimization and reliability

| Constraint | Technique here |
|---|---|
| Heavy-ranker cost | pre-ranker distilled from ranker; one batched TPU call; ~500 items cap |
| LLM retrieval cost | batch table for top seeds; small MoE / Flash-class model; serve the tail online |
| ANN latency | ScaNN with quantization; sharded; streaming upserts |
| Feature-store slowness | per-request deadline → cached / default features |
| Ranker timeout | fall back to pre-ranker order |
| Retrieval source down | other sources still fill the pool; batch table as backup |
| Regional outage | multi-region active-active; cached recs |
| Bad push | canary by model version; auto-rollback on guardrails |

- **Tail latency:** fan-out to six sources, so hedge slow calls and cap each source with its own deadline.
- **Capacity sketch:**
  - 250M heavy-ranker scorings/s at ~1 MFLOP each ≈ 250 TFLOP/s → tens of TPU chips per region at realistic utilization, ×3 regions, ×2 headroom.
  - Embedding lookups and feature fetch (~10–15 ms) are usually the real bottleneck → co-locate feature caches with the ranker.
- **Consistency:**
  - Watch history: eventually consistent, seconds.
  - Policy removals: must propagate fast. A removal goes to a filter service checked on every request, not the model.
  - Model versions: pinned per request, for clean logging.

---

## 10. Monitoring and iteration

- **System:** QPS, p99 per stage, TPU utilization, error and timeout rates, cache hit rate, feature freshness lag.
- **Data / model:** feature drift, prediction distribution, **calibration per head**, satisfaction-model drift vs fresh surveys, retrieval coverage of new uploads.
- **Product:** valued watch time, survey scores, dislike / "Not interested" rate, borderline exposure, creator diversity.
- **Retraining:** the ranker trains continuously (fresh data matters within hours). Retrain the tokenizer and LRM only when coverage or quality drops, because the IDs must stay stable.
- **Rollout:** shadow → canary → ramp, with long-term holdbacks. **Rollback criteria:** a guardrail breach (satisfaction down, dislikes up, p99 over budget).

---

## Drill follow-ups

| Probe | Short answer |
|---|---|
| (Sci) Why not optimize watch time directly? | It rewards long, low-value content; weight it by predicted satisfaction and add negative-feedback terms. |
| (Sci) Two-tower vs generative retrieval? | Two-tower is cheap and ANN-friendly; generative uses world knowledge and helps cold start. Run both and merge. |
| (Sci) How do you correct popularity bias in in-batch negatives? | logQ correction with streaming frequency estimates. |
| (Sci) Why MMoE over a shared-bottom model? | Per-task gates reduce negative transfer between conflicting objectives. |
| (Sys) New upload → recommendable in an hour? | Content embedding + Semantic ID at upload → ANN upsert; fresh-content retrieval source + exploration. |
| (Sys) User clicks "Not interested". When does the feed change? | Event → streaming features in seconds; the filter applies on the next request; the model learns it via the not-to-recommend loss. |
| (Sys) 600k QPS on TPUs? | Funnel to ~500 items, batch across requests, cache, multi-region pools, autoscale on queue depth. |
| (Both) How do you measure long-term effects? | Long-term holdbacks plus surrogate metrics that predict retention. |

**Final checklist:** Requirements → Scale → Objective → Data → Features → Model → Architecture → Evaluation → Serving → Monitoring.
