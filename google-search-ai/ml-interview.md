# Google Search + AI Overviews — ML System Design Interview Script

> **Prompt:** *"Design a web search engine that returns ranked results and an AI-generated answer."*
> **Round style: Google ML System Design.** Graded on the end-to-end system: indexing, a retrieval fan-out under latency, multi-stage ranking, a grounded LLM answer, evaluation, and safe rollout. Medium depth.
> For depth: [README.md](README.md) · diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

## 0. Game plan

| Block | Min | What to land |
|---|---|---|
| Clarify + scale | 7 | ~115k QPS; ~200 ms results; AI answer streamed; index of hundreds of billions of pages |
| Formulation + data | 8 | ranking as learning to rank; raters as ground truth; debiased clicks; AI answer = grounded generation |
| Architecture + model | 15 | crawl → index (lexical + semantic) → retrieve (shard fan-out) → filter → L1 → L2 → blend → AI answer |
| Evaluation | 7 | rater metrics, side-by-side, A/B, factuality / attribution evals |
| Serving + monitoring | 8 | tail latency, caching, triggering, fallbacks, freshness |

**Opener (30 s):**
> "Two systems: an offline pipeline that crawls and builds a lexical inverted index plus a semantic embedding index, and an online path that understands the query, fans out to all index shards, filters, ranks in two stages and blends the page. For some queries an LLM writes an answer grounded only on the top results, with citations, streamed after the results so it never blocks them. Ground truth comes from human raters, because clicks are biased."

## 1. Clarify
| Question | Assumed answer |
|---|---|
| Scope? | Web results + AI answer; ads and verticals only as blend inputs |
| Latency? | ~200 ms p99 for results; AI answer streams in ~1–2 s |
| Freshness? | Breaking news searchable within minutes |
| AI answer policy? | Only when it helps; never on sensitive or low-confidence queries; always cited |

## 2. Scale
- 10B queries/day / 86,400 ≈ **115k QPS** (peak ~250k).
- Index of hundreds of billions of pages → thousands of doc-partitioned shards × replicas. Every query fans out to every shard → **tail latency** is the core problem.
- Re-ranking 100 docs × 115k QPS ≈ **10M neural scorings/s** → distilled rankers on TPU.
- If 20% of queries get an AI answer → ~25k QPS of LLM generation → trigger selectively, cache, use smaller models.

## 3. ML formulation
- **Retrieval:** recall@K (lexical BM25-style + dense dual encoder).
- **Ranking:** learning to rank with graded relevance labels from raters + debiased clicks; pairwise / listwise loss; metric NDCG.
- **AI answer:** retrieval-augmented generation; metrics: helpfulness, factuality, **attribution** (each claim supported by a cited source).
- **Trigger:** binary classifier: P(AI answer helps | query), with a safety and confidence gate.
- **Business metrics:** long clicks, reformulation and abandonment rates, rater quality score. **Guardrails:** latency, AI thumbs-down, factuality errors.

## 4. Data & labels
- **Raters** follow guidelines (needs met, page quality): high-quality labels but expensive → a sample of queries; LLM autoraters scale them up, calibrated to humans.
- **Clicks:** abundant but biased (position, snippet attractiveness). Debias with a position model, use long clicks rather than raw clicks, and aggregate.
- **Splits:** by time and by query (unseen queries); avoid leakage of later click data.
- **AI answer data:** preference pairs on answers; factuality labels; adversarial and sensitive query sets.

## 5. Features
- Query: intent, entities, embedding, locale, freshness need.
- Document: text match (per field), semantic similarity, passage scores, quality and spam scores, links / anchors, freshness, language.
- Interaction aggregates: debiased CTR, long-click rate (aggregated, privacy-thresholded).
- **Storage:** doc features in Bigtable / feature store, computed at index time; query features at request time.

## 6. Model
| Version | Model | Why |
|---|---|---|
| Baseline | BM25 + link-based authority | strong lexical baseline |
| v1 | GBDT LambdaMART over ~hundreds of features | handles heterogeneous signals |
| v2 | + dual-encoder semantic retrieval | recall for paraphrases |
| v3 | + cross-encoder re-ranker on top ~100, distilled | precision |
| v4 | + grounded LLM answer with a trigger model | synthesis for complex queries |

## 7. Architecture
```
OFFLINE: crawl → render → parse/dedup/spam → inverted index + embeddings + link graph → shards (fresh + main tier)
ONLINE:  QU → fan-out [index shards · ANN · fresh · KG · verticals] → filters → L1 (~1k) → L2 (~100) → blend
         → AI trigger → grounded LLM (top 10–20 sources, cite) → stream
LOOP:    logs → debias/aggregate → training; raters + A/B → launch review
```

## 8. Evaluation
- Offline: NDCG on rater-labeled queries, recall@K for retrieval, slices (rare / long / health / languages).
- AI: factuality and attribution rate, helpfulness preference vs baseline, red-team pass rate.
- Online: A/B on query traffic (long clicks, reformulations, abandonment), side-by-side for launches, long-term holdbacks.

## 9. Production
- **Tail latency:** replicas, hedged requests, skip slow shards, per-stage deadlines.
- **AI cost:** trigger model, answer cache (short TTL for fresh topics), smaller models, streaming.
- **Fallbacks:** AI off → results; L2 slow → L1 order; overload → cached results.

## 10. Monitoring
- p99 per stage, shard errors, index freshness lag, AI trigger rate, thumbs-down rate, factuality audits, spam-rate drift.
- Rollback on rater-metric or guardrail regressions in the canary.

## Drill follow-ups
| Probe | Short answer |
|---|---|
| Why not train on clicks only? | Position and presentation bias; raters are the ground truth; debias clicks. |
| How do you stop hallucinations? | Ground only on retrieved sources, cite per claim, quality gate, skip low-confidence queries. |
| One shard is slow. | Hedge to a replica; past the deadline, return without it. |
| Breaking news? | Fresh tier indexed in minutes + a freshness need in query understanding. |
| AI answer cost? | Trigger selectively, cache, smaller models, stream after results. |

**Final checklist:** Requirements → Scale → Objective → Data → Features → Model → Architecture → Evaluation → Serving → Monitoring.
