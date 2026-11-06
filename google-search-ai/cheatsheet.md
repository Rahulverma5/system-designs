# Google Search + AI Overviews — Interview Cheatsheet

> Use **in the room**. [ml-interview.md](ml-interview.md) is for revision; [README.md](README.md) for depth. Round: Google ML System Design.

## Part A — One-page spoken version

| Min | Do | Checkpoint question |
|---|---|---|
| 0–5 | Clarify: results + AI answer, latency, freshness | "Should the AI answer be in scope, or classic ranking only?" |
| 5–8 | Scale | "Is ~10B queries a day the right ballpark?" |
| 8–12 | Formulation: ranking + grounded generation | — |
| 12–20 | **Draw offline + online** | "Retrieval/ranking or the AI answer for the deep dive?" |
| 20–35 | **Deep dives** | — |
| 35–45 | Evaluation, serving, monitoring | "Anything to revisit?" |

**Must-say lines**
- "Ranked results come back in ~200 ms. The AI answer streams after them, so it never blocks the results."
- "The index is lexical plus semantic, sharded by document. Every query fans out to every shard, so tail latency is the core serving problem."
- "Two-stage ranking: a cheap ranker over ~1k documents, then a neural re-ranker over ~100, distilled to fit the budget."
- "Ground truth is human raters. Clicks are plentiful but biased, so I debias and aggregate them."
- "The AI answer uses retrieval-augmented generation: it generates only from the top results, cites each claim, and is triggered only when it helps."

**Draw this**
```
crawl → render/parse → spam/dedup → inverted index + embeddings (fresh tier + main)
query → QU → fan-out [shards · ANN · fresh · KG · verticals] → filter → L1 ~1k → L2 ~100 → blend → AI trigger → grounded LLM → stream
logs → debias → train ; raters + A/B → launch
```

**Numbers card**
| Number | Derivation |
|---|---|
| 115k QPS | 10B / 86,400 |
| 10M neural scorings/s | 100 docs × 115k |
| ~25k QPS LLM | if 20% of queries trigger an AI answer |
| 200 ms | 20 QU + 60 retrieve + 5 filter + 60 rank + 10 blend + ~45 network |

**Generic version:** "design a search engine for a large document corpus with a Q&A answer". Same design, minus Google names.

## Part B — Deep-dive drills

### Deep dive 1: retrieval fan-out and multi-stage ranking
**Derive:**
1. Doc-partitioned shards: each holds N/S documents; a query goes to all S shards; each returns its local top-k; a merger takes the global top-K.
2. **Tail latency:** with S shards, P(any shard slow) = 1 − (1 − p)^S. With p = 0.1% and S = 1,000, that's ≈ 63%. Fix with replicas + hedged requests + a per-shard deadline (return partial results).
3. **Lexical + semantic:** BM25 for exact terms (names, error codes); dual-encoder ANN for paraphrases; union the candidates.
4. **Cascade:** L1 (GBDT on cheap features, ~1k docs, µs each) → L2 (cross-encoder, ~100 docs, ms each). L2 is trained on rater labels, with a LambdaMART-style listwise loss.
5. **Click debiasing:** P(click) = P(examined | position) × P(relevant); weight by 1 / P(examined).

| Level | Probe | Answer |
|---|---|---|
| 1 | Why two stages? | Cost: the neural model can't score 100k docs in budget. |
| 2 | Why does one slow shard matter? | With 1,000 shards, the slowest one sets the latency → hedging + deadlines. |
| 3 | Document vs term partitioning? | Doc: independent shards, every query hits all. Term: fewer shards per query, but load imbalance and costly multi-term joins. |

**60-second answer:** "The index is sharded by document and replicated. A query fans out to all shards for lexical and semantic candidates, with hedged requests and deadlines to control tail latency. A cheap L1 ranker narrows to ~100 for a distilled cross-encoder trained on rater labels with debiased clicks. Then the page is blended."

### Deep dive 2: the grounded AI answer
**Derive:**
1. **Trigger:** P(helps | query) from a classifier, gated by safety and confidence. Skip navigational and sensitive queries.
2. **Retrieve → generate:** pass the top ~10–20 passages; the prompt requires every claim to cite a passage.
3. **Fan-out (AI Mode):** decompose into sub-queries → retrieve each in parallel → merge → generate.
4. **Verification:** check that each claim is supported by its cited passage (an entailment / autorater check). Drop or regenerate unsupported claims.
5. **Latency and cost:** stream tokens; cache popular answers with a short TTL; use a smaller model for easy queries.
6. **Eval:** factuality and attribution rates (humans + calibrated autoraters), helpfulness side-by-side, red-team sets.

| Level | Probe | Answer |
|---|---|---|
| 1 | Why ground on search results? | Freshness, citations, fewer hallucinations. |
| 2 | What if the retrieved sources are wrong? | Prefer reliable sources, skip low-confidence queries, show the citations, act on feedback. |
| 3 | How do you measure attribution? | Each claim checked for entailment by its cited source; rate of unsupported claims. |

**60-second answer:** "A trigger model decides whether an AI answer helps. If it does, I retrieve the top passages (for complex questions, fanned-out sub-queries), generate with citations required, verify that claims are supported, and stream the answer after the results. Popular answers are cached. Quality is factuality and attribution rates from humans and calibrated autoraters, plus A/B tests."

**Fundamentals they may pivot to:** BM25 · NDCG · dual- vs cross-encoder · ANN recall/latency · RAG failure modes · hedged requests.
