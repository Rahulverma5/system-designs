# Amazon Product Search — Interview Cheatsheet

> Use this **in the room**; [ml-interview.md](ml-interview.md) is for revision and [README.md](README.md) for depth.
> Round: **Amazon ML / Science Application** (45–60 min). Goal: customer → metric tree → formulation alternatives → labels and bias → losses → evaluation and A/B. The system is only a sketch. Weave in Leadership Principles.

---

## Part A — One-page spoken version

### Minute plan
| Min | Do | Checkpoint question to the interviewer |
|---|---|---|
| 0–7 | Customer problem, what "irrelevant" means, metric tree | "Is the complaint mostly tail queries, or attribute mismatches?" |
| 7–12 | Formulation alternatives → choice | "I'll pick a multi-stage ranker with a relevance gate. Want me to justify it against a single model?" |
| 12–24 | **Labels and bias** (deep dive 1) | "Should I go deeper on position bias or on relevance labels?" |
| 24–34 | Models + losses + ablations | "Want the loss derivation?" |
| 34–44 | **Evaluation + A/B design** (deep dive 2) | — |
| 44–50 | System sketch, monitoring, next experiments | "Anything to revisit?" |

### Must-say lines
**Customer**
- "Working backwards: the customer wants to find the item they intend to buy, fast. My north star is purchases per search, constrained by relevance. Irrelevant results erode trust even when people still buy."
- "Metric tree: purchases per search → relevance (share of Exact results on page 1) + engagement (click and add-to-cart) + failure signals (reformulations, exits). Guardrails: returns, latency, seller diversity."

**Formulation**
- "Options are pointwise P(purchase), pairwise/listwise ranking, multi-task ranking, relevance classification, or a bandit. I'd combine them: a ranker for purchase intent plus a relevance classifier used as a gate. That's a constrained objective, max purchases s.t. relevance ≥ τ, and the A/B test picks τ."

**Labels**
- "Graded gains: purchase 3 · add-to-cart 2 · click 1. Relevance labels use the Exact / Substitute / Complement / Irrelevant scale (ESCI): humans label a stratified sample, an LLM judge scales it, and it's distilled into a small model."
- "Clicks are biased by position, so I'll estimate examination probabilities and use inverse-propensity weighting."

**Model**
- "Baseline: BM25 + sales rank. Then a GBDT LambdaMART ranker. Then a multi-task DNN where the sparse purchase task borrows from clicks. Then a relevance cross-encoder distilled from an LLM, run only on the top ~100 for latency. Each step has a stop condition and an ablation."

**Evaluation**
- "Offline NDCG with purchase-graded gains and Exact@page-1 on judged queries, sliced into head, torso and tail. Error analysis on 200 bad queries before choosing the next model. Interleaving as a cheap gate, then a customer-randomized A/B with a pre-registered decision rule."

**System (sketch only)**
```
query → query understanding (type, attributes) → hybrid retrieval ~10k → filters → GBDT L1 ~500
      → multi-task L2 (+ cross-encoder top-K) → relevance gate + Σ wᵢpᵢ → page → log positions, scores, features
```

**Leadership Principles to use (one line each)**
- **Customer Obsession:** the relevance gate.
- **Dive Deep:** error-analysis buckets.
- **Are Right, A Lot:** ablations and a pre-registered decision rule.
- **Frugality:** distill the LLM instead of serving it.

### Numbers card
| Number | Use |
|---|---|
| ~2.6B searches/day | implicit labels are plentiful → bias and noise dominate, not volume |
| ~10% purchase per search | the purchase label is sparse → multi-task |
| ~50 ms ranker budget | cross-encoder only on the top ~100 |
| ~5.8M searches/arm | power for 0.5% relative MDE at p = 0.10 |

### Generic version ("improve search ranking for an e-commerce site")
Same flow. Say "graded relevance labels" instead of ESCI and "an internal A/B platform" instead of Weblab. Amazon's ESCI dataset is a good thing to cite as public work.

---

## Part B — Deep-dive drills

### Deep dive 1: position bias and counterfactual learning to rank

**Why they go here:** "your clicks are biased. Prove you know how to fix it" is the classic science probe.

**Derive at the whiteboard:**
1. **Examination hypothesis:** P(click | q, d, k) = θ_k · r(q, d), where θ_k = P(examined | position k) and r = relevance.
2. **IPW is unbiased:** E[c / θ_k] = θ_k · r / θ_k = r. So weight each clicked example by 1/θ_k in the loss:
   $$\mathcal{L} = \sum_{(q,d,k):\,c=1} \frac{1}{\theta_k}\,\ell(f(q,d))$$
3. **Estimating θ_k:**
   - **RandPair / swap:** randomly swap positions 1 and k on a small share of traffic. The click-rate ratio gives θ_k / θ_1.
   - Or **EM / regression-based** estimation from naturally varying positions, with no intervention.
4. **Variance:** small θ_k (deep positions) means huge weights. Clip at a maximum weight (biased but lower variance) or self-normalize.
5. **Selection bias** (items never shown have no labels): exploration slots with logged propensities. Position bias alone doesn't fix this.
6. **Validate:** on a randomized-swap holdout, the debiased model's ranking should agree better with human relevance (Exact@page-1).

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why are clicks biased? | People click top results more, regardless of relevance. |
| 2 | Prove IPW is unbiased. | E[c/θ_k] = r under the examination hypothesis. |
| 2 | What if the examination hypothesis is wrong (e.g. trust bias)? | Model P(c) = θ_k·r + ε_k (trust bias), or use a learned click model (cascade or DBN). |
| 3 | Randomization hurts customers. How much do you need? | A small share of traffic and swaps only between adjacent positions; estimate θ by regression to cut the traffic needed. |
| 3 | Variance explodes at deep positions. | Clip weights, use a doubly robust estimator, or only use the top-k positions for training. |

**Traps:**
- Treating clicks as relevance labels.
- IPW without saying how θ is estimated.
- Ignoring variance.

**60-second answer:** "Under the examination hypothesis, click = examination × relevance. I estimate the examination probability per position with a small randomized-swap experiment, or with EM, and weight clicked examples by the inverse, which is unbiased for relevance. I clip weights for variance, add exploration slots for selection bias, and validate against human relevance labels."

### Deep dive 2: experiment design (Weblab-style A/B)

**Why they go here:** Applied Scientists own launch decisions, so rigor here is critical.

**Derive at the whiteboard:**
1. **Unit:** the customer (not the search), to avoid within-user contamination. Analyze per-search metrics with the **delta method** or clustered standard errors.
2. **Power** for a binary metric with α = 0.05 and 80% power:
   $$n_{\text{per arm}} \approx \frac{2(z_{\alpha/2}+z_\beta)^2\,p(1-p)}{\delta^2} \approx \frac{16\,p(1-p)}{\delta^2}$$
   With p = 0.10 and δ = 0.0005 (0.5% relative): n ≈ 16 × 0.09 / 2.5×10⁻⁷ ≈ **5.8M searches per arm**.
3. **Duration:** at Amazon scale, volume isn't the limit. Run **≥ 2 full weeks** for weekly cycles and novelty; avoid Prime Day unless that's the target.
4. **Variance reduction (CUPED):** Y′ = Y − θ(X − X̄) with θ = Cov(X, Y) / Var(X), where X is the pre-period purchase rate. Variance shrinks by a factor of (1 − ρ²).
5. **Checks:** sample-ratio mismatch (SRM, a χ² test on arm sizes), an A/A test, guardrails (returns, exits, latency).
6. **Decision rule (pre-registered):** ship if the purchases-per-search CI is ≥ 0 **and** Exact@page-1 goes up **and** guardrails hold.
7. **Interleaving first:** far more sensitive for ranking comparisons, so use it as a cheap gate before the A/B.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why randomize by customer? | Searches from the same customer are correlated; per-search randomization contaminates and understates variance. |
| 2 | The metric is a ratio (purchases per search). Variance? | Delta method, or bootstrap at the customer level. |
| 2 | +0.3% purchases but returns are up. | The guardrail fails → don't ship. Dig into which categories drive the returns. |
| 3 | You peeked daily and stopped early. Problem? | Inflated false-positive rate → use sequential testing (alpha spending) or a fixed horizon. |
| 3 | Network effects (sellers react)? | Use switchback or seller-cluster designs for marketplace changes; customer-level randomization for ranking. |

**Traps:**
- Randomizing by search.
- No power calculation.
- Changing the decision rule after seeing results.

**60-second answer:** "First an interleaving gate. Then an A/B randomized by customer, with per-search metrics analyzed by the delta method. For a 10% conversion rate and a 0.5% relative MDE I need ~5.8M searches per arm, so the run length is set by weekly cycles: at least two weeks. CUPED reduces variance. I check SRM and guardrails, and ship by a decision rule written down in advance."

### Backup deep dive: relevance labels at scale
Humans label a stratified sample. An LLM judge labels millions of pairs with rationales, and agreement with humans is measured per category. The judge is distilled into a small cross-encoder with α·CE(human) + (1−α)·T²·KL(teacher ‖ student). Disagreements go back to humans (active learning). Don't distill in categories where agreement is low.

### Fundamentals they may pivot to
LambdaMART lambdas · NDCG definition · GBDT split gain · calibration (ECE) · class imbalance · leakage in time-split evaluation · bootstrap confidence intervals.
