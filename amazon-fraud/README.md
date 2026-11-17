# Amazon Fraud & Abuse Detection — System Design

> Real-time risk scoring at checkout (payment fraud, account takeover) plus asynchronous detection of abuse rings, promo / return abuse and fake reviews. About 98% of orders must pass with no friction; the rest get step-up authentication, review, or a block, all within ~100 ms at checkout.
> **Status:** as of Nov 2026. Medium depth: general mechanisms first, with a few headline Amazon facts cited. Internals aren't public, so they are **labeled assumptions** ([Facts vs assumptions](#14-facts-vs-assumptions)).
> **Interview script:** [ml-interview.md](ml-interview.md) is the 10-step Amazon ML / science application version · [cheatsheet.md](cheatsheet.md) is the in-the-room version.

| Offline: data, labels, models & policy | Online: scoring one order | Deployment on AWS |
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

> "Fraud detection is a **cost-sensitive decision** problem on **extremely imbalanced, delayed and biased labels**, against an **adaptive adversary**.
> - **At checkout**, every order gets context (account, device, network, payment token, address, basket) and **velocity counters** (how many orders this card / device / address made recently).
> - **Rules** handle known-bad lists and emergencies.
> - A **fast GBDT** lets ~98% of orders exit with no friction.
> - Elevated orders go to a **multi-head ensemble**: tabular features, a behavior-sequence model, and **graph embeddings** from an identity graph linking accounts, devices, cards and addresses.
> - The **decision policy** compares expected loss (p × amount) with the cost of each action: approve, step-up (OTP / 3-D Secure), hold, review, cancel.
> - **Labels** are chargebacks, which arrive 30–90 days later, plus investigator outcomes. Blocked orders never get labels, so a small random holdout keeps training unbiased.
> - **Graph models** catch rings of linked accounts that look clean one at a time."

**Five things to remember:**
1. **It's a decision, not a classifier.** Act if p · loss > cost(action). Calibration matters more than AUC.
2. **Labels are delayed and censored.** Chargebacks take months, and blocked orders are never labeled → matured cohorts + random holdout.
3. **Velocity + graph** carry most signal: fraudsters reuse devices, cards and addresses.
4. **Tiered compute:** rules + GBDT for everyone, heavy models only for the ~2–10% that look risky.
5. **Adversarial drift:** attackers probe thresholds → emergency rules in minutes, frequent retrains, randomized friction.

---

## 2. What changed recently

| Area | Classic | Recent | Why it matters |
|---|---|---|---|
| Signals | Rules + per-transaction features | Velocity windows, device intelligence, **identity graphs** | Fraud is coordinated; single transactions look clean |
| Models | Logistic regression, rules | GBDT workhorse + **heterogeneous GNNs**: CONGCN (AAAI 2021) for dishonest buyers / sellers; multi-modal graph learning for **abuse rings** (Amazon 2023, ~30% precision gain) | Catches rings, not just individuals |
| Real-time graph | Batch only | Inductive GNN scoring on live graph neighborhoods (AWS SageMaker + Neptune + DGL reference; GraphStorm real-time inference 2025) | New accounts get graph-aware scores immediately |
| Content abuse | Keyword filters | LLM judgments on reviews / listings, distilled into small classifiers | Fake reviews, scam listings |
| Scale of enforcement | — | Amazon's 2025 Trustworthy Shopping report: **hundreds of millions** of suspected fake reviews blocked; **15M+** counterfeit products seized; 32,000+ bad actors pursued since 2020 | Headline numbers for the "why it matters" |
| Managed service | Amazon Fraud Detector (AWS) | **Closed to new customers (Nov 2025)**; AWS points to AutoGluon / SageMaker and WAF Fraud Control | Build-your-own on SageMaker is the current answer |

---

## 3. Requirements

### Functional
| # | Requirement |
|---|---|
| F1 | Score every checkout synchronously: approve / step-up / hold / review / cancel |
| F2 | Detect account takeover at login and on sensitive changes (address, payment, password) |
| F3 | Detect abuse beyond payments: promo, returns / refunds, fake reviews, seller abuse (largely async) |
| F4 | Investigators get a prioritized queue with linked-entity views; their decisions become labels |
| F5 | Push emergency rules in minutes during a live attack |
| F6 | Every decision has a reason code (audits, appeals, customer service) |

### Non-functional
| Property | Target (illustrative) |
|---|---|
| Latency | ~100 ms p99 inside checkout |
| Throughput | ~30M orders/day avg; several × at Prime Day; login / account events ~10× orders |
| Availability | Never block checkout on a risk outage → **fail-safe policy** (approve low $, hold high $) |
| Customer friction | ≤ ~1–2% of good customers see step-up; false declines tracked as a cost |
| Compliance | PCI: risk sees tokens, not card numbers; privacy and data minimization |

---

## 4. Scale & back-of-envelope

*All numbers are assumptions.*

| Quantity | Estimate | Implication |
|---|---|---|
| Orders | 30M/day → **~350 QPS avg**, ~2k+ peak | Compute is small; **latency and correctness** dominate |
| Account / login events | ~300M/day → ~3.5k QPS | Takeover models must be cheaper than order models |
| Fraud base rate | ~0.1% of orders (assumed) → ~30k bad orders/day | Extreme imbalance → PR-AUC, recall at fixed FPR |
| Velocity counters | ~1B entities × 4 windows × 16 B | ~64 GB in Redis-like memory, sharded |
| Identity graph | ~1B nodes, ~10B edges | Graph DB for neighborhoods; nightly embeddings |
| Review capacity | ~5k investigators-hours/day (assumed) → ~15k orders/day | The threshold for "review" is set by **capacity** |
| Label delay | chargebacks 30–90 days | Training data is ≥ 1–3 months old → drift risk |

**Takeaway:** unlike recs, QPS is modest. The hard parts are **labels, costs, and the adversary**, plus never blocking checkout.

---

## 5. Offline components

### 5.1 Data & logging
- **What:** orders / payments (tokenized), account events, device and network signals, chargebacks, investigator decisions, claims / returns / reviews.
- **Logging contract:** every decision logs features used, scores, rule hits, model + threshold versions, action, and **whether it was in the random holdout**.
- **Why:** needed for audits, reason codes, unbiased re-training and counterfactual policy evaluation.

### 5.2 Labels (the core science problem)
- **Taxonomy:** separate labels for third-party payment fraud, account takeover, promo abuse, return abuse, and "friendly fraud" (customer disputes a real purchase). They have different features, costs and actions.
- **Maturity:** an order is labeled "good" only after the chargeback window closes. Training on immature data under-counts fraud (labels look clean because disputes haven't arrived yet).
- **Selection bias:** blocked / cancelled orders never produce chargebacks. The model learns only from what the old policy approved.
  - Fixes: a **random holdout** (approve a tiny share of would-be-declined low-$ orders), reject inference, investigator labels for reviewed orders.
- **Fast labels:** step-up failures and investigator outcomes arrive in days, which is useful for new attack patterns.
- **Sampling:** downsample negatives (keep weights) so ~0.1% positives aren't drowned out.

### 5.3 Features
- **Velocity:** counts and $ per card / device / address / IP / account over 1 min, 1 h, 1 d, 30 d. Computed in streaming and stored in Redis.
- **Device & network:** fingerprint reputation, emulator / proxy / VPN, geo distance between IP and address.
- **Identity / entity resolution:** link accounts that share devices, cards, phones, addresses → cluster-level features.
- **Customer history:** tenure, past orders, past disputes, trusted devices. These drive the **fast path** for good customers.
- **Point-in-time:** features as of the order timestamp (no leakage from later chargebacks).

### 5.4 Graph & behavior
- **Heterogeneous graph:** nodes are accounts, devices, cards, addresses, IPs, sellers and products, with typed edges.
- **GNN (R-GCN / heterogeneous):** produces a risk embedding per node. **Inductive** scoring handles new accounts from their neighbors.
- **Ring detection:** communities of linked accounts (collusive reviews, reseller rings, refund rings).
- **Sequence models:** session / account event sequences for takeover (password reset → address change → high-value order) and bots.
- **Anomaly detection:** isolation forest / autoencoders for novel patterns with no labels; outputs go to investigators, not straight to blocks.

### 5.5 Risk models
- **GBDT:** the workhorse; fast, handles heterogeneous features, explainable (SHAP → reason codes).
- **Multi-head ensemble:** per-abuse-type heads; graph embeddings and sequence scores as inputs.
- **Cost-sensitive training:** weight by $ at risk; class re-weighting or focal loss.
- **Calibration:** isotonic per segment, so p means a probability in the decision rule.

### 5.6 Decision policy
- **Expected cost:** choose the action *a* minimizing p·L(a) + c(a). For example, approve costs p·amount; step-up costs friction × (1 − p) + residual fraud; review costs analyst time.
- **Capacity:** the review threshold is set so the queue fits investigator capacity, sorted by expected $ saved per minute.
- **Segments:** separate thresholds by marketplace, payment type, new vs tenured customers.
- **Rules engine:** hard policy and emergency rules, hot-reloaded.
- **Adversarial:** randomize friction near thresholds; monitor probing; retrain often.

### 5.7 Evaluation & release
- **Offline:** PR-AUC; recall at fixed FPR; **$ saved minus $ friction** on matured cohorts; slices (new customers, marketplaces).
- **Shadow mode** then **champion / challenger** on a traffic share, with the random holdout preserved.
- **Release:** model + thresholds + rules versioned together; risk sign-off; auto-rollback on decline-rate or loss spikes.

---

## 6. Online components

1. **Touchpoints & edge:** checkout (sync), sign-up, login, account changes, returns, reviews (async). WAF bot control and account-takeover rules at the edge.
2. **Event context (~10–20 ms):** account, device, network, payment token, address, basket, session, graph cluster.
3. **Risk signals (~20 ms):** velocity, device, graph embedding, sequence score, payment / issuer, customer history.
4. **Rules & lists (~2 ms):** block / allow lists, hard caps, emergency rules; decides ~5% outright (mostly trusted fast-path approvals).
5. **Fast model (~2–5 ms):** GBDT on every order; low risk exits.
6. **Risk ensemble (~20–40 ms):** only for elevated orders (~2–10%); calibrated multi-head probabilities.
7. **Decision policy (~1 ms):** expected cost → action band.
8. **Actions:** approve (~98%), step-up, hold, review, cancel, suspend.
9. **Response & logging:** decision + reason code; logs → Kinesis; new graph edges → Neptune; labels flow back over days to months.

**Fallbacks:**

| Failure | Fallback |
|---|---|
| Ensemble timeout | Fast-model score |
| Graph stale | Last embedding |
| Feature store miss | Conservative band |
| Risk service down | Fail-safe: approve low $, hold high $ |

---

## 7. Deployment architecture

`deployment.svg` shows the AWS view. Amazon runs in-house equivalents.

| Layer | Services | Why |
|---|---|---|
| Edge | Route 53, CloudFront, **WAF bot control + Fraud Control** (account takeover / creation), ALB, payment tokenization vault | Stop bots before they reach models; PCI scope stays small |
| Serving | EKS: risk orchestrator, feature / velocity svc, fast triage, scoring, decision engine, decision logger | Called synchronously by checkout |
| Stores | DynamoDB (profiles, lists), **ElastiCache (velocity counters)**, SageMaker Feature Store, **A2I review queue**, S3, case management | Sub-ms counters; human loop |
| Graph & models | **Neptune** identity graph, SageMaker endpoints (GBDT, ensemble, GraphStorm GNN), rules engine (Lambda-style hot reload) | Graph neighborhoods online; champion / challenger variants |
| Streaming & labels | Kinesis → Managed Flink (windowed aggregates, decision ↔ outcome joins) → counters + risk lake; **SQS label feeds** (chargebacks, reviews, claims) | Counters in seconds; labels in days to months |
| Training & batch | EMR (matured labels), SageMaker Training (GBDT, sequence, GNN), Model Registry, nightly graph jobs, CodePipeline, Step Functions | Weekly+ retrains; rules in minutes |
| Ops | CloudWatch (decline / step-up rates, attack spikes), X-Ray + audit logs, champion / challenger, PCI controls, fail-safe resilience | Governance and audits |

### GCP ↔ AWS mapping
| Role | AWS | GCP |
|---|---|---|
| Bot / ATO defense | WAF bot control + Fraud Control | Cloud Armor + reCAPTCHA Enterprise (account defender) |
| KV / counters | DynamoDB, ElastiCache | Bigtable, Memorystore |
| Graph DB | Neptune | Spanner Graph |
| Model serving | SageMaker endpoints | Vertex AI endpoints |
| Human review | Augmented AI (A2I) | Vertex AI data labeling / custom |
| Streaming | Kinesis, Managed Flink, SQS | Pub/Sub, Dataflow |
| Lake / batch | S3, Redshift, EMR | Cloud Storage, BigQuery, Dataproc |
| Orchestration | Step Functions, SageMaker Pipelines | Workflows, Vertex AI Pipelines |
| Managed fraud ML | Fraud Detector (closed to new customers 2025) → SageMaker / AutoGluon | Vertex AI (custom), reCAPTCHA fraud prevention |

---

## 8. Request walkthrough (1–9)

A new account places a $1,200 laptop order shipped to a freight forwarder, using a card added 10 minutes ago.

1. **Checkout → risk orchestrator** (sync call, 100 ms budget).
2. **Context:** account age 2 days; device seen on 14 other accounts in 7 days; IP is a datacenter proxy; new card; address is a known reshipper.
3. **Signals:** device velocity high; graph embedding near a known ring cluster; sequence = sign-up → add card → high-value order within an hour.
4. **Rules:** no hard block (not on a list); the new-account $ cap is exceeded → elevated.
5. **Fast model:** high score → ensemble.
6. **Ensemble:** P(payment fraud) = 0.62 (calibrated), P(takeover) = 0.05.
7. **Decision:** expected loss 0.62 × $1,200 ≈ $744, far above the friction cost → **cancel + suspend for review**. Had p been 0.05 ($60 expected), the action would be **step-up (3-D Secure)**.
8. **Action:** order cancelled; the account and the 14 linked accounts are queued for ring review.
9. **Logging:** decision, features, reason codes → Kinesis; device ↔ account edges → Neptune; the investigator confirms the ring in 2 days → fast labels for the next retrain.

---

## 9. Key design decisions & trade-offs

| Decision | Chosen | Why | Cost |
|---|---|---|---|
| Output | Calibrated probability + expected-cost policy | Actions have different costs; thresholds move with $ | Calibration upkeep |
| Compute tiers | Rules + GBDT for all; ensemble for ~2–10% | Latency and cost | Two models to maintain |
| Graph | Identity graph + GNN embeddings | Catches rings / shared infrastructure | Graph infra; privacy review |
| Labels | Matured chargebacks + investigator + holdout | Correct and unbiased | Data is months old; holdout costs money |
| Friction | Step-up before block | Saves good customers | Some fraud passes step-up |
| Rules | Kept alongside models | Minutes-to-deploy for live attacks | Rule sprawl → periodic cleanup |
| Outage | Fail-safe bands | Never block checkout | Some fraud slips during outages |

---

## 10. Failure modes & mitigations

| Failure | Symptom | Mitigation |
|---|---|---|
| Label leakage / immaturity | Great offline, poor online | Matured cohorts; point-in-time features |
| Selection bias | Model can't learn about the declined region | Random holdout; reject inference; investigator labels |
| Adversarial drift | Recall drops in weeks | Frequent retrains, emergency rules, anomaly detectors, probing monitors |
| False declines | Good customers churn | Step-up first; friction slices; appeal flow; track $ lost from declines |
| Bias / fairness | Friction concentrated on segments (new customers, regions) | Slice metrics; per-segment thresholds reviewed |
| Velocity counter lag | Bursts slip through | Streaming SLOs; in-request increments |
| Review backlog | Holds expire, customers wait | Capacity-aware thresholds; prioritize by $ saved/minute |
| Rule sprawl | Conflicting rules, high FPR | Rule ownership, expiry dates, impact dashboards |

---

## 11. Metrics & experimentation

- **Business:** fraud loss ($, bps of GMV), **false-decline cost** (good orders blocked × margin + churn), review cost, step-up friction rate.
- **Model:** PR-AUC, recall at fixed FPR, calibration (per segment), score drift.
- **Operational:** review queue size / SLA, investigator precision, time to push a rule.
- **Experimentation:**
  - Champion / challenger on a traffic share.
  - **Long readouts** (losses mature over 60–90 days) → use early proxies (step-up fail rate, investigator labels) plus later confirmation.
  - Never A/B the holdout away; it is what keeps future labels honest.

---

## 12. How it evolves

- More **graph-native** detection (real-time inductive GNNs, temporal graphs).
- **Sequence foundation models** over account activity.
- **LLM agents** helping investigators summarize linked-entity evidence (human decides).
- **Device-bound credentials** (passkeys) reduce takeover, shifting fraud toward abuse and scams.

---

## 13. Likely interview questions

| Question | Short answer |
|---|---|
| Why not just maximize AUC? | Decisions use thresholds on calibrated probabilities with $-dependent costs; optimize expected cost / $ saved at a friction budget. |
| Labels arrive 90 days late. How do you train? | Matured cohorts for the main model; fast proxies (investigator, step-up) for new patterns; monitor drift between cohorts. |
| Blocked orders have no labels. | Random holdout, reject inference, investigator review of a sample of blocks. |
| 0.1% positives? | Downsample negatives with weights, cost-sensitive loss, PR-AUC / recall@FPR, calibrate after. |
| How do you set thresholds? | Expected cost per action + review capacity; per segment; revisit when costs or capacity change. |
| Rings of accounts? | Identity graph + GNN embeddings + community detection; score clusters, not just orders. |
| Attackers adapt. | Frequent retraining, rules in minutes, anomaly detection, randomized friction, monitor probing near thresholds. |
| Why keep rules? | Speed (minutes), hard policy, explainability; models generalize, rules react. |
| Fairness? | Slice friction and false-decline rates; avoid proxies for protected attributes; human review for severe actions. |

---

## 14. Facts vs assumptions

**Facts (public):**
- Amazon Science: CONGCN (AAAI 2021) and multi-modal heterogeneous graph learning for abuse rings (~30% precision, 7.5% recall gains reported).
- Amazon says it uses GNNs to monitor its store.
- Amazon's 2025 Trustworthy Shopping report figures.
- AWS reference architectures: SageMaker + Neptune + DGL real-time GNN fraud; GraphStorm v0.5 real-time inference.
- Amazon Fraud Detector closed to new customers on Nov 7, 2025.

**Assumptions:** order counts, base rates, latency budgets, review capacity, the model mix in production, thresholds, label windows per payment type, and the AWS mapping (Amazon uses in-house systems).

---

## 15. References

1. Adhikari et al., *Finding Needles in Heterogeneous Haystacks* (CONGCN), AAAI 2021 — https://ojs.aaai.org/index.php/AAAI/article/view/17787
2. *Universal ring-of-abusers detection via multi-modal heterogeneous graph learning*, Amazon Science 2023 — https://amazon.science/publications/universal-ring-of-abusers-detection-via-multi-modal-heterogeneous-graph-learning
3. AWS ML Blog, *Build a GNN-based real-time fraud detection solution using Amazon SageMaker, Amazon Neptune, and the Deep Graph Library* — https://aws.amazon.com/blogs/machine-learning/build-a-gnn-based-real-time-fraud-detection-solution-using-amazon-sagemaker-amazon-neptune-and-the-deep-graph-library/
4. AWS ML Blog, *Modernize fraud prevention: GraphStorm v0.5 for real-time inference* — https://aws.amazon.com/blogs/machine-learning/modernize-fraud-prevention-graphstorm-v0-5-for-real-time-inference/
5. Amazon, *Trustworthy Shopping Experience Report 2025* — https://www.aboutamazon.com/news/policy-news-views/amazon-trustworthy-shopping-experience-report-2025
6. Amazon, *Robust proactive controls* (Trustworthy Shopping) — https://trustworthyshopping.aboutamazon.com/approach/robust-proactive-controls
7. AWS, *Amazon Fraud Detector availability change* — https://docs.aws.amazon.com/frauddetector/latest/ug/frauddetector-availability-change.html
8. Schlichtkrull et al., *Modeling Relational Data with Graph Convolutional Networks (R-GCN)*, 2017 — https://arxiv.org/abs/1703.06103
9. Lin et al., *Focal Loss for Dense Object Detection*, 2017 — https://arxiv.org/abs/1708.02002
10. Elkan, *The Foundations of Cost-Sensitive Learning*, IJCAI 2001 — https://cseweb.ucsd.edu/~elkan/rescale.pdf
