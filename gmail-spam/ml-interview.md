# Gmail Spam & Phishing — ML System Design Interview Script

> **Prompt:** *"Design the spam and phishing filter for an email service with billions of messages a day."*
> **Round style: Google ML System Design.** Graded on the layered architecture under throughput, label quality, the threshold choice, adversarial adaptation and safe rollout. Medium depth.
> For depth: [README.md](README.md) · diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

## 0. Game plan
| Block | Min | What to land |
|---|---|---|
| Clarify + scale | 7 | ~150k msgs/s; ~200 ms; FP cost ≫ FN cost |
| Formulation + data | 8 | multi-class (spam / phish / malware / clean); labels from aggregated reports, analysts, traps; noise |
| Architecture + model | 15 | connection → authentication → parallel analyzers → ensemble → personalize → decision → feedback |
| Evaluation | 7 | recall at fixed FPR; slices; shadow; report / rescue rates |
| Serving + monitoring | 8 | cheapest-first layers, batching, sandbox async, fallbacks, retrain cadence |

**Opener (30 s):**
> "I'd build layered defense, cheapest first. Connection-level reputation and rate limits drop most spam. SPF, DKIM and DMARC check the sender. Then parallel analyzers (a robust text model, URL checks, attachment sandboxing for unknown files, campaign matching) feed an ensemble that gives calibrated spam, phishing and malware scores, adjusted per user. Thresholds are set for a very low false-positive rate, because losing a real email is the worst outcome. User reports update reputation in minutes and become labels, and models retrain often because spammers adapt."

## 1. Clarify
| Question | Assumed answer |
|---|---|
| Classes? | Spam, phishing, malware, promotions, clean |
| Actions? | Reject, spam folder, warning banner, tab, inbox |
| Worst error? | False positive (a lost real email) |
| Latency? | ~200 ms typical; the sandbox may delay attachments |
| Privacy? | Automated processing only |

## 2. Scale
- ~12B messages/day / 86,400 ≈ **140k/s**; about half is spam → rejected cheaply at connection time.
- Content models see ~50k/s → batched TPU inference; a small vectorizer matters for cost.

## 3. ML formulation
- Multi-class or multi-label classification per message: P(spam), P(phish), P(malware), plus a category.
- **Objective:** maximize recall subject to FPR ≤ ε (e.g. 0.01%), per class.
- **Offline metric:** recall at fixed FPR, PR curves per slice. **Online:** report rate (missed spam), rescue rate (false positives), phishing click-through.

## 4. Data & labels
- Labels: aggregated user reports (strong when many agree), analysts (new campaigns), spam traps (pure spam).
- **Noise:** newsletters reported as spam → weight by agreement and sender history; personalize instead.
- **Delay:** campaigns are recognized later → re-label past copies.
- **Splits:** by time (future campaigns), plus by sender / campaign to avoid near-duplicate leakage.
- **Imbalance:** depends on the layer; sample by campaign, not by message, so huge campaigns don't dominate.

## 5. Features
- Authentication results, sender / IP / domain reputation (minutes), text (robust vectorizer + Transformer), URL reputation, attachment features, image OCR, campaign similarity, user-level signals (contacts, history).
- Reputation lives in Bigtable; campaign fingerprints in Memorystore.

## 6. Model
| Version | Model | Why |
|---|---|---|
| Baseline | rules + authentication + IP reputation | cheap, catches most volume |
| v1 | GBDT over reputation + header + URL features | strong tabular baseline |
| v2 | + Transformer text model with a robust vectorizer | obfuscation, phishing language |
| v3 | + campaign clustering, attachment sandbox, personalization | coverage of new attacks |

## 7. Architecture
```
SMTP → IP reputation / rate limit → SPF·DKIM·DMARC → [text · URLs · attachments · images · campaign · sender history]
     → ensemble → personalize → decision (per-class thresholds) → deliver (banner, click-time link check)
reports / rescues → Pub/Sub → Dataflow → reputation (minutes) + labels → retrain → shadow → rollout
```

## 8. Evaluation
- Recall at fixed FPR per class and slice (language, consumer vs business, bulk vs 1:1, new senders).
- Shadow scoring on live traffic; live report and rescue rates; sender-impact checks before rollout.

## 9. Production
- Cheapest-first ordering; batching; sandbox only for unknown files, run asynchronously.
- Fallbacks: rules + reputation; queue instead of drop.
- Campaign-level blocking for fast reaction.

## 10. Monitoring
- Catch rate, FPR (rescues), time from first report to block, reputation lag, delivery p99, sandbox queue.
- Retrain triggers: rising report rate, new campaign families, drift in text distribution.

## Drill follow-ups
| Probe | Short answer |
|---|---|
| How do you set the threshold? | Fix a very low FPR per class, maximize recall; check slices. |
| Spammers misspell words to evade. | Character-aware robust vectorizer + adversarial training. |
| A new campaign appears. | Report aggregation + campaign clustering → block the cluster in minutes; retrain. |
| A newsletter is reported as spam. | Weight by agreement; personalize; don't block globally. |
| A link turns bad after delivery. | Click-time link re-check. |

**Final checklist:** Requirements → Scale → Objective → Data → Features → Model → Architecture → Evaluation → Serving → Monitoring.
