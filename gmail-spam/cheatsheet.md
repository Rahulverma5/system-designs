# Gmail Spam & Phishing — Interview Cheatsheet

> Use **in the room**. [ml-interview.md](ml-interview.md) is for revision; [README.md](README.md) for depth. Round: Google ML System Design.

## Part A — One-page spoken version

| Min | Do | Checkpoint question |
|---|---|---|
| 0–5 | Clarify: classes, actions, worst error | "Can I assume a false positive is far worse than a missed spam?" |
| 5–8 | Scale | "Billions of messages a day, ~150k/s. OK?" |
| 8–12 | Formulation: recall at fixed FPR | — |
| 12–20 | **Draw the layered pipeline + feedback loop** | "Deep dive on thresholds/labels, or on adversarial adaptation?" |
| 20–35 | **Deep dives** | — |
| 35–45 | Evaluation, serving, monitoring | "Anything to revisit?" |

**Must-say lines**
- "Layered defense, cheapest first: connection reputation and rate limits, then authentication, then parallel content analyzers, then an ensemble."
- "The objective is maximum recall at a fixed, very low false-positive rate, per class. A lost real email is the worst outcome."
- "Labels come from aggregated user reports, analysts and spam traps. Reports are noisy, so I aggregate and personalize."
- "Spammers adapt, so I use robust text representations, campaign-level blocking, reputation updates in minutes and frequent retrains."

**Draw this**
```
SMTP → reputation/rate → SPF·DKIM·DMARC → [text · URL · attachment · image · campaign · sender] → ensemble → personalize → decision → deliver
reports → stream → reputation (minutes) + labels → retrain → shadow → rollout
```

**Numbers card**
| Number | Derivation |
|---|---|
| ~140k msgs/s | 12B / 86,400 |
| ~50k/s to content models | after cheap layers reject ~half or more |
| 200 ms | 50 SMTP + auth, 60 analyze, 5 rules, 30 score, 10 decide, ~45 store |

**Generic version:** "abuse / fraud classifier for messages, posts or transactions". Same layered design and the same FPR framing.

## Part B — Deep-dive drills

### Deep dive 1: thresholds, labels and evaluation
**Derive:**
1. **Costs:** C_FP (real mail lost) ≫ C_FN (spam delivered). The Bayes-optimal rule is: flag if P(spam) > C_FP / (C_FP + C_FN). In practice, pick the threshold at **FPR ≤ ε** on a holdout.
2. **Per-class actions:** malware → reject or strip (high confidence); phishing → spam + warning; spam → folder; borderline → inbox + banner.
3. **Labels:**
   - Aggregated reports: a campaign label when ≥ k independent users agree.
   - Weight reporters by reliability.
   - Spam traps give unbiased positives; analysts label new attack types.
4. **Noise:** newsletters reported as spam → personalize (per-user threshold shift), don't label globally.
5. **Evaluation:** recall at fixed FPR per slice; **time-based split** (future campaigns); split by campaign to avoid near-duplicate leakage. Online: rescue rate (FP proxy), report rate (FN proxy).

| Level | Probe | Answer |
|---|---|---|
| 1 | Why not maximize accuracy? | Classes are imbalanced, and error costs are asymmetric. |
| 2 | How do you measure FPR online when users rarely check spam? | Rescue rate + sampled audits of the spam folder + sender complaints. |
| 3 | A big campaign dominates training data. | Sample per campaign, not per message; dedup near-copies. |

**60-second answer:** "Error costs are asymmetric, so I set per-class thresholds to maximize recall at a very low false-positive rate on a time-split holdout, with slices. Labels come from aggregated reports weighted by reporter reliability, plus spam traps and analysts. Noisy per-user preferences become personalization, not global labels. Online, I track rescue and report rates and audit samples of the spam folder."

### Deep dive 2: adversarial adaptation
**Derive:**
1. **Obfuscation:** typos, look-alike characters, invisible characters → a character-aware robust vectorizer + adversarial augmentation during training.
2. **Campaigns:** near-duplicate fingerprints (e.g. MinHash over shingles) cluster copies; once a few copies are confirmed, act on the whole cluster within minutes.
3. **Reputation:** streaming aggregation of reports, volume spikes and authentication failures per IP / domain / sender → scores updated within minutes, with decay over time.
4. **Defense in depth:** independent layers (authentication, reputation, content, URL, sandbox), so evading one isn't enough.
5. **Cadence:** frequent retrains; shadow → canary; red-team with generated evasive variants.
6. **Attacks on feedback:** fake "not spam" votes → weight by reporter reputation, rate-limit.

| Level | Probe | Answer |
|---|---|---|
| 1 | How fast can you react to a new campaign? | Minutes: report aggregation + cluster blocking, before any retrain. |
| 2 | A compromised legitimate account sends phishing. | Authentication passes; use content, URL and behavior change (volume spikes). |
| 3 | Spammers probe your filter with test sends. | Rate limits on new senders, delayed or noisy feedback, campaign-level detection. |

**60-second answer:** "Spammers adapt in hours, so I don't rely on one model. A robust character-aware text model handles obfuscation. Campaign clustering lets a few confirmations block thousands of copies within minutes. Streaming reputation reacts to complaints and volume spikes. Independent layers mean one evasion isn't enough. Models retrain frequently through shadow and canary, and feedback is protected against poisoning."

**Fundamentals they may pivot to:** precision/recall vs FPR · ROC vs PR curves · MinHash / LSH · class imbalance · cost-sensitive thresholds · concept drift.
