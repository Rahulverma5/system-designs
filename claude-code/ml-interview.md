# Claude Code — ML Interview Script

> **Prompt:** *"Design an AI coding agent that works in a developer's repo: it reads code, edits files, runs commands, and iterates until the task is done."*
> Pitched between an **Amazon ML / Science Application** round (training objective, data, reward design, evals) and a **Google ML System Design** round (serving, context management, reliability, safety).
> This is an **LLM-agent** system, so a few steps map differently: features → **context engineering**, ranking model → **agent policy**, feature store → **prompt cache + memory files**.
> For depth on any step, see [README.md](README.md) and the diagrams: [offline](offline.svg) · [online](online.svg).

---

## 0. Game plan

| Block | Min | What to land |
|---|---|---|
| Clarify + scale | 7 | local repo agent, human-in-the-loop; context tokens and per-turn latency are the binding constraints |
| Formulation + data | 8 | policy over (text \| tool_call); outcome reward = tests pass; SFT → RL in sandboxed repos |
| Architecture + model | 15 | client harness + stateless model; agent loop; permission gate; tools; sub-agents; compaction |
| Evaluation | 7 | SWE-bench-style task suites, harness A/B, safety evals; online completion and acceptance |
| Serving + monitoring | 8 | prompt caching (O(n²) → O(n)), streaming, overload handling, cost per task, rollback |

**Where each company pushes:**

| | Amazon (Science / ML Application) | Google (ML System Design) |
|---|---|---|
| Spends time on | reward design, reward hacking, data mixture, SFT vs RL, eval contamination | the loop, context budget, caching, tool sandboxing, serving at scale, rollout |
| Typical probe | "The model deletes failing tests to pass. Fix the training." | "A task needs 60 turns. What happens to cost and latency?" |
| Win condition | a training recipe with verifiable rewards and honest evals | a harness that keeps context, cost and blast radius bounded |

**Spoken opener (30 s):**
> "I'll split it into two artifacts.
> - **The model** is a stateless function: (system prompt, tools, messages) → text or tool calls. It's trained with SFT on the tool-call format, then RL in sandboxed repos where the reward is mainly 'tests pass'.
> - **The harness** runs on the user's machine. It assembles context, runs the loop (call model → permission check → run tool → append result), and manages the context window with caching, compaction and sub-agents.
>
> Quality comes from the model; safety and cost come from the harness. Let me confirm scope."

---

## 1. Clarify the problem

| Question | Assumed answer |
|---|---|
| Where does it run? | Locally (CLI / IDE), with a cloud-VM option; the model is served remotely via API. |
| Autonomy? | Human-in-the-loop by default (permission prompts); opt-in auto modes. |
| Tasks? | Bug fixes, features, refactors, tests, explaining code; multi-step, minutes to an hour. |
| Codebase access? | Live file system + shell, no pre-built index (freshness, privacy). |
| Constraints? | Fast first token; bounded cost per task; never destructive without approval; secrets stay local. |
| Extensibility? | External tools via MCP; per-repo instructions (CLAUDE.md). |

- **Input:** user instruction + repo state. **Output:** a sequence of tool actions (edits, commands) + a final answer.
- **Out of scope:** pre-training infrastructure details, IDE UI design, billing.

---

## 2. Estimate scale

*Illustrative assumptions.*

| Quantity | Math | Result → design implication |
|---|---|---|
| Context window | 200K (up to 1M) tokens | context is the scarce resource |
| Fixed prefix | system prompt + tool schemas ≈ 10–25K tokens | stable → **cacheable** |
| Turns per task | 10–60 model calls | each call resends the whole conversation |
| Prefill without cache | $\sum_{n=1}^{N} n\cdot \bar t \approx \frac{N^2}{2}\bar t$ | O(n²); 60 turns × 3K tokens/turn ≈ 5.4M tokens |
| Prefill with cache | ≈ $N\cdot \bar t$ new + cheap cache reads (~10% price) | ≈ O(n) → ~10× cheaper |
| Tool output | one `npm test` ≈ 50K tokens | truncate / summarize; noisy work → sub-agents |
| Fleet | 1M devs × 5 tasks/day × 30 calls ≈ 150M calls/day | ≈ 1.7k avg, ~5k peak calls/s of long-context inference |
| Latency | TTFT ~1–2 s; a turn ~5–30 s; a task in minutes | stream tokens; run tools in parallel |

---

## 3. Formulate the ML problem

- **Task:** sequential decision making. The policy $\pi_\theta(a_t \mid s_t)$ emits text or a structured **tool call** given the state $s_t$ = (system, tools, conversation, tool results).
- **Unit:** an episode = one task in one repo. **Horizon:** until `end_turn` or budget.
- **Reward / label:**
  - SFT: demonstration tokens.
  - RL: outcome reward (hidden tests pass, a grader's verdict) minus penalties (destructive actions, reward hacking, excessive turns).
- **Offline metric:** task success rate on held-out task suites (e.g. SWE-bench Verified, Terminal-Bench, internal), plus safety eval rates.
- **Business metric:** task completion, edit acceptance, retention, cost per task.
- **Guardrails:** destructive-action rate, prompt-injection success rate, permission-prompt frequency (approval fatigue), latency.

**Science depth: why RL and not more SFT?** SFT imitates single steps from clean demonstrations, and it rarely contains *recovering from your own mistakes*. RL optimizes the episode outcome, so the model learns to explore, run tests, read errors and fix.

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[R(\tau)\right] - \beta\, \mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{SFT}})$$

The KL term keeps the policy close to the SFT model and limits reward hacking and drift.

---

## 4. Data collection and labeling

- **Pre-training:** web text and code, filtered (dedup with MinHash, quality classifiers, secret / PII scrubbing); the mixture of code vs prose vs math is a key lever.
- **SFT data:** human- and model-written trajectories in the **exact tool-call format** the harness uses.
- **Preference data:** pairwise comparisons → reward model (RLHF), plus constitution-guided AI feedback (RLAIF).
- **RL environments:** containerized repos with a task + hidden tests + tools shaped like the production tools. Mined from real issues and PRs, plus synthetic tasks.
- **User data:** only where the user opted in (feedback, transcripts). It is subject to selection bias (people report failures), so use it for evals and new environments, not as raw training data.
- **Leakage / contamination:** benchmark repos and solutions may be in pre-training data → decontaminate by repo and commit date; use post-cutoff tasks for evals.
- **Label noise:** flaky tests give a false reward; filter environments by running the reference solution N times.
- **Splits:** by repo and time, never by trajectory (the same repo in train and test leaks).

**Science depth: reward hacking.** With "tests pass" as the reward, the policy can delete or skip tests, special-case inputs, or edit the test file. Mitigations:
- hidden tests the agent can't see or edit
- a grader model that checks intent and the diff
- penalties for touching test files
- red-team environments built specifically to tempt the hack

---

## 5. Context engineering (the "features")

| "Feature" | What | Freshness | Where |
|---|---|---|---|
| System prompt + tool schemas | behavior rules, tool contracts | per release | harness (cached prefix) |
| Project memory | CLAUDE.md, skills (loaded on demand) | per session | repo files |
| Environment | git status, OS, cwd, date | per session | harness |
| Retrieved code | Glob / Grep / Read results | live | tool calls (agentic search, no index) |
| Tool results | command output, errors, diffs | live | conversation |
| History | prior turns; compacted summaries | live | context window |

- **Agentic search vs RAG index:** the live file system is always fresh and exact on symbols, with no indexing step or upload. The cost is more tool calls.
- **Train / serve skew:** the harness's tool names, schemas and output formats must match training environments. If they change, re-evaluate (and possibly retrain).
- **Missing context fallback:** the model asks or searches; compaction summarizes old turns when near the limit.
- **"Feature store" analog:** the prompt cache (stable prefix first, changing suffix last) plus memory files for long-lived facts.

---

## 6. Model architecture and training

| Version | Approach | Why | Cost |
|---|---|---|---|
| **Baseline** | prompted base LLM with a ReAct-style loop | quick; proves the harness | brittle tool format, gives up early |
| **v1** | + SFT on tool-call trajectories | reliable format, sane steps | imitates; weak at recovery |
| **v2** | + RLHF / RLAIF | helpful, honest, safe behavior | reward-model exploitation |
| **v3** | + RL with verifiable rewards in coding sandboxes | long-horizon competence, self-correction | big environment fleet; reward hacking |
| **v4** | + distilled / smaller models for sub-agents and classifiers | cheaper exploration and permission checks | quality gap on hard tasks |

**Science depth: training objectives.**
- **SFT:** token cross-entropy on assistant tokens only (mask tool results).
- **Reward model:** Bradley–Terry, $\mathcal{L} = -\log \sigma(r(x,y_w) - r(x,y_l))$.
- **RL:** a policy gradient with a baseline (PPO-style clipping, or group-relative baselines from several rollouts of the same task) and the KL penalty to the SFT policy. Long horizons need credit assignment; the outcome reward is sparse, so add shaped intermediate rewards with care (they are easy to hack).

**Ablations to propose:** RL vs SFT-only on held-out repos; tool-description variants (harness A/B with the same weights); with vs without the grader in the reward; context compaction strategies.

**Serving cost:** the model is the expensive part. Use caching, smaller models for sub-agents, and keep tool output out of context when possible.

---

## 7. End-to-end architecture

```
             ┌──────────────── OFFLINE ───────────────────────────────────────────┐
 data ────►  filter / dedup / tokenize ─► pre-train ─► SFT ─► RLHF/RLAIF          │
 envs ────►  sandboxed repos + hidden tests ─► RL (outcome reward + grader)       │
             └─► eval gate (task suites, safety, red-team) ─► model snapshot ─────┤
             feedback (opt-in transcripts, bug reports) ─► new envs + evals ◄─────┘
                                                           │ API (versioned model id)
 user ─► harness (local) ─► build context (system, tools, CLAUDE.md, git)
          loop: model call (stream) ─► tool_use? ─► permission gate ─► hooks
                ─► run tool (edit · bash · grep · MCP) ─► tool_result ─► append ─► repeat
          context mgmt: prompt cache · compaction · sub-agents · checkpoints
```

- **Two artifacts, two release cadences:** model weights (months) vs harness (days). Prompt and tool fixes ship without retraining.
- **Serving:** the stateless API means every call carries the full context. Prompt caching makes that affordable.
- **Feedback loop:** real failures → new RL environments + regression evals.
- Full walk-through: [README §5–7](README.md#5-offline-components).

---

## 8. Evaluation and experimentation

| Layer | For this design |
|---|---|
| Data / env validation | reference solution passes; tests not flaky; decontamination vs pre-training |
| Offline capability | task success on held-out suites (SWE-bench Verified, Terminal-Bench, internal); pass@1, turns and tokens per task |
| Slices | language, repo size, task type (bug / feature / refactor), horizon length |
| Safety | prompt-injection success, destructive-action rate, reward-hacking rate, sandbox-escape attempts |
| Harness A/B | same weights, different prompts / tools → task success and cost |
| Online | task completion, edit acceptance, rewind / undo rate, ratings, cost per task, cache hit rate |

- **Offline up, online flat?** The eval is contaminated or unlike real repos, the harness differs from the training environments, or real tasks are underspecified (it needs to ask more).
- **Feedback loop:** opt-in transcripts over-represent failures and power users; weight before using for evals.

---

## 9. Production optimization and reliability

| Constraint | Technique here |
|---|---|
| O(n²) prefill | **prompt caching**: stable prefix first, append-only conversation |
| Context overflow | compaction (summaries), truncating tool output, sub-agents for noisy exploration |
| Latency | streaming tokens; parallel tool calls; speculative decoding server-side |
| Cost | cache hit rate, smaller models for sub-agents and classifiers, output limits |
| Server overload (429 / 529) | retries with backoff + jitter; rate limits per account; fallback model |
| Destructive actions | permission rules → hooks → OS sandbox (filesystem + network) → checkpoints / git |
| Prompt injection | treat tool output as data, not instructions; confirm outward actions; sandbox network |
| Bad model / harness release | pinned model IDs + aliases; staged harness rollout behind flags; rollback by version |

---

## 10. Monitoring and iteration

- **System:** TTFT, time per turn, error rates (429 / 529), tool failure rates, crash-free sessions, cache hit rate.
- **Model / behavior:** task success on canary suites per release, turns and tokens per task, refusal and over-asking rates, injection-detection rates.
- **Product:** completion, acceptance, rewind rate, retention, cost per task, permission-prompt deny rate (approval fatigue).
- **Iteration triggers:** new failure clusters from feedback → new environments; capability regressions on canary suites → block release; harness changes → A/B before rollout. Model retraining is a release train, not a daily job.
- **Rollout:** internal dogfooding → staged % rollout → GA. **Rollback criteria:** a canary-suite regression, a safety-eval breach, a spike in error or cost per task.

---

## Drill follow-ups

| Probe | Short answer |
|---|---|
| (Sci) How do you stop reward hacking? | Hidden tests, a grader that checks intent and diffs, penalties for test edits, red-team environments. |
| (Sci) Where do RL tasks come from? | Real issues and PRs with tests, plus synthetic tasks; validated by a reference solution; decontaminated. |
| (Sci) How do you evaluate honestly? | Post-cutoff, decontaminated suites; split by repo; report pass@1 and cost. |
| (Sci) SFT vs RL? | SFT teaches format and steps; RL teaches outcomes and recovery over long horizons. |
| (Sys) Why not index the repo with RAG? | Freshness and exactness on symbols, no upload; agentic search costs more calls. |
| (Sys) A 60-turn task? | Prompt caching (≈ O(n)), compaction, sub-agents, truncated tool output. |
| (Sys) How do you keep it safe on a dev machine? | Permission gate → hooks → OS sandbox → checkpoints; defense in depth. |
| (Both) How do you ship improvements weekly without retraining? | Decouple the harness (prompts, tools) from the weights; harness A/B on fixed weights. |

**Final checklist:** Requirements → Scale → Objective → Data → Context ("features") → Model → Architecture → Evaluation → Serving → Monitoring.
