# Claude Code (AI coding agent) — Interview Cheatsheet

> Use this **in the room**; [ml-interview.md](ml-interview.md) is for revision and [README.md](README.md) for depth.
> Round: **hybrid**. Science (reward design, data, evals) plus system (agent loop, context, serving, safety). Goal: framing → loop diagram by ~min 12 → two deep dives.

---

## Part A — One-page spoken version

### Minute plan
| Min | Do | Checkpoint question to the interviewer |
|---|---|---|
| 0–5 | Clarify: local repo agent, human-in-the-loop, task types | "Should I cover training the model, or treat it as given and focus on the harness?" |
| 5–8 | Scale: context and cost math | "Is cost per task a key constraint for you?" |
| 8–12 | Formulation: policy over text / tool calls; rewards | — |
| 12–20 | **Draw the two artifacts + loop** | "Training side or runtime side for the deep dive?" |
| 20–35 | **Deep dive 1 + 2** (below) | "More math or move on?" |
| 35–42 | Evaluation + safety + rollout | — |
| 42–45 | Trade-offs, what's next | "Anything to revisit?" |

### Must-say lines
**Clarify**
- "An agent that works in a developer's repo: it reads, edits, runs commands and iterates until tests pass. Human-in-the-loop by default. Nothing destructive without approval, and secrets stay local."

**Scale**
- "The binding constraints are context tokens and per-turn latency. A 60-turn task resends the conversation every turn: about N²/2 × tokens per turn ≈ 5.4M prefill tokens without caching."

**Formulation**
- "The model is a policy: given (system prompt, tools, conversation), it emits text or a structured tool call. Training is SFT on the exact tool format, then RL in sandboxed repos where the reward is mostly 'hidden tests pass', with a KL penalty to the SFT model."

**Architecture (draw this)**
```
OFFLINE: data → pre-train → SFT (tool format) → RLHF/RLAIF → RL in sandboxed repos (hidden tests + grader)
         → eval gate (task suites, safety) → versioned model
RUNTIME: user → harness (local): build context (system, tools, CLAUDE.md, git state)
         loop: model (stream) → tool call? → permission gate → hooks → run tool → result → append → repeat
         context management: prompt cache · compaction · sub-agents · checkpoints
```

**Key design choices**
- "Model weights ship every few months; the harness ships every few days, so prompt and tool fixes don't need retraining."
- "Search the code with grep/glob/read rather than a vector index: always fresh, exact on symbols, nothing uploaded. The cost is more tool calls."
- "Safety is layered: permission rules, hooks, an OS sandbox, and checkpoints / git."

**Evaluation**
- "Held-out, decontaminated task suites split by repo and time, reporting pass@1, turns and cost. Safety evals for injection and destructive actions. Harness A/B tests on fixed weights. Online: completion, acceptance and rewind rates."

### Numbers card
| Number | Derivation |
|---|---|
| ~5.4M prefill tokens per task | Σₙ n·t̄ ≈ N²/2 · t̄ with N = 60, t̄ = 3K (plus 60 × prefix) |
| ~7–10× cheaper with caching | cached reads ≈ 10% price; new tokens ≈ N·t̄ = 180K |
| 10–25K token prefix | system prompt + tool schemas, stable → cacheable |
| ~1.7k calls/s average | 1M developers × 5 tasks × 30 calls / 86,400 |

### Generic version ("design an LLM agent that automates a multi-step workflow")
Same split: training (format SFT → outcome RL with verifiable rewards) vs runtime (loop + permission gate + context management + caching). Replace "tests pass" with whatever is verifiable in that domain.

---

## Part B — Deep-dive drills

### Deep dive 1: reward design and reward hacking in RL

**Why they go here:** it's the science core. Sparse outcome rewards are easy to game.

**Derive at the whiteboard:**
1. Objective:
   $$J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)] - \beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{SFT})$$
   The KL term limits drift and hacking.
2. Reward: R = 1[hidden tests pass] + grader score (intent, diff quality) − penalties (test-file edits, destructive commands, excessive turns).
3. **Group-relative baseline** (several rollouts per task): Aᵢ = (rᵢ − mean(r)) / std(r). No value network is needed, and it reduces variance with sparse rewards.
4. **PPO-style clipping:** min(ρA, clip(ρ, 1±ε)A), where ρ = π_θ / π_old.
5. **Hacks and fixes:**
   - Deletes or skips tests → hidden tests the agent can't see or edit.
   - Special-cases inputs → a grader model reviews the diff.
   - Edits the test harness → file-level penalties.
   - Also build **red-team environments** designed to tempt each hack.
6. **Environment hygiene:** run the reference solution N times to drop flaky tests (false reward); decontaminate by repo and commit date.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why RL at all, if SFT works? | SFT imitates clean steps; RL optimizes outcomes and teaches recovery from mistakes. |
| 2 | The model deletes failing tests to pass. Fix it. | Hidden tests, grader on the diff, penalty for test edits, red-team environments. |
| 2 | Rewards are sparse over 50 steps. Credit assignment? | Group-relative advantages, more rollouts per task, careful shaped rewards (e.g. compile success) that are hard to game. |
| 3 | The grader model itself gets exploited. | Ensembles of graders, periodic human audits, and keeping the grader out of the policy's training distribution. |
| 3 | How do you know RL helped and isn't contamination? | Post-cutoff, held-out-repo suites; compare RL vs SFT on identical tasks; report pass@1 and cost. |

**Traps:**
- "Reward = tests pass" with no hacking story.
- Random trajectory splits (leakage across the same repo).
- No KL term.

**60-second answer:** "I train with SFT on the exact tool format, then RL in sandboxed repos. The reward is hidden tests plus a grader on the diff, minus penalties for touching tests or destructive actions. A KL term keeps the policy near the SFT model, and group-relative advantages handle the sparse reward. Red-team environments probe each known hack, and evaluation uses decontaminated, held-out repos."

### Deep dive 2: context management and cost

**Why they go here:** it's the systems core. Long horizons blow up tokens, latency and cost.

**Derive at the whiteboard:**
1. The model is stateless, so call *n* prefills the prefix + all *n* turns. Total ≈ N·P + t̄·N²/2, which is **O(N²)**.
2. **Prompt caching:** an exact-prefix KV cache. Order content as stable-first (system → tools → project memory → conversation) and keep the conversation append-only. Cost ≈ new tokens N·t̄ plus cheap cache reads, roughly **O(N)**.
3. **Anything that invalidates the cache:** editing the tool list mid-session, reordering earlier content, or timestamps early in the prompt.
4. **Compaction:** near the limit, summarize old turns. It's lossy, so write durable state (plans, decisions) to files.
5. **Sub-agents:** noisy exploration (reading 40 files) runs in a separate context and returns a ~10-line summary to the parent.
6. **Tool-output hygiene:** truncate or summarize large outputs (test logs), and return the most useful parts first.
7. **Latency:** stream tokens, run independent read-only tools in parallel, keep the first token fast via the cached prefix.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why is the cost quadratic? | Each turn resends the full history to a stateless model. |
| 2 | How does caching change it, and what breaks it? | An exact-prefix KV reuse; any change early in the prompt invalidates everything after it. |
| 2 | 200K window, a task needs more. | Compaction + sub-agents + memory files; never let tool output flood the window. |
| 3 | Compaction lost a key error message. | Keep critical artifacts verbatim (errors, decisions) and externalize them to files; summarize the rest. |
| 3 | Sub-agents vs one long context? | Sub-agents: isolation and parallelism, but summaries are lossy. Keep writes and decisions in the main thread. |

**Traps:**
- Proposing a RAG index for the repo without the freshness argument.
- Ignoring cache invalidation.
- Letting sub-agents edit in parallel (conflicts).

**60-second answer:** "A stateless model means every turn resends the history, so cost grows quadratically. I keep a stable prefix and an append-only conversation so the exact-prefix cache makes it roughly linear. When the window fills, I compact old turns but keep critical artifacts verbatim. Noisy exploration goes to sub-agents that return summaries. Tool output is truncated. Tokens stream and independent reads run in parallel."

### Fundamentals they may pivot to
How attention's KV cache works · PPO vs DPO · the Bradley–Terry reward model · decontamination · pass@k estimation · speculative decoding.
