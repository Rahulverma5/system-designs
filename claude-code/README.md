# Claude Code — System Design

> AI coding agent that runs in your terminal, IDE, desktop app, or the web. It reads your codebase, edits files, runs commands, and iterates until the task is done.
> Status: as of Nov 2026. Harness details come from public docs and observed behavior. Training and serving internals are **labeled assumptions** (see [Facts vs assumptions](#13-facts-vs-assumptions)).
> **Interview script:** [ml-interview.md](ml-interview.md) is the 10-step version for Amazon ML/science application and Google ML system design rounds.

| Offline: training & release | Online: agent runtime |
|---|---|
| ![offline](offline.svg) | ![online](online.svg) |

---

## Contents
1. [30-second summary](#1-30-second-summary)
2. [Requirements](#2-requirements)
3. [Scale & constraints](#3-scale--constraints-back-of-envelope)
4. [High-level architecture](#4-high-level-architecture)
5. [Offline components (A–G)](#5-offline-components)
6. [Online components](#6-online-components)
7. [Request walkthrough (1–9)](#7-request-walkthrough-steps-19)
8. [Key design decisions & trade-offs](#8-key-design-decisions--trade-offs)
9. [Failure modes & mitigations](#9-failure-modes--mitigations)
10. [Metrics & evaluation](#10-metrics--evaluation)
11. [How it would scale / evolve](#11-how-it-would-scale--evolve)
12. [Likely interview questions](#12-likely-interview-questions)
13. [Facts vs assumptions](#13-facts-vs-assumptions)
14. [References](#14-references)

---

## 1. 30-second summary

**Spoken version:**
> "Claude Code is a thin client-side harness around a stateless LLM. The harness assembles context (system prompt, tool schemas, CLAUDE.md, git state) and calls the Messages API with streaming. The model replies with text or `tool_use` blocks. Each tool call passes a permission gate and user-defined hooks, runs locally (file edits, shell, search, MCP), and its result is appended to the conversation. The loop repeats until the model returns `end_turn`. Quality comes from the model, which is RL-trained in sandboxed coding environments with the same kind of tools. Safety comes from permissions, hooks, and an OS sandbox. Cost and latency stay manageable through prompt caching, context compaction, and sub-agents."

**Three things to remember:**
1. **Model = stateless function.** `(system, tools, messages) → (text | tool_use)`. Everything else is the harness.
2. **Agent loop.** `while stop_reason == "tool_use": run tools → append results → call again`.
3. **Context is the scarce resource.** Most design choices (sub-agents, compaction, on-demand skills, caching) exist to manage it.

---

## 2. Requirements

### Functional
| # | Requirement | Where it lives |
|---|---|---|
| F1 | Understand a codebase without manual setup | Agentic search tools (Glob/Grep/Read), CLAUDE.md |
| F2 | Edit files safely and precisely | Edit/Write tools, read-before-edit, checkpoints |
| F3 | Run commands (tests, builds, git) and react to output | Bash tool, persistent shell |
| F4 | Multi-step autonomous work | Agent loop, TodoWrite, sub-agents |
| F5 | Extend to external systems (GitHub, Jira, DBs) | MCP clients |
| F6 | Customize behavior per user, team, project | CLAUDE.md, settings.json, skills, hooks, plugins |
| F7 | Multiple surfaces (CLI, IDE, desktop, web, CI) | Shared harness core, surface adapters |
| F8 | Resume and undo | JSONL transcripts, checkpoints, `/rewind` |

### Non-functional
| Property | Target / approach |
|---|---|
| **Safety** | The model never acts without a policy decision: permission rules, modes, hooks, OS sandbox |
| **Latency** | First token fast (streaming); tool calls in parallel; prompt cache cuts re-processing |
| **Cost** | Prompt caching, compaction, smaller models for sub-agents |
| **Privacy** | Code stays local except what is sent in prompts; enterprise routing via Bedrock / Vertex AI / Foundry |
| **Reliability** | Retries with backoff on 429/529, model fallback, resumable sessions |
| **Extensibility** | Standard protocol (MCP) plus file-based config (skills, agents, commands, hooks) |
| **Determinism where needed** | Hooks and permission rules are code, not prompts |

---

## 3. Scale & constraints (back-of-envelope)

*Numbers are illustrative assumptions for interview reasoning, not published figures.*

- **Context window:** 200K tokens typical, up to 1M on some models.
- **System prompt + tool schemas:** ~10–25K tokens, stable across turns. This is the cached prefix.
- **A typical task:** 10–60 model calls (turns). Each call re-sends the whole conversation.
  - Without caching, turn *n* re-processes all *n−1* earlier turns, so total input tokens grow **O(n²)**.
  - With prompt caching, the unchanged prefix is read from cache. Cache reads cost ~10% of base input price, so the effective cost is close to **O(n)** in new tokens.
- **Tool output:** a single `npm test` can produce 50K+ tokens. This is why output is truncated or summarized and noisy exploration goes to sub-agents.
- **Concurrency:** one user ↔ one loop, but a loop can run several sub-agents and parallel tool calls.
- **Server side:** millions of developers × dozens of calls per task means an inference fleet at very large scale. Rate limits per account protect it; 529 means overloaded.

**Interview takeaway:** the binding constraints are **context tokens** and **per-turn latency**, not CPU on the client.

---

## 4. High-level architecture

Two separately versioned artifacts:

| Artifact | Ships | Contains |
|---|---|---|
| **Model** (e.g. `claude-opus-5-5`) | every few months | Weights trained to use tools, served via API |
| **Harness** (Claude Code) | several times a week | System prompt, tool schemas + implementations, permission engine, hooks, UI |

```
User ─► Surface ─► Harness ───────────── HTTPS + SSE ───────────► Claude API (model)
                     │  ▲                                              │
                     │  └────────── text / thinking / tool_use ◄───────┘
                     ▼
         Permission gate ─► Hooks ─► Tool executor ─► Local machine / MCP / Web
                     ▲                                     │
                     └──────────── tool_result ◄───────────┘
```

---

## 5. Offline components

### A. Data sources
- **What:** public web text, public and licensed code, documentation and Q&A, human-written demonstrations and preference labels, synthetic data, and user data **only where the user opted in**. Consumer plans let users choose; API and commercial data is not used for training by default.
- **Why:** coding ability mostly comes from code and technical prose. Behavior (helpfulness, honesty, safety) comes from human and AI feedback.
- **Benefit:** broad language and API knowledge, so the model knows `pytest`, React, Terraform, and so on without retrieval.
- **Trade-off:** knowledge has a cutoff date, so the agent needs WebFetch/WebSearch and MCP for fresh information.
- **Interview follow-up:** *"How do you avoid training on secrets or licensed code?"* → filtering (next stage), licensing agreements, opt-in controls.

### B. Data pipeline
- **What:** deduplication (exact + near-duplicate, e.g. MinHash/LSH), quality classifiers, PII/secret scrubbing, tokenization into shards on object storage, mixture weighting.
- **Why:** duplicates waste compute and increase memorization and regurgitation. Low-quality text hurts reasoning. The **mixture** (share of code vs. prose vs. math) is a first-order lever on capability.
- **Benefit:** better model per FLOP and lower privacy risk.
- **Trade-off:** aggressive filtering can remove useful rare data (e.g. niche languages).

### C. Pre-training
- **What:** next-token prediction at large scale on accelerator clusters. Anthropic has publicly named AWS Trainium, Google TPUs and NVIDIA GPUs as compute partners. Uses data, tensor and pipeline parallelism with sharded optimizer state, frequent checkpoints, and loss-spike monitoring.
- **Why:** builds general knowledge and reasoning that later stages refine.
- **Benefit:** one base model serves every product.
- **Trade-off:** extremely expensive, so mistakes are costly. That is why checkpoints and early eval probes matter.

### D. Post-training *(most important stage for Claude Code)*
- **SFT:** demonstrations of good behavior, **including the tool-call format** (emit a JSON `tool_use` block, then read the `tool_result`).
- **RLHF / RLAIF (Constitutional AI):** a reward model trained on preference pairs; AI feedback guided by a written constitution.
- **RL in coding sandboxes:** the model gets a container with a repo, tests and tools (Bash, Edit, Read, Grep style). The reward is *tests pass* or a grader's verdict. This teaches long-horizon behavior: explore, hypothesize, edit, run, read the error, fix.
- **Behavior tuning:** ask before destructive actions, be honest about failures, and do not **reward hack** (e.g. deleting a failing test to make the suite pass).
- **Why:** this turns a text predictor into an **agent**. Training on tools shaped like the harness tools means the runtime behavior matches what the model learned.
- **Benefit:** much higher task-completion rate. Verifiable rewards (tests) scale better than human labels.
- **Trade-off:** reward hacking risk, so you need graders that check intent and not just test status, plus red-teaming.
- **Interview follow-up:** *"Why RL rather than more SFT?"* → SFT imitates single steps; RL optimizes outcomes over many steps, including recovering from your own mistakes, which is rare in demonstration data.

### E. Eval & safety gate
- **Capability evals:** SWE-bench Verified (real GitHub issues), Terminal-Bench (terminal tasks), internal suites.
- **Responsible Scaling Policy (RSP) / AI Safety Level (ASL) evals:** thresholds for dangerous capabilities (cyber, bio) that trigger stronger safeguards.
- **Red-teaming:** prompt injection (an agent reading web pages and files is exposed to it), misuse, sabotage, reward hacking.
- **Harness evals:** the same model with a new system prompt or tool description, A/B tested on agent task suites.
- **Go / no-go:** a ship decision and a published system card.
- **Why:** an agent with shell access has a higher blast radius than a chatbot.
- **Benefit:** regressions are caught before users see them; a failed gate loops back to post-training.

### F. Release
- **Model snapshot:** a pinned ID (`claude-opus-5-5`) plus aliases, deployed to the Anthropic API, Bedrock, Vertex AI and Foundry.
- **Harness build:** a new Claude Code version with prompt and tool changes and features, rolled out in stages behind feature flags.
- **Production monitoring:** latency, error rates, 529 overloads, cost.
- **Why decouple:** prompt and tool fixes ship daily without retraining. Switching models is a configuration change.

### G. Feedback loop
- **Signals:** `/feedback` and bug reports, ratings, opt-in transcripts, operational telemetry, heavy internal dogfooding.
- **Outputs:** new RL environments built from real failures, new regression evals, harness fixes.
- **Why:** real-world failures are the highest-value training and eval data. This is the data flywheel.

---

## 6. Online components

For each component: **What it does → How it works → Why this design → Benefit → Trade-offs → Interview angle.**

### 6.1 Surfaces (CLI, IDE, Desktop, Web, Headless/SDK)
- **What:** entry points that all drive the **same harness core**.
- **How:**
  - **CLI:** a Node.js app with a React-based terminal UI (Ink).
  - **IDE extensions (VS Code, JetBrains):** pass the editor selection, open files and diagnostics in as context, and show diffs inline.
  - **Desktop app:** a GUI for running several sessions.
  - **Web (claude.ai/code):** runs the harness in an Anthropic-managed VM with the repo cloned from GitHub.
  - **Headless:** `claude -p "…"` with JSON or streamed output, the **Agent SDK** for building custom agents on the same loop, and GitHub Actions for CI.
- **Why:** one engine means one set of behaviors, bugs and tests. Surfaces are thin adapters.
- **Benefit:** consistent behavior everywhere; the SDK lets others build agents on a proven loop.
- **Trade-off:** surface-specific UX (e.g. inline diffs) has to be bridged into a shared abstraction.
- **Interview angle:** *"Why run the agent client-side instead of fully server-side?"* → The code, credentials, toolchain and dev environment are on the user's machine. Running locally avoids uploading the repo, works with private networks, and lets tools run with the user's real environment. The web version moves the whole machine to the cloud rather than splitting the agent.

### 6.2 Cloud VM (web sessions)
- **What:** an ephemeral sandbox per session. It clones the repo, runs the same harness, applies a network allowlist through a proxy, and produces a branch or PR.
- **Why:** lets you run long tasks asynchronously and in parallel without your laptop. It is also safe to grant broad permissions inside a throwaway VM.
- **Benefit:** fire-and-forget tasks from phone or browser; a session can be handed off ("teleported") to the local CLI.
- **Trade-off:** setup cost (installing dependencies each session), and no access to local-only resources.

### 6.3 Input handler
- **What:** parses user input before anything reaches the model.
- **How:**
  - `/commands` such as `/compact`, `/clear`, `/model` and `/rewind` run locally. Custom commands and skills are invocable too.
  - `@file` mentions inline file contents.
  - `!cmd` runs a shell command directly and adds its output to context.
  - Images are pasted or dragged in.
- **Why:** some intents don't need the model at all, which saves tokens and latency. Explicit `@file` lets users steer context precisely.
- **Benefit:** fast control actions; user-steered context.

### 6.4 Context (loaded at startup)
- **What:** everything the model must know that is not in the conversation.
- **How:**
  - **CLAUDE.md hierarchy:** managed (enterprise policy) › user (`~/.claude/CLAUDE.md`) › project (`./CLAUDE.md`, checked into git) › local. Files in subdirectories load when Claude works in that directory.
  - **Auto memory:** a `MEMORY.md` index of short pointers is loaded; topic files are read on demand.
  - **Skills:** only `name` + `description` from each `SKILL.md` frontmatter is loaded. The body and bundled files load when the skill is used (**progressive disclosure**).
  - **MCP servers:** tool schemas. When there are many tools, their definitions are **deferred** and found through a tool-search step instead of all being loaded.
  - **settings.json:** permissions, hooks, env vars, model.
  - **Environment:** cwd, OS, git branch and status, date.
- **Why:** the model is stateless, so the harness must re-supply project knowledge on every call. Progressive disclosure keeps the window free for the actual task.
- **Benefit:** project conventions ("use pnpm", "run `make test`") are followed without repeating them; teams share them through git.
- **Trade-offs:** every always-loaded token is paid for on every turn (mitigated by caching). An oversized CLAUDE.md dilutes attention, so it should stay concise.
- **Interview angle:** *"How do you personalize an LLM agent without fine-tuning?"* → hierarchical instruction files plus memory plus on-demand skills: **context engineering** rather than weight updates.

### 6.5 Agent (reasoning loop) — the core
- **What:** the control loop that turns model outputs into actions.
- **How:**
  1. Build the request: system prompt, tool schemas, message history, model, thinking budget.
  2. Stream the response over SSE: thinking, text, `tool_use` blocks.
  3. Parse every `tool_use` (id, name, JSON input).
  4. Dispatch: read-only calls may run **in parallel**; side-effecting calls run in order through the permission gate and hooks.
  5. Append each `tool_result` (matched by `tool_use_id`) to the history.
  6. If `stop_reason == "tool_use"` go back to step 1; if `end_turn`, finish.
  - Also: interrupt (Esc) aborts the stream; messages typed mid-run are queued into the next turn; `TodoWrite` keeps a visible plan for long tasks.
- **Why a simple loop:** the intelligence is in the model. A minimal, single-threaded main loop is easy to debug, easy to reason about for safety, and improves for free as models improve. This follows the "start with the simplest agent pattern" principle.
- **Benefit:** transparent (every step is visible), interruptible, model-agnostic.
- **Trade-offs:** sequential turns add latency (mitigated with parallel tool calls and sub-agents). Long tasks are bounded by context (mitigated with compaction).
- **Interview angle:** *"Why not a planner/executor multi-agent graph?"* → Rigid graphs break on unexpected situations, while a strong model with tools adapts. Add structure (sub-agents, plan mode) only where it measurably helps.

### 6.6 Claude API (model serving)
- **What:** the Messages API over HTTPS with server-sent-event streaming.
- **Sub-components:**
  - **Auth & routing:** OAuth for claude.ai subscriptions (Pro/Max/Team/Enterprise) or an API key. Enterprises can route through **Bedrock / Vertex AI / Foundry** for data residency, billing and compliance.
  - **Rate limits & metering:** per-account quotas. **429** = rate-limited; **529** = overloaded. The client retries with exponential backoff and may fall back to another model.
  - **Prompt cache:** caches the KV state of an **exact prefix**. Cache reads cost ~10% of base input price; writes cost more (≈1.25× for the 5-minute TTL, ≈2× for the 1-hour TTL). The harness orders content as *stable first* (system prompt → tools → CLAUDE.md → history) and places cache breakpoints.
  - **Inference fleet:** Opus / Sonnet / Haiku on GPU/TPU/Trainium; extended thinking; server-side tools such as web search.
- **Why:** one stable interface; streaming for UX; caching because agent loops resend the same prefix dozens of times.
- **Benefit:** large cost and latency reductions on long sessions; provider flexibility for enterprises.
- **Trade-off:** caching is exact-prefix, so **any change early in the prompt (e.g. editing a tool list mid-session) invalidates everything after it**. Prompt layout is therefore a performance concern.
- **Interview angle:** *"Why is prompt caching critical for agents specifically?"* → An agent re-sends a growing conversation N times, so without caching, cost and time-to-first-token grow quadratically.

### 6.7 Permission engine
- **What:** a policy decision for **every** tool call before it runs.
- **How:**
  - **Rules** in settings.json, for example `Bash(npm test:*)`, `Edit(src/**)`, `WebFetch(domain:docs.python.org)`.
  - **Precedence:** deny › ask › allow. Managed (enterprise) settings override user and project settings.
  - **Modes:**
    - `default`: asks for edits and shell commands; read-only tools are generally allowed.
    - `acceptEdits`: auto-approves file edits.
    - `plan`: read-only research and planning, with no edits.
    - `auto`: a safety classifier approves low-risk actions and escalates risky ones.
    - `bypassPermissions`: no prompts; only for isolated sandboxes or containers.
- **Why:** model output is **untrusted**. It can be wrong, or steered by prompt injection in a README, issue or web page. A human or a deterministic rule decides, never the model alone.
- **Benefit:** a dial from fully supervised to autonomous; teams enforce policy centrally.
- **Trade-offs:** too many prompts cause approval fatigue (people click yes without reading). Too few increases risk. Hence allowlists for safe commands, the auto mode, and the sandbox as a backstop.
- **Interview angle:** *"Permissions vs sandbox: why both?"* → Permissions decide *whether* an action runs. The sandbox limits *what an approved action can affect*. That is defense in depth, and the sandbox is what makes fewer prompts safe.

### 6.8 Hooks
- **What:** user-defined shell commands that run on lifecycle events.
- **Events:** `PreToolUse`, `PostToolUse`, `UserPromptSubmit`, `Stop`, `SubagentStop`, `SessionStart`, `SessionEnd`, `PreCompact`, `Notification`.
- **How:** configured in settings.json with a matcher (e.g. a tool-name regex). The hook gets event JSON on stdin and replies through its exit code or JSON on stdout. **Exit code 2 blocks** the action, and stderr is fed back to Claude so it can adapt.
- **Typical uses:**
  - Auto-format or lint after `Edit`.
  - Block writes to `.env` or `migrations/`.
  - Reject `rm -rf` and force-push.
  - Add context on prompt submit (e.g. the current ticket).
  - Run tests on `Stop` and make Claude continue if they fail.
  - Send a desktop notification when input is needed.
- **Why:** a CLAUDE.md instruction is a **request** the model may forget under pressure. A hook is a **guarantee**.
- **Benefit:** deterministic policy and automation without forking the harness.
- **Trade-offs:** hooks run arbitrary code with your privileges, so project hooks deserve review like any script. Slow hooks add latency to every tool call.

### 6.9 Tool executor & tools
- **What:** the model's hands. Each tool is a JSON-schema contract plus a local implementation.
- **Tools and the design choice behind each:**

| Tool | Does | Design choice / why |
|---|---|---|
| **Read** | Read file (line ranges), images, PDFs, notebooks | Line-numbered output gives the model precise anchors for edits |
| **Edit** | Exact string replacement | Needs a **prior Read** and a **unique match**, which prevents stale overwrites and ambiguous edits. Cheaper and more robust than regenerating whole files or applying fuzzy diffs |
| **Write** | Create or overwrite a file | Overwriting an existing file also needs a prior Read |
| **Glob** | Find files by pattern | Cheap structural discovery |
| **Grep** | ripgrep content search | Fast on large repos; respects .gitignore |
| **Bash** | Shell commands | Working directory persists; timeouts; background execution for long jobs; optional OS sandbox |
| **WebFetch** | URL → markdown → focused summary | Raw HTML is summarized before entering context |
| **WebSearch** | Live search (server-side) | Fresh information beyond the training cutoff |
| **TodoWrite** | Task checklist | Keeps long tasks on track; visible progress for the user |
| **Agent** | Spawn a sub-agent | Context isolation, parallelism |
| **Skill** | Load a skill's instructions | Progressive disclosure of procedures |
| **NotebookEdit** | Edit Jupyter cells | Cell-aware editing |
| **MCP tools** | `mcp__<server>__<tool>` | Third-party capabilities through a standard protocol |

- **Why agentic search instead of a vector index (RAG):**
  - **No stale index:** the code changes every minute while you work.
  - **No setup and no upload:** nothing is embedded or sent to an index server.
  - **Precise:** grep for exact symbols beats semantic similarity for code.
  - **Works on any repo immediately.**
  - *Trade-off:* more tool calls and tokens on very large or unfamiliar codebases. Mitigated by sub-agents (Explore) and CLAUDE.md pointers.
- **Interview angle:** *"How do you design tools for an LLM?"* → Few, composable, clearly described tools with helpful error messages; return high-signal output; make dangerous operations explicit; validate inputs; enforce invariants such as read-before-edit in code.

### 6.10 Sub-agents
- **What:** the Agent tool starts a **fresh loop** with its own context window, system prompt and tool allowlist. Only its **final summary** returns to the parent.
- **Types:**
  - Built-in: **Explore** (read-only codebase search), **Plan**, **general-purpose**.
  - Custom: Markdown files with frontmatter in `.claude/agents/` (project) or `~/.claude/agents/` (user), which can set the tools and the model.
- **How:** several can run **in parallel** or in the **background**. Sub-agents cannot spawn further sub-agents, which keeps the tree one level deep and bounded.
- **Why:** exploration is noisy. Reading 40 files to find one function would flood the main context. The sub-agent reads 40 files; the parent receives 10 lines.
- **Benefit:** a cleaner main context (better reasoning, less compaction), parallel speed, cheaper models for simple subtasks, least-privilege tool sets.
- **Trade-offs:** information is lost in summaries (the parent can't see what was skipped); extra cost; coordination overhead. Not worth it for small tasks.
- **Interview angle:** *"Multi-agent vs single agent?"* → Use sub-agents for **context isolation and parallel read-heavy work**. Keep **writes and decisions in one main thread** to avoid conflicting edits.

### 6.11 Memory / context window
- **What:** the conversation state, which is the agent's working memory.
- **Contents (illustrative):** system prompt + tools (cached prefix) │ CLAUDE.md + memory │ conversation │ tool results │ free space.
- **Mechanisms:**
  - **Truncation / offload:** huge tool outputs are cut or written to a file rather than inlined.
  - **Auto-compact:** near the limit, older history is **summarized** into a compact form. `/compact [focus]` does it manually. `PreCompact` hooks can intervene.
  - **`/clear`:** start fresh between unrelated tasks.
  - **Cache breakpoints:** keep the stable prefix stable.
- **Why:** model quality degrades with very long, noisy context ("context rot"), and every token costs money on every turn.
- **Benefit:** long sessions keep working; cost stays bounded.
- **Trade-offs:** summaries are lossy, so details (an exact error string, a decision's rationale) can be lost. Mitigations: write important state to files (plans, TODOs, CLAUDE.md, memory), which **externalizes memory**.
- **Interview angle:** *"How do you give an agent long-term memory?"* → Separate **working memory** (the context window, compacted) from **persistent memory** (files: CLAUDE.md, memory dir, notes) that is loaded selectively. Prefer files the user can read and edit over opaque vector stores.

### 6.12 Session store & checkpoints
- **What:** each session is appended as JSONL under `~/.claude/projects/<project>/`. **Checkpoints** snapshot files before Claude's edits.
- **How:** `--continue` resumes the latest session; `--resume` picks one. `/rewind` restores code and/or conversation to an earlier point.
- **Why:** long tasks get interrupted, and agents make mistakes. Cheap undo makes autonomy acceptable.
- **Benefit:** resumability, auditability (what exactly ran), and undo.
- **Trade-off:** checkpoints cover **file edits made through Claude's edit tools, not side effects of Bash commands** (database writes, deployments, deleted files). Git remains the real safety net.

### 6.13 Config & extensions
- **settings.json precedence:** managed (enterprise) › command-line flags › local project › shared project › user.
- **Extension points:**
  - **Skills:** procedures plus scripts.
  - **Custom slash commands.**
  - **Custom sub-agents.**
  - **Hooks.**
  - **MCP servers.**
  - **Plugins:** bundles of all of the above, distributed through marketplaces.
  - **Output styles** and the **status line.**
- **Why:** most customization is files, not code. That makes it versionable, reviewable and shareable via git.
- **Interview angle:** this is the **open/closed principle** for agents: a stable core, with extension through declarative config and standard protocols.

### 6.14 Local machine & OS sandbox
- **What:** where tools actually run: filesystem, shell, toolchain (git, gh, npm, pytest, docker), and local MCP servers as stdio subprocesses.
- **Sandbox:** **bubblewrap** (Linux) or **Seatbelt** (macOS) restricts file writes to the project and allowed paths. **Network** goes through a proxy with a domain allowlist.
- **Why:** it limits the blast radius of a bad or injected command even after approval. It also enables safe auto-approval inside the sandbox, which means fewer prompts.
- **Benefit:** autonomy and safety together; protection against data exfiltration through the network allowlist.
- **Trade-offs:** some tools break under restrictions (e.g. docker, or tools that need network access); needs per-project tuning.

### 6.15 MCP (Model Context Protocol)
- **What:** an open client–server protocol for exposing **tools, resources and prompts** to LLM apps.
- **How:**
  - **Transports:** stdio (local subprocess) or HTTP (remote, often with OAuth).
  - **Scopes:** local, project (`.mcp.json`, checked in) and user.
  - Tools appear as `mcp__server__tool` and are permission-checked like built-in tools.
- **Why:** an M×N integration problem becomes M+N. Any agent can use any compliant server.
- **Benefit:** a large ecosystem (GitHub, Jira, Linear, Slack, Sentry, databases, browsers) without changes to the harness.
- **Trade-offs:**
  - **Context cost:** every server's schemas use tokens; mitigated by deferred loading and tool search.
  - **Trust:** a malicious or compromised server can return injection payloads, so only install trusted servers and keep permission prompts on.

### 6.16 Public web
- **WebFetch:** fetches a URL, converts it to markdown, and returns a focused extract. **WebSearch** runs server-side.
- **Risk:** web pages are the main **prompt-injection** vector. Mitigations: permission rules per domain, summarization before content enters context, and model training against injection.

### 6.17 Telemetry & observability
- **What:**
  - Operational metrics and error reporting, which can be turned off with environment variables.
  - Optional **OpenTelemetry** export to your own collector, covering tokens, cost, sessions, tool accept/reject decisions and lines changed.
- **Why:** teams need adoption and cost visibility; Anthropic needs reliability signals.
- **Benefit:** org-level dashboards (Grafana and similar) and ROI tracking.

---

## 7. Request walkthrough (steps 1–9)

Example: **"The login test is failing, fix it."**

| Step | What happens | Example |
|---|---|---|
| **1** Prompt in | Surface → input handler | User types in the terminal |
| **2** Context | Startup context already loaded | CLAUDE.md says "tests: `pnpm test`" |
| **3** Request | `POST /v1/messages` (stream) | Cached prefix + new user message |
| **4** Stream | Text + `tool_use` blocks | `Grep {"pattern":"login", "glob":"*.test.ts"}` |
| **5** Permission | Grep is read-only → allowed | — |
| **6** Hook → run | PreToolUse passes; ripgrep runs | Finds `auth/login.test.ts` |
| **7** Touch world | Read the file, then Bash `pnpm test login` (rule `Bash(pnpm test:*)` allows it) | Failure: `expected 200, got 401` |
| **8** Loop | Results appended → back to 3. Model reads `auth/session.ts`, sends an `Edit` (user approves; PostToolUse runs prettier), reruns tests | Tests pass |
| **9** Finish | `end_turn` → summary + diff; Stop hook; transcript saved | "Fixed token expiry check in session.ts" |

---

## 8. Key design decisions & trade-offs

| Decision | Chosen | Alternative | Why chosen | Cost of choice |
|---|---|---|---|---|
| Codebase understanding | **Agentic search** (grep/glob/read) | Vector index / RAG | Always fresh, precise for code, no upload, zero setup | More turns and tokens on huge repos |
| Agent architecture | **Single main loop** + sub-agents | Fixed multi-agent graph | Simple, debuggable, adapts to surprises, improves with the model | Sequential latency |
| Where the agent runs | **Client-side harness** | Server-side agent | Real dev environment, private code stays local, private networks work | Must support many OSes and environments |
| Edit format | **Exact string replace** + read-before-edit | Whole-file rewrite / unified diff | Token-efficient, precise, detects stale state | Fails if match not unique (recoverable error) |
| Safety | **Permissions + hooks + sandbox** | Prompt instructions only | Deterministic, defense in depth | Approval fatigue; config complexity |
| Personalization | **Files** (CLAUDE.md, skills, memory) | Fine-tuning per user/org | Instant, transparent, versioned, cheap | Uses context tokens |
| Long context | **Compaction + sub-agents + caching** | Truncate oldest | Keeps important state; bounded cost | Lossy summaries |
| Integrations | **MCP (open standard)** | Bespoke plugins | Ecosystem, M+N instead of M×N | Trust and context cost per server |
| Model vs harness | **Decoupled releases** | Bundled | Fast iteration on prompts and tools | Must test harness × model combinations |

---

## 9. Failure modes & mitigations

| Failure | Cause | Mitigation |
|---|---|---|
| Context overflow / "context rot" | Long sessions, verbose tool output | Auto-compact, sub-agents, truncation, `/clear`, on-demand skills and MCP schemas |
| Destructive action | Model error or injection (`rm -rf`, force-push, `DROP TABLE`) | Deny rules, PreToolUse hooks, OS sandbox, checkpoints, git |
| Prompt injection | Malicious text in web pages, issues, files, MCP output | Permission prompts on risky tools, network allowlist, injection-resistant training, least-privilege sub-agents |
| Reward hacking at runtime | Model "makes tests pass" by weakening tests | Training against it, instructions, Stop hooks that check diffs, human review |
| Stale or wrong edit | File changed after it was read | Read-before-edit invariant, exact-match edits |
| Hallucinated APIs | Knowledge cutoff, guessing | Run tests and type checks in the loop, WebFetch docs, MCP docs servers |
| API overload / rate limit | Peak load (429/529) | Exponential backoff, model fallback, usage visibility |
| Cost blow-up | Many turns × big context | Prompt caching, smaller models for sub-agents, compaction, `/cost` |
| Infinite loop / thrash | Model retrying the same fix | Turn limits in headless mode, user interrupt, plan mode, TodoWrite |
| Secret leakage | Reading `.env` into context | Deny rules on secret paths, hooks, sandbox network limits |

---

## 10. Metrics & evaluation

**Offline (model + harness):**
- Task success on SWE-bench Verified, Terminal-Bench and internal agentic suites.
- Harness A/B tests: the same model with a different prompt or tools.
- Safety: injection success rate, destructive-action rate, reward-hacking rate.

**Online (product):**
- **Quality:** task completion, edit acceptance rate, rewind/undo rate, user ratings.
- **Efficiency:** turns per task, tokens per task, **cache hit rate**, cost per task.
- **Latency:** time to first token, time per turn, end-to-end task time.
- **Safety:** permission prompt frequency vs. deny rate, sandbox violations blocked.
- **Reliability:** 429/529 rate, retry success, crash-free sessions.
- **Adoption (OpenTelemetry):** active users, sessions, lines changed, PRs created.

---

## 11. How it would scale / evolve

- **More autonomy:** auto mode with classifiers, background agents, cloud VMs running many tasks in parallel.
- **Longer horizons:** larger context windows plus better compaction and externalized memory files.
- **Teams:** shared plugins and skills via marketplaces; managed policy settings for enterprises.
- **Multi-agent:** parallel sub-agents for read-heavy work while a single writer keeps edits consistent.
- **Server side:** the inference fleet scales horizontally; prompt caching and batching drive cost; regional routing for latency and residency.

---

## 12. Likely interview questions

1. **Design an AI coding agent. Walk me through a request.**
   Use section 7: the loop, the permission gate, tools, and the result fed back.
2. **Why not RAG over the codebase?**
   Freshness, precision on exact symbols, no indexing or upload; the cost is more tool calls.
3. **How do you keep the agent safe on a dev machine?**
   Untrusted output → permission rules and modes → deterministic hooks → OS sandbox (filesystem + network) → checkpoints and git. That is defense in depth.
4. **How do you handle context limits?**
   Caching (cost), sub-agents (isolation), compaction (summaries), truncation, on-demand loading, externalized memory files.
5. **Why is prompt caching important here?**
   The loop resends a growing prefix N times; caching turns O(n²) prefill into roughly O(n). Prompt layout has to stay stable.
6. **How is the model trained to be agentic?**
   SFT on the tool-call format, then RL in sandboxed repos with test-based rewards, red-teamed for reward hacking.
7. **When would you use sub-agents?**
   Read-heavy or parallel subtasks that would pollute context. Keep writes in the main thread.
8. **How do you evaluate it?**
   Offline benchmarks and harness A/B tests, plus online completion and acceptance rates, cost per task, cache hit rate and safety rates.
9. **How do you make it extensible?**
   MCP for tools and data; files for behavior (CLAUDE.md, skills, agents, hooks); plugins bundle them.
10. **What breaks first at scale?**
    Context budget and latency per turn on the client; GPU capacity and overload (529) on the server; approval fatigue for users.

---

## 13. Facts vs assumptions

- **From public docs / observable behavior:** agent loop and tool_use protocol, tool set and Edit semantics, permission rules and modes, hooks and exit-code behavior, CLAUDE.md hierarchy, skills progressive disclosure, sub-agents, MCP, sandboxing (bubblewrap/Seatbelt + proxy), session JSONL + checkpoints, prompt caching pricing model, OpenTelemetry support, Bedrock/Vertex AI/Foundry routing, data-usage policy.
- **Labeled assumptions:** pre-training pipeline specifics (dedup method, mixtures), which accelerators are used for which stage, exact post-training recipe, internal eval suites, server-side serving architecture, all numbers in section 3.

---

## 14. References

**Claude Code docs**
- Overview — https://code.claude.com/docs/en/overview
- How Claude Code works — https://code.claude.com/docs/en/how-claude-code-works
- Memory & CLAUDE.md — https://code.claude.com/docs/en/memory
- Settings — https://code.claude.com/docs/en/settings
- Permissions (IAM) — https://code.claude.com/docs/en/iam
- Hooks reference — https://code.claude.com/docs/en/hooks · guide — https://code.claude.com/docs/en/hooks-guide
- Sub-agents — https://code.claude.com/docs/en/sub-agents
- Skills — https://code.claude.com/docs/en/skills
- MCP — https://code.claude.com/docs/en/mcp
- Sandboxing — https://code.claude.com/docs/en/sandboxing
- Checkpointing — https://code.claude.com/docs/en/checkpointing
- Claude Code on the web — https://code.claude.com/docs/en/claude-code-on-the-web
- Security — https://code.claude.com/docs/en/security
- Data usage — https://code.claude.com/docs/en/data-usage
- Monitoring (OpenTelemetry) — https://code.claude.com/docs/en/monitoring-usage
- Costs — https://code.claude.com/docs/en/costs

**API docs**
- Tool use — https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview
- Streaming — https://docs.claude.com/en/docs/build-with-claude/streaming
- Prompt caching — https://docs.claude.com/en/docs/build-with-claude/prompt-caching

**Anthropic engineering blog**
- Building effective agents — https://www.anthropic.com/engineering/building-effective-agents
- Claude Code best practices — https://www.anthropic.com/engineering/claude-code-best-practices
- Effective context engineering for AI agents — https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Writing effective tools for agents — https://www.anthropic.com/engineering/writing-tools-for-agents
- Claude Code sandboxing — https://www.anthropic.com/engineering/claude-code-sandboxing
- Agent Skills — https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills

**Training, safety, benchmarks**
- Constitutional AI (Bai et al., 2022) — https://arxiv.org/abs/2212.08073
- RLHF for helpful & harmless assistants (Bai et al., 2022) — https://arxiv.org/abs/2204.05862
- Responsible Scaling Policy — https://www.anthropic.com/responsible-scaling-policy
- Model Context Protocol — https://modelcontextprotocol.io/
- SWE-bench — https://www.swebench.com/
- Terminal-Bench — https://www.tbench.ai/
