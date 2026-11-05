"""Claude Code architecture diagrams, neon style: offline (training & release) and online (agent runtime)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neon import DIM, MONO, TXT, Neon  # noqa: E402
from render_png import svg_to_png  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "claude-code"

ORANGE, ROSE = "#fb923c", "#f43f5e"
VIOLET, PURPLE = "#c084fc", "#8b5cf6"
CYAN, BLUE = "#22d3ee", "#3b82f6"
GREEN, EMER = "#4ade80", "#10b981"
AMBER, ORG2 = "#f59e0b", "#f97316"
RED, CRIM = "#f87171", "#e11d48"
LIME = "#a3e635"
PINK = "#e879f9"
SKY, INDIGO = "#38bdf8", "#6366f1"
TEAL = "#2dd4bf"
YEL = "#facc15"
SLATE, SLATE2 = "#94a3b8", "#64748b"
WHITE = "#e5e7eb"


def online():
    s = Neon(1900, 1390)
    s.text(24, 46, "Claude Code — online agent runtime", 26, TXT, 700)
    s.text(24, 72, "One request traced 1 → 9. The model is stateless:", 13.5, DIM)
    s.text(24, 92, "the harness owns context, tools, safety and state.", 13.5, DIM)

    # ---- Claude API (remote, top)
    s.card(560, 90, 910, 160, VIOLET, PURPLE, "CLAUDE API", "cloud")
    s.text(720, 109, "Messages API · HTTPS + SSE · api.anthropic.com, or Bedrock / Vertex AI / Foundry", 12, DIM)
    api = [
        ("key-round", "Auth & routing", ["OAuth (Pro/Max/Team/Ent) or", "API key; cloud provider alt."]),
        ("gauge", "Rate limits", ["per-account quotas; 429/529", "→ retry with backoff"]),
        ("layers", "Prompt cache", ["stable prefix (system+tools+", "CLAUDE.md) reused → cheap"]),
        ("cpu", "Inference fleet", ["Opus · Sonnet · Haiku on", "GPU / TPU / Trainium"]),
    ]
    for i, (ic, t, d) in enumerate(api):
        s.tile(576 + i * 223, 140, 210, 92, ic, t, d, VIOLET)

    # ---- harness frame
    s.frame(270, 300, 1240, 1050, AMBER, "CLAUDE CODE HARNESS", "square-terminal")
    s.text(1494, 326, "Node.js process · on your machine, or in a cloud VM", 11.5, DIM, anchor="end")

    # ---- surfaces (left, outside)
    s.card(24, 300, 222, 700, WHITE, SLATE, "SURFACES", "monitor")
    surf = [
        ("terminal", "Terminal CLI", ["Ink (React) TUI", "on Node.js"]),
        ("code-xml", "IDE extensions", ["VS Code · JetBrains", "selection, inline diffs"]),
        ("monitor", "Desktop app", ["macOS · Windows", "sessions side by side"]),
        ("globe", "Web & mobile", ["claude.ai/code", "→ cloud VM (below)"]),
        ("workflow", "Headless / SDK", ["claude -p · Agent SDK", "GitHub Actions · CI"]),
    ]
    for i, (ic, t, d) in enumerate(surf):
        s.row(40, 362 + i * 125, ic, t, d, WHITE, isz=22)

    s.card(24, 1040, 222, 310, SKY, SLATE, "CLOUD VM", "cloud")
    s.bullets(40, 1100, [("Ephemeral", "VM per session"), ("Repo", "cloned from GitHub"), ("Same", "harness inside"),
                         ("Network", "allowlist / proxy"), ("Output:", "branch + PR"), ("Hand-off", "teleport to CLI")], SKY, gap=26)

    # ---- input
    s.card(295, 370, 260, 160, CYAN, BLUE, "INPUT", "message-square")
    s.bullets(311, 430, [("/commands", "/compact /clear /model"), ("@file", "mentions inlined"),
                         ("!cmd", "runs bash directly"), ("images", "paste or drag in")], CYAN, gap=22)

    # ---- sub-agents
    s.card(295, 575, 260, 290, AMBER, ORG2, "SUB-AGENTS", "git-fork")
    subs = [("Explore", ["read-only search"]), ("Plan", ["design approach"]),
            ("General", ["multi-step work"]), ("Custom", [".claude/agents/"])]
    for i, (t, d) in enumerate(subs):
        s.tile(311 + (i % 2) * 118, 622 + (i // 2) * 78, 112, 70, "bot", t, d, AMBER)
    s.bullets(311, 800, [("own", "context window + tools"), ("parallel", "or in background"),
                         ("returns", "a summary only")], AMBER, gap=21)

    # ---- context (startup)
    s.card(295, 900, 260, 425, GREEN, EMER, "CONTEXT", "file-text", sub="loaded at session start")
    ctx = [
        ("file", "CLAUDE.md", ["managed › user › project › local"]),
        ("brain", "Auto memory", ["MEMORY.md index + topic files"]),
        ("book-open", "Skills", ["name + description; body on use"]),
        ("plug", "MCP servers", ["tool schemas, deferred if many"]),
        ("settings", "settings.json", ["permissions · hooks · env · model"]),
        ("git-branch", "Environment", ["cwd · OS · git status · date"]),
    ]
    for i, (ic, t, d) in enumerate(ctx):
        s.row(311, 982 + i * 56, ic, t, d, GREEN, isz=18, title_size=13)

    # ---- agent (core)
    s.card(665, 400, 270, 430, ORANGE, ROSE, "AGENT", "cpu", glow=1.0)
    s.icon("sparkles", 772, 456, 56, ORANGE, px=2.2)
    s.text(800, 546, "Reasoning loop", 17, TXT, 700, anchor="middle")
    steps = [("1", "build request"), ("2", "stream response"), ("3", "parse tool_use blocks"),
             ("4", "dispatch tools (parallel)"), ("5", "append tool_result"), ("↺", "repeat until end_turn")]
    for i, (n, t) in enumerate(steps):
        y = 588 + i * 27
        s.text(688, y, n, 12.5, ORANGE, 700, font=MONO)
        s.text(710, y, t, 12.5, TXT if n != "↺" else ORANGE, 500)
    s.text(688, 772, "stop_reason = tool_use → loop", 11.5, DIM, font=MONO)
    s.text(688, 794, "stop_reason = end_turn → answer", 11.5, DIM, font=MONO)

    # ---- permissions + hooks
    s.card(985, 400, 200, 215, RED, CRIM, "PERMISSIONS", "shield-check")
    s.bullets(1001, 458, [("rules", "deny › ask › allow"), ("e.g.", "Bash(git push:*)"), ("default", "asks: edit, bash"),
                          ("acceptEdits", "auto edits"), ("plan", "read-only"), ("auto", "classifier"),
                          ("bypass", "sandbox only")], RED, gap=21)
    s.card(985, 650, 200, 220, LIME, "#22c55e", "HOOKS", "zap")
    s.bullets(1001, 708, [("PreToolUse", "block/modify"), ("PostToolUse", "lint, format"), ("UserPrompt…", "add context"),
                          ("Stop", "verify, notify"), ("SessionStart", "load ctx"), ("exit 2", "= block + why")], LIME, gap=22)

    # ---- tools
    s.card(1232, 370, 268, 560, PINK, PURPLE, "TOOLS", "wrench")
    tools = [
        ("file-text", "Read", ["files, images,", "PDFs, notebooks"]), ("file-pen-line", "Edit", ["exact string", "replace"]),
        ("file-plus", "Write", ["create or", "overwrite a file"]), ("folder-search", "Glob", ["find files by", "name pattern"]),
        ("text-search", "Grep", ["ripgrep over", "file contents"]), ("square-terminal", "Bash", ["persistent", "shell session"]),
        ("link", "WebFetch", ["URL → markdown", "→ summary"]), ("search", "WebSearch", ["live web", "results"]),
        ("list-checks", "TodoWrite", ["task checklist", "shown to you"]), ("bot", "Agent", ["spawn a", "sub-agent"]),
        ("book-open", "Skill", ["load a skill's", "SKILL.md"]), ("plug", "MCP", ["mcp__server__", "tool calls"]),
    ]
    for i, (ic, t, d) in enumerate(tools):
        s.tile(1244 + (i % 2) * 126, 420 + (i // 2) * 84, 118, 76, ic, t, d, PINK)

    # ---- memory / context window
    s.card(700, 925, 490, 400, SKY, INDIGO, "MEMORY · CONTEXT WINDOW", "database")
    mem = [
        (716, ("history", "Message history", ["prompt + tool_results"])),
        (716, ("shrink", "Auto-compact", ["summarize when ~full"])),
        (716, ("layers", "Cache breakpoints", ["stable prefix first"])),
        (950, ("save", "Transcript", ["~/.claude/projects/*.jsonl"])),
        (950, ("undo-2", "Checkpoints", ["/rewind file edits"])),
        (950, ("refresh-cw", "Resume", ["--continue · --resume"])),
    ]
    for i, (x, (ic, t, d)) in enumerate(mem):
        s.row(x, 988 + (i % 3) * 66, ic, t, d, SKY, isz=18, title_size=13)
    # context window bar
    s.text(716, 1214, "What fills the window (illustrative)", 11.5, TXT, 600)
    segs = [(0.20, INDIGO, "system + tools"), (0.14, GREEN, "CLAUDE.md"), (0.28, SKY, "conversation"),
            (0.22, PINK, "tool results"), (0.16, "#2a2f3a", "free")]
    bx, bw, by = 716, 458, 1228
    for frac, col, lab in segs:
        w = bw * frac
        s.parts.append(f'<rect x="{bx:.1f}" y="{by}" width="{w - 3:.1f}" height="18" rx="4" fill="{col}" fill-opacity="0.85"/>')
        s.text(bx + 2, by + 36, lab, 10.5, DIM)
        bx += w
    s.parts.append(f'<path d="M716 {by + 50} H{716 + bw * 0.34 - 3:.0f}" stroke="{INDIGO}" stroke-width="1.5"/>')
    s.text(716, by + 66, "cached prefix → reused every turn", 10.5, INDIGO, 600)
    s.text(1174, by + 66, "full → auto-compact", 10.5, ORANGE, 600, anchor="end")

    # ---- local machine
    s.card(1232, 965, 268, 360, TEAL, "#0ea5e9", "LOCAL MACHINE", "hard-drive")
    loc = [("hard-drive", "Filesystem", ["repo files read / edited"]),
           ("box", "OS sandbox", ["bubblewrap · Seatbelt:", "fs + network limits"]),
           ("git-branch", "Toolchain", ["git · gh · npm · pytest"]),
           ("server", "Local MCP", ["stdio subprocesses"])]
    for i, (ic, t, d) in enumerate(loc):
        s.row(1248, 1028 + [0, 66, 148, 214][i], ic, t, d, TEAL, isz=18, title_size=13)

    # ---- right column (outside)
    s.card(1540, 370, 336, 210, YEL, AMBER, "REMOTE MCP", "plug")
    s.bullets(1556, 430, [("transport", "HTTP / SSE + OAuth"), ("GitHub", "PRs, issues, CI"), ("Jira · Linear", "tickets"),
                          ("Slack", "threads as context"), ("Sentry", "errors, traces"), ("Postgres", "schema + queries")], YEL, gap=22)
    s.card(1540, 610, 336, 160, "#93c5fd", "#c7d2fe", "PUBLIC WEB", "globe")
    s.bullets(1556, 670, [("WebFetch", "URL → markdown → summary"), ("WebSearch", "server-side search"),
                          ("targets", "docs, registries, issues"), ("risk", "prompt injection in pages")], "#93c5fd", gap=22)
    s.card(1540, 800, 336, 180, SLATE, SLATE2, "TELEMETRY", "activity")
    s.bullets(1556, 860, [("ops", "metrics + errors (opt-out)"), ("OpenTelemetry", "export (opt-in)"),
                          ("signals", "tokens, cost, accept rate"), ("sink", "your collector / Grafana")], SLATE, gap=22)
    s.card(1540, 1010, 336, 340, WHITE, SLATE, "REQUEST FLOW", "list-checks")
    flow = ["prompt enters via a surface", "context loaded at startup", "POST /v1/messages (stream)",
            "text · thinking · tool_use back", "permission check per call", "PreToolUse hook → run tool",
            "touch files · shell · MCP · web", "tool_result appended → step 3", "end_turn → answer + diff"]
    for i, t in enumerate(flow):
        s.badge(1568, 1070 + i * 30, i + 1)
        s.text(1592, 1075 + i * 30, t, 12.5, TXT)

    # ---- connectors
    s.conn("M246 450 H293", WHITE); s.badge(270, 425, 1)
    s.conn("M555 450 H663", CYAN, "task", (609, 441))
    s.conn("M555 960 C625 960 690 905 690 832", GREEN, "on startup", (606, 918)); s.badge(682, 868, 2)
    s.conn("M820 832 V923", SKY, "read / write context", (830, 882), dashed=True, both=True, anchor="start")
    s.conn("M740 400 V252", VIOLET, "request: system + tools + messages", (728, 350), anchor="end"); s.badge(740, 276, 3)
    s.conn("M860 252 V398", VIOLET, "stream: text · thinking · tool_use", (872, 350), dashed=True, anchor="start"); s.badge(860, 276, 4)
    s.conn("M935 470 H983", RED, "call", (959, 460)); s.badge(959, 492, 5)
    s.conn("M1085 615 V648", RED, "allowed", (1097, 637), anchor="start")
    s.conn("M1185 740 H1230", LIME, "run", (1208, 730)); s.badge(1208, 762, 6)
    s.conn("M1366 930 V963", TEAL, "execute", (1378, 952), anchor="start"); s.badge(1340, 947, 7)
    s.conn("M1232 898 H930 Q905 898 905 873 V834", PINK, "tool_result (+ PostToolUse)", (1075, 902), dashed=True)
    s.badge(1180, 898, 8)
    s.conn("M663 690 H557", AMBER, "delegate", (610, 681))
    s.conn("M557 760 H663", AMBER, "summary", (610, 751), dashed=True)
    s.conn("M663 552 H248", WHITE, "answer · diffs", (600, 546), dashed=True); s.badge(270, 575, 9)
    s.conn("M1500 470 H1538", YEL)
    s.conn("M1500 690 H1538", "#93c5fd")
    s.conn("M1510 890 H1538", SLATE, dashed=True)
    return s.render()


def offline():
    s = Neon(1900, 910)
    s.text(24, 46, "Claude Code — offline: training & release", 26, TXT, 700)
    s.text(24, 72, "From public disclosures + labeled assumptions. The model ships every few months; the harness ships several times a week.", 13.5, DIM)
    cols = [
        ("DATA SOURCES", "database", SLATE, "#60a5fa", [
            ("globe", "Public web", ["crawl, robots.txt respected,", "quality-classified text"]),
            ("code-xml", "Code corpora", ["public + licensed repos,", "docs, issues, Q&A"]),
            ("users", "Human data", ["expert demos, preference", "pairs, rubric grading"]),
            ("lock", "Opt-in user data", ["only per consumer setting;", "API / commercial excluded"]),
            ("sparkles", "Synthetic", ["model-written tasks,", "verified by execution"])]),
        ("DATA PIPELINE", "filter", CYAN, BLUE, [
            ("split", "Dedup", ["exact + near-dup (MinHash);", "less memorization"]),
            ("filter", "Quality filter", ["classifiers + heuristics,", "language / domain tags"]),
            ("shield-check", "Safety + PII", ["scrub secrets, PII,", "harmful content"]),
            ("scissors", "Tokenize + shard", ["BPE tokens → shards on", "object storage"]),
            ("scale", "Mixture", ["code / text / math weights,", "curriculum over training"])]),
        ("PRE-TRAINING", "cpu", VIOLET, PURPLE, [
            ("server", "Accelerator clusters", ["Trainium · TPU · GPU", "(publicly named partners)"]),
            ("network", "Parallelism", ["data · tensor · pipeline", "+ sharded optimizer state"]),
            ("activity", "Run monitoring", ["loss curves, eval probes,", "loss-spike alerts"]),
            ("save", "Checkpoints", ["frequent saves; resume", "after hardware failure"]),
            ("brain", "Output: base model", ["next-token predictor with", "broad knowledge"])]),
        ("POST-TRAINING", "graduation-cap", ORANGE, ROSE, [
            ("graduation-cap", "SFT", ["demos incl. tool-call format", "and long agentic tasks"]),
            ("thumbs-up", "RLHF / RLAIF", ["reward model from prefs;", "Constitutional AI"]),
            ("container", "RL in code sandboxes", ["container: repo + tests + tools;", "reward = tests pass / grader"]),
            ("wrench", "Agentic tool use", ["Bash · Edit · Read · Grep;", "many steps, long horizon"]),
            ("message-circle-warning", "Behavior tuning", ["honesty, ask before risky", "actions, no reward hacking"])]),
        ("EVAL & SAFETY GATE", "flask-conical", RED, CRIM, [
            ("flask-conical", "Capability evals", ["SWE-bench Verified,", "Terminal-Bench, internal"]),
            ("shield-alert", "RSP / ASL evals", ["dangerous-capability", "thresholds (cyber, bio)"]),
            ("swords", "Red-teaming", ["prompt injection, misuse,", "sabotage, reward hacking"]),
            ("list-checks", "Harness evals", ["new prompt / tools A/B'd", "on agent task suites"]),
            ("circle-check", "Go / no-go", ["ship decision +", "system card published"])]),
        ("RELEASE", "rocket", GREEN, EMER, [
            ("package", "Model snapshot", ["e.g. claude-opus-5-5,", "pinned id + aliases"]),
            ("cloud", "Inference deploy", ["Anthropic API · Bedrock ·", "Vertex AI · Foundry"]),
            ("square-terminal", "Harness build", ["Claude Code release: system", "prompt, tool schemas"]),
            ("toggle-right", "Staged rollout", ["feature flags, canary,", "gradual % ramp"]),
            ("gauge", "Prod monitoring", ["latency, errors, cost,", "overload (529) alerts"])]),
    ]
    xs = [24, 340, 656, 972, 1288, 1604]
    arrows = ["raw", "tokens", "base", "tuned", "ship"]
    for i, (x, (lab, ic, c1, c2, rows)) in enumerate(zip(xs, cols)):
        s.card(x, 110, 266, 560, c1, c2, lab, ic)
        for j, (ri, t, d) in enumerate(rows):
            s.row(x + 16, 176 + j * 104, ri, t, d, c1)
        if i < 5:
            s.conn(f"M{x + 266} 390 H{xs[i + 1] - 2}", c1, arrows[i], (x + 266 + 25, 378))
    s.conn("M1421 110 C1421 76 1105 76 1105 108", RED, "fails gate → iterate", (1263, 84), dashed=True)

    s.card(24, 730, 1846, 140, YEL, AMBER, "FEEDBACK LOOP", "refresh-cw")
    fb = [("message-square", "/feedback · bugs", ["reports with transcripts"]), ("thumbs-up", "Ratings", ["thumbs up / down"]),
          ("lock", "Opt-in transcripts", ["consumer setting only"]), ("activity", "Ops telemetry", ["errors, latency, accepts"]),
          ("users", "Dogfooding", ["heavy internal daily use"])]
    for i, (ic, t, d) in enumerate(fb):
        s.tile(44 + i * 262, 780, 250, 70, ic, t, d, YEL)
    s.bullets(1380, 796, [("→", "new RL environments from real failures"), ("→", "new regression evals"),
                          ("→", "prompt / tool fixes in the next harness build")], YEL, gap=24)
    s.conn("M1737 670 V728", GREEN, "usage", (1747, 704), dashed=True, anchor="start")
    s.conn("M1105 728 V672", YEL, "new envs / evals", (1115, 704), dashed=True, anchor="start")
    s.conn("M157 728 V672", YEL, "opt-in data", (167, 704), dashed=True, anchor="start")
    s.text(24, 896, "Solid = main flow · dashed = feedback / iteration · training internals are assumptions", 12, DIM)
    return s.render()


if __name__ == "__main__":
    # SVG is the saved artifact; pass --png to also export a PNG (e.g. for slides)
    for name, fn, h in (("offline", offline, 910), ("online", online, 1390)):
        svg = fn()
        (OUT / f"{name}.svg").write_text(svg)
        print(OUT / f"{name}.svg")
        if "--png" in sys.argv:
            svg_to_png(svg, OUT / f"{name}.png", 1900, h)
