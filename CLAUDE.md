# System Designs: how every design is built

Interview-prep system designs (applied scientist / MLE: Amazon AS1, Google AI/ML). These rules also live in Claude's user memory (`system-design-diagrams`). **Keep both copies in sync** when the rules change.

## Deliverables per design (exactly these files) in `<design-name>/`

| File | What |
|---|---|
| `offline.svg` | Training / offline pipeline (AI/ML systems) |
| `online.svg` | Inference / serving / online pipeline (non-AI systems: a single `architecture.svg`) |
| `deployment.svg` | Pure system-design view: cloud services, end-to-end data flow, how model inference is served (autoscaling, batching, GPU/TPU pools, fallbacks) |
| `README.md` | Detailed, interview-perspective write-up (see below) |
| `ml-interview.md` | 10-step interview script, between Amazon ML/science application and Google ML system design (see below) |
| `cheatsheet.md` | **In-the-room version.** Part A: one-page spoken version (minute plan with checkpoint questions to the interviewer, must-say lines, numbers card with derivations, generic no-product-name variant). Part B: **two deep-dive drills** (whiteboard derivation from scratch, escalating probes L1→L3, traps, 60-second answer) + fundamentals they may pivot to |

Use SVG, not PNG. Export a PNG only on request (`--png`).

Optional extra: `online-clean.svg`, a light single-page **clean hub** view built with `_tools/clean/` (not neon; the neon diagram rules below don't apply to it). Exists for gmail-spam and all Amazon designs.

## README.md content
- For **every component**: what it does → how it works → why this design → benefit → trade-offs → interview angle.
- Sections:
  - 30-second spoken summary
  - What changed recently
  - Requirements
  - Scale / back-of-envelope
  - Offline components
  - Online components
  - Deployment (service choices + **GCP ↔ AWS mapping table**)
  - Request walkthrough (numbered to match the diagram badges)
  - Design decisions table
  - Failure modes
  - Metrics & experimentation
  - Likely interview questions with short answers
  - Facts vs assumptions
  - **References** (every link checked to resolve)
- Depth: **medium**. General mechanisms and trade-offs first; only a few headline company-specific facts (no exhaustive internals).
- Use the **most recent public information** (papers, engineering blogs, talks) about the product's actual models and methods, and cite it.
- Follow the ML system design flow: requirements → scale → data → model → serving → eval → monitoring → failure modes.

## ml-interview.md content
- Framework: Clarify → Scale → ML formulation → Data & labels → Features → Model → End-to-end architecture → Evaluation → Production optimization → Monitoring & iteration.
- Each step is answered concretely for this design, at two depths:
  - science: loss, labels, bias, math (what Amazon AS rounds probe)
  - system: pipelines, scale, serving, reliability (what Google ML SD rounds probe)
- Also include:
  - the interviewer prompt, plus clarifying questions with assumed answers
  - a 45-min plan
  - a spoken opener
  - Amazon vs Google emphasis
  - drill follow-ups
  - the final checklist
- **Flavor by company:**
  - **Google case studies** → Google **ML System Design**: weighted to scale, the three loops (serving / streaming / training), serving, reliability, rollout. 45 min: 7 / 8 / 15 / 7 / 8.
  - **Amazon case studies** → Amazon **ML / Science Application**: weighted to the customer → metric tree, formulation alternatives, label design and bias, loss derivations, ablations, error analysis, A/B design (unit, power, duration), Leadership Principles. The system gets only a sketch.
  - **Others** (e.g. claude-code) → hybrid.
- Shorter and more script-like than README.md; links to it for depth.

## Diagram rules
- **Name concrete services at every step** in all three diagrams (Dataflow, BigQuery, TPU v5p, GKE, Bigtable, SQS, SageMaker…), never abstract boxes only.
  - Google products: GCP services, plus Google-internal equivalents (Borg, Colossus, Spanner, Bigtable, Flume, Dremel, Monarch).
  - Always show AWS equivalents.
- **Official service icons ("stickers")** for every cloud service tile in deployment diagrams: SQS gets the SQS icon, Bigtable gets the Bigtable icon. Under each tile, an "≈ equivalent" line shows the other cloud's service with its icon.
  - Custom in-house services keep Lucide icons.
- **Style:**
  - Dark canvas with faint grid; neon glowing rounded borders, one color per component group.
  - Header chip per card (icon + UPPERCASE label); icon per sub-item.
  - Curved, colored, labeled connectors; numbered flow badges; frames for system boundaries.
  - Every block carries detail (one-line what/how per sub-item).
- Render once via headless Chrome and check for overlaps before finishing.

## Tooling (`_tools/`)
- `neon.py`: SVG kit. Cards, chips, rows, bullets, tiles, pills, connectors, badges.
  - Fonts and icons are embedded, so SVGs render on GitHub.
  - `icon` / `tile` accept Lucide names or official cloud icons: `"aws:amazon-simple-queue-service"`, `"gcp:pubsub"`.
  - `tile(..., alt=("aws:amazon-dynamodb", "DynamoDB"))` adds the equivalent-service line.
- `layouts/<design>.py`: one layout script per design. `layouts/youtube_recsys.py` is the most complete template. Shared geometry for spec-driven layouts lives in `layouts/_template.py` (used by `amazon_recs.py`, `amazon_fraud.py`, `amazon_forecasting.py`): the design script supplies only content.
- `render_png.py`: optional PNG export.
- `clean/`: clean hub kit (`kit.py`) + one content spec per design; writes `<design>/online-clean.svg`.
- `icons/` (Lucide) and `cloud-icons/` (official AWS + GCP icons) are gitignored. See `_tools/README.md` to re-download.
- Find icon names: `ls _tools/cloud-icons/aws | grep <service>` and `ls _tools/cloud-icons/gcp | grep <service>`.

## Repo conventions
- Add each new design to the table in the root `README.md`.
- Branch `main`. Commits are authored by Rahul only (Rahulverma5 <rahulve135@gmail.com>), with **no** Claude / AI attribution trailer.
- Commit only when asked.
