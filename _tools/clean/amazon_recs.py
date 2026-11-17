"""Amazon product recommendations — clean hub view of one homepage view (writes amazon-recs/online-clean.svg)."""
import math

from kit import AMB, BLU, BRN, FAINT, GRN, INK, MUTED, OCH, RED, TEAL, VIO, write


def funnel(c, box):
    c.bars(box[0] + 18, box[1] + 38, [(2000, "~2k from 6 sources", INK), (1000, "~1k after filters", RED),
                                      (300, "~300 to ranker", VIO), (40, "~40 shown", GRN)], log=True)


def beta_pdf(x, a, b):
    return math.exp((a - 1) * math.log(x) + (b - 1) * math.log(1 - x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b))


def bandit_chart(c, box):
    """Thompson sampling over widget click-through: posteriors, one sampled draw each, the max wins the slot."""
    ox, oy, ow, oh = box
    x0, x1, y0, y1 = ox + 30, ox + ow - 24, oy + 52, oy + 190
    XMAX = 0.6
    widgets = [("Buy again", 60, 140, GRN, 0.29), ("Inspired by tents", 18, 42, BLU, 0.27), ("New: camping deals", 3, 7, AMB, 0.41)]
    peak = max(beta_pdf(k / 400 * XMAX, a, b) for _, a, b, _, _ in widgets for k in range(1, 400))
    X = lambda u: x0 + u / XMAX * (x1 - x0)
    c.line(f"M{x0} {y1} H{x1}")
    for name, a, b, col, draw in widgets:
        pts = [(X(k / 400 * XMAX), y1 - beta_pdf(k / 400 * XMAX, a, b) / peak * (y1 - y0)) for k in range(1, 400)]
        c.poly(pts, col, 0.10, col, close_to=y1)
        c.line(f"M{X(draw):.1f} {y1} V{y1 - 10}", col, 2)
        c.dot(X(draw), y1 - 12, 3.5, col)
    c.t(X(0.29) + 10, y0 + 6, "buy again: sure", 11, GRN, 700)
    c.t(X(0.20) - 6, y1 - 58, "tents", 11, BLU, 700, a="end", halo=True)
    c.t(X(0.50), y1 - 34, "new widget: unsure", 11, AMB, 700, a="middle", halo=True)
    c.t(X(0.41), y1 + 30, "this draw wins → explore", 10.5, AMB, 700, a="middle")
    c.t(x0, y1 + 16, "0", 10.5, FAINT)
    c.t(x1, y1 + 16, "widget CTR", 10.5, FAINT, a="end")


def lift(c, box):
    x, y = box[0] + 18, box[1]
    c.t(x, y + 52, "With a camera: P(Y|X) vs P(Y)", 12, INK, 600)
    rows = [("memory card", 0.30, 0.02), ("tripod", 0.08, 0.01), ("phone charger", 0.05, 0.04)]
    for i, (name, cond, base) in enumerate(rows):
        yy = y + 84 + i * 62
        c.t(x, yy, name, 12, INK, 600)
        c.rect(x, yy + 8, 600 * cond, 10, VIO, rx=3, op=0.8)
        c.rect(x, yy + 22, max(600 * base, 3), 10, "#c9c4bb", rx=3)
        c.t(x + 196, yy, f"lift {cond / base:.0f}×" if cond / base >= 2 else f"lift {cond / base:.1f}×", 12,
            GRN if cond / base >= 2 else RED, 700, a="end")
    c.t(x, y + 286, "■ with a camera", 11, VIO, 600); c.t(x + 110, y + 286, "■ everyone", 11, FAINT, 600)
    for i, n in enumerate(["Rank by lift, not raw co-counts:", "popular items co-occur with", "everything (charger, 1.2×)."]):
        c.t(x, y + 320 + i * 18, n, 12, INK if i == 0 else MUTED, 500 if i == 0 else 400)


SPEC = {
    "title": "How Amazon picks recommendations for one page",
    "sub": "No query: intent comes from the seed item, the session and history. Two decisions: which items, and which widgets. Traced ① → ⑪; numbers are assumptions.",
    "legend": ["request path", "logs & labels", "dropped"],
    "svc_note": "≈ grey service names: AWS first, GCP equivalent after ≈",
    "left_top": {"title": "Surfaces", "items": [("Homepage", "scored live"), ("Detail page", "precomputed tables"),
                                                ("Cart · checkout", "add-ons"), ("Email · push", "batch, daily")]},
    "left_mid": {"title": "Request context", "sub": "~15 ms",
                 "items": [("Customer", "Prime, zip, segment"), ("Seed", "item on the page, if any"), ("Session", "3 tents viewed today"),
                           ("History", "bought a sleeping bag"), ("Cart", "empty"), ("Time", "season, locale, device")],
                 "svc": ["DynamoDB · ElastiCache · CloudFront", "≈ Bigtable · Memorystore · Cloud CDN"],
                 "note": ["Detail pages read item→item", "tables: no live scoring needed"], "note_color": (BLU, "#e8effd")},
    "top_a": {"title": "Candidate sources", "sub": "~25 ms · parallel",
              "items": [("Item-to-item CF", "co-bought, precomputed daily"), ("Two-tower ANN", "user ↔ item vectors"),
                        ("Sequential", "next item in this session"), ("Complements", "type first: bag → pad"),
                        ("Buy again · trending", "consumables, exploration")]},
    "top_b": {"title": "Rankers", "sub": "one batched call",
              "items": [("Pre-ranker", "~1k → ~300, distilled"), ("Multi-task ranker", "click · ATC · buy · return"),
                        ("Value model", "heads → one $ score"), ("Explanations", "'because you viewed…'")],
              "svc": "Inferentia2 / GPU endpoints ≈ Vertex AI"},
    "hub": {"title": "Recs orchestrator", "sub": "EKS · per marketplace region",
            "steps": ["build context from seed + session", "pull ~2k from six sources", "filter owned, stock, dismissed",
                      "pre-rank ~1k → ~300", "score all heads in one batch", "pick and order widgets (bandit)"],
            "formulas": [("v = Σ wₖpₖ − λ·p(return)", "#e5e7eb", 76), ("lift = P(Y|X) / P(Y)", "#e5e7eb", 100),
                         ("item→item relatedness", "note", 120), ("θ ~ Beta(α, β) per widget", "#fcd34d", 152),
                         ("show argmax θ; log π", "#fcd34d", 176), ("π = propensity for IPS", "note", 196)],
            "budget": "p99 budget ≈ 100 ms · ~115k QPS avg, ~400k peak",
            "segs": [(15, "context 15", "#9ca3af"), (25, "sources 25", "#f59e0b"), (3, "", "#f87171"), (8, "", "#c4b5fd"),
                     (35, "ranker 35", "#a78bfa"), (3, "", "#4ade80"), (5, "", "#60a5fa"), (6, "", "#4b5563")],
            "budget_note": "filters 3 · pre-rank 8 · widgets 3 · page 5"},
    "right_a": {"title": "Filters", "items": [("Owned durables", "just bought a bag"), ("Stock · zip", "buyable, deliverable"),
                                              ("Dismissed", "'not interested'"), ("Seed itself", "and its variants")],
                "svc": "DynamoDB lookups ≈ Bigtable"},
    "right_b": {"title": "Candidates per stage", "sub": "log scale", "draw": funnel},
    "decision": {"title": "Widgets · bandit", "sub": "Thompson sampling, illustrative", "draw": bandit_chart, "out_y": 262,
                 "outcomes": [(GRN, "Buy again", "coffee pods due this week"), (BLU, "Inspired by tents", "sequential + i2i"),
                              (AMB, "Exploration slot", "uncertain widget gets traffic"), (VIO, "Propensity logged", "for off-policy evaluation")]},
    "state": {"title": "Shared state · read on every page",
              "cells": [("Item → items", "~60 GB, daily", "DynamoDB ≈ Bigtable"), ("Embeddings", "ANN index", "OpenSearch k-NN ≈ Vector Search"),
                        ("History", "orders, views", "DynamoDB ≈ Bigtable"), ("Features", "online + offline", "SageMaker FS ≈ Vertex FS"),
                        ("Impression lake", "~80 TB/day raw", "S3 ≈ GCS")]},
    "bottom_right": {"title": "Page assembly",
                     "items": [("Dedupe", "an item appears in one widget only"), ("Diversity", "not five near-identical tents"),
                               ("Sponsored", "ads slots, separate auction"), ("Fallbacks", "ranker slow → pre-ranker order")]},
    "band": {"title": "Logs & labels", "sub": "only shown items get labels → log propensities, explore, evaluate off-policy",
             "lanes": [("seconds", AMB, [("Impressions + propensity", "widget, slot, model"), ("Kinesis", "≈ Pub/Sub"),
                                         ("Managed Flink", "≈ Dataflow"), ("Session features", "views, carts, dismisses")]),
                       ("days", BRN, [("Attributed purchases", "credited within a window"), ("S3 + EMR", "≈ GCS + Dataproc"),
                                      ("Co-purchase counts", "→ item→item tables"), ("Retrain + IPS eval", "SageMaker ≈ Vertex"),
                                      ("A/B", "then ramp")])]},
    "left_bottom": {"title": "Why lift", "draw": lift},
    "labels": {"1": "page view", "exit": None, "3": "context", "3b": "~2k", "4": "candidates", "5": "P(click · ATC · buy · return)",
               "6": "filter", "6b": "~300 left", "7": "ranked", "9": "page", "state": "read tables · write impressions",
               "10": "impressions + propensity", "11": "session features", "loop_left": "next page reflects this session",
               "loop_right": "new rankers (off-policy eval + A/B)"},
}

if __name__ == "__main__":
    write("amazon-recs", SPEC)
