"""Amazon product search — clean hub view of one query (writes amazon-search/online-clean.svg)."""
import random

from kit import AMB, BLU, BRN, FAINT, GRN, INK, MUTED, OCH, RED, TEAL, VIO, write


def funnel(c, box):
    c.bars(box[0] + 18, box[1] + 38, [(10000, "~10k matched", INK), (3000, "~3k after filters", RED),
                                      (500, "~500 to L2", VIO), (48, "~48 shown", GRN)], log=True)


def gate_chart(c, box):
    """Candidates by relevance (x) and purchase value (y): gate first, then sort by value."""
    ox, oy, ow, oh = box
    x0, x1, y0, y1 = ox + 40, ox + ow - 24, oy + 52, oy + 196
    rnd = random.Random(7)
    r0 = 0.45
    xg = x0 + r0 * (x1 - x0)
    c.rect(x0, y0, xg - x0, y1 - y0, RED, op=0.05)
    c.line(f"M{x0} {y1} H{x1} M{x0} {y0} V{y1}")
    pts = [(rnd.random(), min(1, max(0.02, rnd.gauss(0.35 + 0.35 * u, 0.2)))) for u in (rnd.random() for _ in range(70))]
    pts = [(r, v) for r, v in pts] + [(0.25, 0.86), (0.18, 0.7)]  # off-topic but would sell (e.g. bestseller pads)
    kept = sorted([p for p in pts if p[0] >= r0], key=lambda p: -p[1])
    top = set(kept[:8])
    for r, v in pts:
        x, y = x0 + r * (x1 - x0), y1 - v * (y1 - y0)
        col = "#c9c4bb" if r < r0 else (GRN if (r, v) in top else BLU)
        c.dot(x, y, 3.6 if (r, v) in top else 3, col)
    c.line(f"M{xg:.1f} {y0 - 4} V{y1 + 4}", INK, 1.4, "3 3")
    c.t(xg + 6, y0 + 8, "relevance gate r₀", 11, INK, 700)
    ex, ey = x0 + 0.25 * (x1 - x0), y1 - 0.86 * (y1 - y0)
    c.raw(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="7" fill="none" stroke="{RED}" stroke-width="1.4"/>')
    c.t(ex + 10, ey + 4, "sells, but off-topic", 10.5, RED, 600, halo=True)
    c.t(x1, y1 + 30, "● top 8 by Σ wᵢpᵢ", 11, GRN, 700, a="end")
    c.t(x0 - 6, y0 + 4, "value", 10, FAINT, a="end")
    c.t(x1, y1 + 16, "relevance →", 10, FAINT, a="end")
    c.t(x0, y1 + 16, "dropped, whatever it would sell", 10, RED, 600)


def position_bias(c, box):
    x, y = box[0] + 18, box[1]
    c.t(x, y + 52, "Clicks by position, equal relevance", 12, INK, 600)
    base_y, bw = y + 210, 22
    for k in range(1, 9):
        prop = 1 / k ** 0.75
        bx = x + (k - 1) * 26
        h = 130 * prop
        c.rect(bx, base_y - h, bw, h, AMB, rx=3, op=0.75)
        c.t(bx + bw / 2, base_y + 15, str(k), 10.5, FAINT, 600, a="middle")
    c.line(f"M{x} {base_y - 130 * 0.42:.0f} H{x + 8 * 26 - 4}", BLU, 1.6, "4 3")
    c.t(x + 8 * 26 - 4, base_y - 130 * 0.42 - 6, "true relevance", 10.5, BLU, 600, a="end")
    for i, n in enumerate(["Lower slots get fewer clicks even", "when items are just as good.", "",
                           "Weight each label by 1 / propensity", "(estimated by result randomization),",
                           "or the model learns 'top = good'."]):
        c.t(x, y + 262 + i * 18, n, 12, INK if i in (0, 3) else MUTED, 500 if i in (0, 3) else 400)


SPEC = {
    "title": "How Amazon search answers one query",
    "sub": "Recall wide, rank precisely, gate on relevance before value. One query traced ① → ⑪ (\"noise cancelling headphones sony\"); numbers are assumptions.",
    "legend": ["request path", "logs & labels", "blocked"],
    "svc_note": "≈ grey service names: AWS first, GCP equivalent after ≈",
    "left_top": {"title": "Surfaces", "items": [("Search bar", "~100k QPS at peak"), ("Autocomplete", "own fast service"),
                                                ("Rufus", "calls search as a tool"), ("Alexa · visual", "→ same stack")]},
    "left_mid": {"title": "Query understanding", "sub": "~15 ms",
                 "items": [("Spell-correct", "'headphnes' → fixed"), ("Product type", "HEADPHONES"), ("Attributes", "brand = Sony, ANC"),
                           ("Intent", "specific vs broad"), ("Rewrites", "synonyms, COSMO"), ("Context", "zip, Prime, device")],
                 "svc": ["CloudFront · WAF · ElastiCache", "≈ Cloud CDN · Armor · Memorystore"],
                 "note": ["Head queries hit the QU cache;", "offers + stock still joined live"], "note_color": (BLU, "#e8effd")},
    "top_a": {"title": "Matching · scatter-gather", "sub": "~40 ms",
              "items": [("Lexical", "BM25F over title, brand, fields"), ("Semantic", "two-tower + HNSW ANN"),
                        ("XMC", "PECOS: query → products directly"), ("Behavioral", "what people bought for it"),
                        ("Ads", "own retrieval + auction")]},
    "top_b": {"title": "Rankers", "sub": "L1 on shards, L2 batched",
              "items": [("L1 GBDT", "LambdaMART, ~3k → ~500, on shards"), ("L2 multi-task", "click · ATC · buy · return"),
                        ("Relevance head", "cross-encoder, LLM-distilled"), ("Top ~100 only", "or (query, ASIN) cache")],
              "svc": "Inferentia2 · Triton ≈ Vertex AI on TPU / GPU"},
    "hub": {"title": "Search orchestrator", "sub": "EKS · per marketplace region",
            "steps": ["understand + rewrite the query", "scatter to doc-partitioned shards", "filter: buyable, stock, zip",
                      "L1 GBDT locally on each shard", "L2 heads in one batched call", "gate on relevance, sort by value"],
            "formulas": [("s = 1[rel ≥ r₀] · Σ wᵢpᵢ", "#e5e7eb", 76), ("pᵢ: click, ATC, buy", "#e5e7eb", 100),
                         ("return head carries w < 0", "note", 120), ("labels: buy > ATC > click", "#fcd34d", 152),
                         ("÷ position propensity", "#fcd34d", 176), ("ESCI defines relevance", "note", 196)],
            "budget": "p99 budget ≈ 150 ms · slowest shard sets latency → hedged requests",
            "segs": [(15, "QU 15", "#9ca3af"), (40, "match 40", "#f59e0b"), (5, "", "#f87171"), (12, "L1 12", "#c4b5fd"),
                     (50, "L2 50", "#a78bfa"), (2, "", "#4ade80"), (10, "", "#60a5fa"), (16, "", "#4b5563")],
            "budget_note": "filters 5 · blend 2 · page 10 · slack 16"},
    "right_a": {"title": "Eligibility filters", "items": [("Variants", "collapse to parent"), ("Buyable", "in stock, has an offer"),
                                                         ("Deliverable", "to this zip"), ("Policy", "restricted, recalls")],
                "svc": "bitsets inside the index, during retrieval"},
    "right_b": {"title": "Candidates per stage", "sub": "log scale", "draw": funnel},
    "decision": {"title": "Blend & gate", "sub": "illustrative candidates", "draw": gate_chart,
                 "outcomes": [(GRN, "Organic grid", "~48 items by blended score"), (AMB, "Sponsored slots", "only above the relevance floor"),
                              (BLU, "Widgets", "'Top brands', variants grouped"), (VIO, "Facets", "brand, price, colour counts")]},
    "state": {"title": "Shared state · read on every query",
              "cells": [("Index shards", "BM25 + vectors", "OpenSearch-style ≈ Vertex Search"), ("Offers · stock", "price, delivery", "DynamoDB ≈ Bigtable"),
                        ("Features", "online + offline", "SageMaker FS ≈ Vertex FS"), ("Score cache", "(query, ASIN) rel.", "ElastiCache ≈ Memorystore"),
                        ("Knowledge", "COSMO intents", "Neptune ≈ Spanner Graph")]},
    "bottom_right": {"title": "Page assembly",
                     "items": [("Sponsored products", "separate ads auction, same relevance floor"), ("Variants", "one tile per parent product"),
                               ("Badges", "Prime, deal, Amazon's Choice"), ("Images", "served from CloudFront ≈ Cloud CDN")]},
    "band": {"title": "Logs & labels", "sub": "prices and stock change every minute; labels need position debiasing",
             "lanes": [("seconds", AMB, [("Impressions + position", "scores, model version"), ("Kinesis", "≈ Pub/Sub"),
                                         ("Managed Flink", "≈ Dataflow"), ("Join click / ATC / buy", "same session"),
                                         ("Online features", "CTR, freshness")]),
                       ("days", BRN, [("Logs → S3", "≈ GCS"), ("Debiased labels", "÷ propensity"), ("LLM relevance judge", "distilled → cross-encoder"),
                                      ("Retrain L1 / L2", "SageMaker ≈ Vertex"), ("Interleaving → A/B", "then ramp")])]},
    "left_bottom": {"title": "Why debias", "draw": position_bias},
    "labels": {"1": "query", "exit": "scrapers", "3": "scatter", "3b": "~10k candidates", "4": "features", "5": "scores per head",
               "6": "filter", "6b": "survivors", "7": "~500", "9": "page", "state": "read offers · features · cached scores",
               "10": "impressions · clicks · buys", "11": "features in seconds", "loop_left": "next query sees fresh features",
               "loop_right": "new rankers (interleaving-tested)"},
}

if __name__ == "__main__":
    write("amazon-search", SPEC)
