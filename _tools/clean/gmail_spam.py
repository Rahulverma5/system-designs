"""Gmail spam & phishing — clean hub view of one incoming email (writes gmail-spam/online-clean.svg)."""
from kit import AMB, BLU, BRN, FAINT, GRN, INK, LINE, MUTED, OCH, RED, TEAL, VIO, M, gauss, write


def score_chart(c, box):
    ox, oy, ow, oh = box
    x0, x1, y0, y1 = ox + 30, ox + ow - 30, oy + 60, oy + 190
    def pts(mu, sd, amp, tail):
        out = []
        for k in range(101):
            u = k / 100
            v = gauss(u, mu, sd, amp) + gauss(u, *tail)
            out.append((x0 + u * (x1 - x0), y1 - v * (y1 - y0)))
        return out
    ham, spam = pts(0.18, 0.11, 1.0, (0.5, 0.13, 0.13)), pts(0.84, 0.09, 0.8, (0.55, 0.1, 0.08))
    tx = x0 + 0.62 * (x1 - x0)
    c.poly(ham, GRN, 0.14, GRN, close_to=y1)
    c.poly(spam, RED, 0.14, RED, close_to=y1)
    c.poly([p for p in ham if p[0] >= tx], AMB, 0.55, close_to=y1)
    c.line(f"M{x0} {y1} H{x1}")
    c.line(f"M{tx:.1f} {y0 - 4} V{y1 + 4}", INK, 1.4, "3 3")
    c.t(tx + 6, y0 + 6, "τ", 13, INK, 700, font=M)
    c.t(x0 + 0.31 * (x1 - x0), y0 + 14, "legit mail", 11.5, GRN, 600)
    c.t(x1, y0 + 14, "spam", 11.5, RED, 600, a="end")
    c.t(x0, y1 + 16, "0", 10.5, FAINT)
    c.t(x1, y1 + 16, "1  P(spam)", 10.5, FAINT, a="end")
    c.t(tx, y1 + 30, "orange = false positives, capped by τ", 11, AMB, 600, a="middle")


def personalize(c, box):
    x, y, w, h = box
    for i, (hd, r) in enumerate([("History", "this user's reports"), ("Contacts", "known correspondents"), ("Prefs", "wanted newsletters?")]):
        c.item(x + 18, y + 50 + i * 24, hd, r)
    c.t(x + 18, y + 132, "τᵤ moves, phishing bar never does", 11.5, VIO, 600)


def why(c, box):
    x, y = box[0], box[1]
    notes = ["Cost rises left → right;", "volume falls just as fast.", "", "The engine is stateless;", "all memory lives in",
             "shared state below it.", "", "Decisions do not end at", "delivery (⑨).", "", "Two loops: reputation in",
             "minutes, models in days.", "", "Thresholds are set for", "recall at a fixed", "false-positive rate (⑧)."]
    for i, n in enumerate(notes):
        c.t(x + 18, y + 50 + i * 20, n, 12.5, INK if n and not n[0].islower() else MUTED, 500)


SPEC = {
    "title": "How Gmail decides on one email",
    "sub": "Cheap checks first, models only on what survives, and users close the loop within minutes. One message traced ① → ⑪; numbers illustrative.",
    "legend": ["request path", "feedback", "mail exits"],
    "svc_note": "≈ grey service names: GCP first, AWS equivalent after ≈",
    "left_top": {"title": "Senders", "items": [("Mail providers", "one-to-one"), ("Bulk senders", "newsletters, receipts"),
                                               ("Spammers", "botnets, fresh domains"), ("Phishers", "look-alike brands")]},
    "left_mid": {"title": "Gate", "sub": "< 50 ms",
                 "items": [("IP reputation", "known-bad → drop"), ("Rate limits", "per IP / sender"), ("SPF · DKIM", "allowed + signed?"),
                           ("DMARC", "From domain aligned?"), ("Bulk rules", "auth + 1-click unsub"), ("TLS · PTR", "transport hygiene")],
                 "svc": ["Cloud DNS · TCP LB :25 · Cloud Armor", "≈ Route 53 · NLB · Shield"],
                 "note": ["Most abusive traffic ends here:", "rejecting is cheaper than scanning"]},
    "top_a": {"title": "Analyzers · in parallel", "sub": "join by ~60 ms",
              "items": [("Text", "robust char-level + Transformer"), ("URLs", "Safe Browsing, look-alikes"), ("Attachments", "type, macros → sandbox"),
                        ("Images", "OCR, logo impersonation"), ("Campaign", "near-duplicate fingerprint")]},
    "top_b": {"title": "Model fleet", "sub": "batched",
              "items": [("Content models", "text + image on TPU"), ("Phishing model", "brand + credential pages"),
                        ("Reputation models", "light, on CPU"), ("Sandbox", "async, risky files only")],
              "svc": "Cloud TPU on GKE ≈ Inf2 / SageMaker"},
    "hub": {"title": "Verdict engine", "sub": "GKE · per region · stateless",
            "steps": ["authenticated mail arrives", "fan out to analyzers", "batch features to models",
                      "apply admin / user policy", "shift threshold for this user", "pick the cheapest-error action"],
            "formulas": [("z = Σ wₖ · logit(pₖ)", "#e5e7eb", 76), ("p = σ(a·z + b)", "#e5e7eb", 100), ("calibrated per class", "note", 120),
                         ("phish ≥ τ_p → warn", "#fca5a5", 152), ("spam  ≥ τᵤ  → folder", "#fcd34d", 176), ("τ: max recall at FPR cap", "note", 196)],
            "budget": "p99 budget ≈ 200 ms",
            "segs": [(50, "gate 50", "#9ca3af"), (60, "analyze 60", "#f59e0b"), (5, "", "#f87171"), (30, "score 30", "#a78bfa"),
                     (10, "", "#4ade80"), (45, "store 45", "#60a5fa")]},
    "right_a": {"title": "Policy", "items": [("Admin rules", "Workspace orgs"), ("Allow / block", "user + admin lists"),
                                             ("Quarantine", "admin review"), ("Filters", "user rules")], "svc": "Spanner ≈ Aurora"},
    "right_b": {"title": "Personalize", "draw": personalize},
    "decision": {"title": "Decision", "sub": "illustrative scores", "draw": score_chart, "out_y": 236,
                 "outcomes": [(RED, "Reject at SMTP", "5xx; sender learns why"), (RED, "Spam folder", "kept 30 days, rescuable"),
                              (AMB, "Inbox + warning", "suspected phishing banner"), (BLU, "Promotions / Updates", "tab, not a spam call"),
                              (GRN, "Inbox", "clean")]},
    "state": {"title": "Shared state · read on every message",
              "cells": [("Reputation", "IP / domain / sender", "Bigtable ≈ DynamoDB"), ("Counters", "rates, campaigns", "Memorystore ≈ ElastiCache"),
                        ("Threat lists", "bad URLs, file hashes", "Safe Browsing ≈ GuardDuty"), ("Mailbox", "metadata, labels", "Spanner ≈ Aurora"),
                        ("Bodies", "messages, attachments", "Cloud Storage ≈ S3")]},
    "bottom_right": {"title": "After delivery · Gmail keeps deciding",
                     "items": [("Click-time re-check", "link re-scanned when opened"), ("Retroactive move", "campaign confirmed later → pulled from inboxes"),
                               ("Banners", "warning shown in every client"), ("Notify", "push via FCM ≈ SNS")]},
    "band": {"title": "Feedback loops", "sub": "the system's real defence: attackers adapt daily",
             "lanes": [("minutes", AMB, [("Report spam / Not spam", "users, all clients"), ("Pub/Sub", "≈ Kinesis"), ("Dataflow", "≈ Managed Flink"),
                                         ("Aggregate per sender + campaign", "votes weighted by reporter trust"), ("Reputation update", "Bigtable")]),
                       ("days", BRN, [("Labels", "reports, analysts, spam traps"), ("BigQuery", "≈ Redshift"), ("Retrain on TPU", "+ adversarial variants"),
                                      ("Shadow → canary", "FPR per slice"), ("Model fleet", "new version")])]},
    "left_bottom": {"title": "Why this shape", "draw": why},
    "labels": {"1": "SMTP :25", "exit": "5xx", "3": "fan-out", "3b": "signals", "4": "features", "5": "P(spam · phish · malware)",
               "6": "check", "6b": "overrides", "7": "τᵤ", "9": "deliver", "state": "read reputation · write counters",
               "10": "reports · rescues", "11": "reputation in minutes", "loop_left": "next mail meets the new reputation",
               "loop_right": "new model versions"},
}

if __name__ == "__main__":
    write("gmail-spam", SPEC)
