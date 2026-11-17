"""Reusable page layouts for the three standard diagrams (offline grid, online funnel, deployment bands).

Each design's layout file supplies content only; coordinates live here. Layouts match youtube_recsys.py / google_ads.py.
"""
from neon import DIM, MONO, TXT, Neon

ORANGE, ROSE = "#fb923c", "#f43f5e"
VIOLET, PURPLE = "#c084fc", "#8b5cf6"
CYAN, BLUE = "#22d3ee", "#3b82f6"
GREEN, EMER = "#4ade80", "#10b981"
AMBER, ORG2 = "#f59e0b", "#f97316"
RED, CRIM = "#f87171", "#e11d48"
PINK = "#e879f9"
SKY, INDIGO = "#38bdf8", "#6366f1"
TEAL = "#2dd4bf"
YEL = "#facc15"
SLATE, SLATE2 = "#94a3b8", "#64748b"
WHITE = "#e5e7eb"

# fixed colour pairs for the six offline columns
OFFLINE_COLORS = [(SLATE, "#60a5fa"), (CYAN, BLUE), (VIOLET, PURPLE), (ORANGE, ROSE), (PINK, PURPLE), (GREEN, EMER)]


# --------------------------------------------------------------------------- offline
def offline_page(title, subtitle, cols, links, strip, footer):
    """cols: 6 × (label, icon, rows[6 × (icon, title, line1, line2)], pills, internal).
    links: 6 edge labels (A→B, B→C, C→D curve, D→E, E→F, F→strip).
    strip: (label, icon, tiles[5 × (icon, title, [line1, line2])])."""
    s = Neon(1900, 1440)
    s.text(24, 46, title, 26, TXT, 700)
    s.text(24, 72, subtitle, 13.5, DIM)
    pos = [(40, 110), (670, 110), (1300, 110), (40, 690), (670, 690), (1300, 690)]
    for (x, y), (c1, c2), (label, icon, rows, pills, internal) in zip(pos, OFFLINE_COLORS, cols):
        s.card(x, y, 580, 510, c1, c2, label, icon)
        for j, (ic, t, l1, l2) in enumerate(rows):
            s.row(x + 16, y + 62 + j * 62, ic, t, [l1, l2], c1)
        s.pills(x + 16, y + 442, pills, c1, label="GCP")
        s.text(x + 16, y + 490, f"internal: {internal}", 11.5, DIM, italic=True)
    s.conn("M620 365 H668", SLATE, links[0], (644, 355))
    s.conn("M1250 365 H1298", CYAN, links[1], (1274, 355))
    s.conn("M1590 620 C1590 662 330 646 330 688", VIOLET, links[2], (960, 657))
    s.conn("M620 945 H668", ORANGE, links[3], (644, 935))
    s.conn("M1250 945 H1298", PINK, links[4], (1274, 935))
    s.conn("M1590 1200 V1248", GREEN, links[5], (1602, 1229), anchor="start")
    s.conn("M140 1248 V1224 H20 V365 H38", YEL, dashed=True)
    s.vtext(20, 800, "new data → retrain", 12, WHITE)
    label, icon, tiles = strip
    s.card(40, 1250, 1840, 150, YEL, AMBER, label, icon)
    for i, (ic, t, d) in enumerate(tiles):
        s.tile(56 + i * 365, 1300, 350, 84, ic, t, d, YEL)
    s.text(24, 1428, footer, 11.5, DIM)
    return s.render()


# --------------------------------------------------------------------------- online
def _bullet_card(s, x, y, w, h, spec):
    s.card(x, y, w, h, spec["c1"], spec["c2"], spec["label"], spec["icon"])
    by = y + 60
    for line in spec.get("formula", []):
        s.text(x + 16, by + 6, line, 12.5, spec["c1"], 700, font=MONO)
        by += 22
    if spec.get("formula"):
        by += 14
    s.bullets(x + 16, by, spec["bullets"], spec["c1"], gap=spec.get("gap", 24))
    if spec.get("pills"):
        s.pills(x + 16, y + h - 92 if h > 300 else y + h - 36, spec["pills"], spec["c1"])
    if spec.get("foot"):
        s.text(x + 16, y + h - 34, spec["foot"], 11.5, DIM)


def _latency_card(s, x, y, w, h, spec):
    s.card(x, y, w, h, SLATE, SLATE2, spec["label"], "timer")
    s.text(x + 16, y + 56, spec["title"], 12.5, TXT, 600)
    total = sum(ms for ms, _, _ in spec["segs"])
    bx, bw = x + 16, w - 32
    for ms, lab, c in spec["segs"]:
        sw = bw * ms / total
        s.parts.append(f'<rect x="{bx:.1f}" y="{y + 68}" width="{sw - 2:.1f}" height="16" rx="3" fill="{c}" fill-opacity="0.85"/>')
        if lab and len(f"{lab} {ms}") * 5.8 < sw:  # label only segments wide enough to hold it
            s.text(bx + 1, y + 99, f"{lab} {ms}", 10.5, c, 500)
        bx += sw
    s.text(x + 16, y + 122, "FALLBACKS", 10.5, SLATE, 700, font=MONO, ls=0.5)
    s.bullets(x + 16, y + 142, spec["fallbacks"], SLATE, gap=19)
    s.pills(x + 16, y + h - 36, spec.get("pills", ["Cloud Monitoring", "Cloud Trace"]), SLATE)


def online_page(spec):
    """spec keys: title, sub (2 lines), funnel [6 × (name, count)], frame (label, icon), surfaces [6 × (icon, title, [l1, l2])],
    surfaces_foot, edge [bullets], row_a (card, tiles_card, card), row_b [4 cards], row_c [card, card, latency],
    right [6 × (label, icon, color, bullets[, (aws icon, label)])], arrows {3..8[, 9]: label}.
    Optional: legend [(n, text)], edge_pills [[pill]], edge_alt (aws icon, label), feedback_bus label (canvas grows to 1500)."""
    bus = spec.get("feedback_bus")
    s = Neon(1900, 1500 if bus else 1470)
    s.text(24, 46, spec["title"], 26, TXT, 700)
    s.text(24, 72, spec["sub"][0], 13.5, DIM)
    s.text(24, 92, spec["sub"][1], 13.5, DIM)

    if spec.get("legend"):  # badge legend: [(n, text)], two columns
        s.card(24, 112, 516, 193, WHITE, SLATE2, "REQUEST PATH · BADGES", "route")
        half = (len(spec["legend"]) + 1) // 2
        for k, (n, t) in enumerate(spec["legend"]):
            cx, cy = 52 + (k // half) * 252, 172 + (k % half) * 26
            s.badge(cx, cy, n)
            s.text(cx + 20, cy + 4.5, t, 12, TXT if n <= 8 else "#99f6e4", 500)

    s.card(560, 100, 1316, 205, SLATE, SLATE2, "FUNNEL · ILLUSTRATIVE COUNTS", "list-filter")
    colors = [SLATE, ORANGE, RED, PINK, AMBER, GREEN]
    for i, ((name, cnt), c, h) in enumerate(zip(spec["funnel"], colors, (112, 92, 76, 62, 50, 38))):
        x = 590 + i * 212
        s.parts.append(f'<rect x="{x}" y="{218 - h / 2}" width="200" height="{h}" rx="10" fill="{c}" fill-opacity="0.16" '
                       f'stroke="{c}" stroke-width="1.6" filter="url(#gS)"/>')
        s.text(x + 100, 224, cnt, 15 if len(cnt) < 14 else 12.5, TXT, 700, anchor="middle")
        s.text(x + 100, 292, name, 12, DIM, 500, anchor="middle")
        if i < 5:
            s.conn(f"M{x + 202} 218 H{x + 210}", c)

    s.frame(270, 330, 1230, 1150 if bus else 1120, AMBER, *spec["frame"])
    s.card(24, 340, 222, 680, WHITE, SLATE, "SURFACES", "monitor-play")
    for i, (ic, t, d) in enumerate(spec["surfaces"]):
        s.row(40, 400 + i * 98, ic, t, d, WHITE)
    s.text(40, 1000, spec["surfaces_foot"], 11.5, DIM)
    s.card(24, 1060, 222, 390, SKY, SLATE, "EDGE", "router")
    s.bullets(40, 1120, spec["edge"], SKY, gap=26)
    for k, row in enumerate(spec.get("edge_pills", [])):
        s.pills(40, 1312 + k * 27, row, SKY)
    if spec.get("edge_alt"):
        ref, label = spec["edge_alt"]
        s.icon(ref, 40, 1414, 16)
        s.text(62, 1426, f"≈ {label}", 10.5, DIM, 500)

    a1, tiles, a3 = spec["row_a"]
    _bullet_card(s, 290, 350, 270, 360, a1)
    s.card(600, 350, 580, 360, tiles["c1"], tiles["c2"], tiles["label"], tiles["icon"])
    for i, (ic, t, d) in enumerate(tiles["tiles"]):
        s.tile(616 + (i % 3) * 188, 400 + (i // 3) * 128, 176, 118, ic, t, d, tiles["c1"])
    s.text(616, 680, tiles["foot"], 12, DIM)
    _bullet_card(s, 1220, 350, 260, 360, a3)

    for (x, w), card in zip([(290, 350), (680, 280), (1000, 240), (1280, 200)], spec["row_b"]):
        _bullet_card(s, x, 770, w, 360, card)
    c1, c2, lat = spec["row_c"]
    _bullet_card(s, 290, 1180, 380, 250, c1)
    _bullet_card(s, 690, 1180, 380, 250, c2)
    _latency_card(s, 1090, 1180, 390, 250, lat)

    for y, h, (lab, ic, c, items, *alt) in zip((340, 560, 740, 960, 1130, 1310), (190, 150, 190, 140, 150, 140), spec["right"]):
        s.card(1540, y, 336, h, c, SLATE2, lab, ic)
        s.bullets(1556, y + 60, items, c, gap=22)
        if alt:  # AWS equivalent, right-aligned in the header row
            ref, label = alt[0]
            x0 = 1860 - 22 - (len(label) + 2) * 5.7
            s.icon(ref, x0, y + 20, 16)
            s.text(x0 + 22, y + 32, f"≈ {label}", 10.5, DIM, 500)
        s.conn(f"M1520 {y + 40} H1538", c)
    s.conn(f"M1520 360 V{1470 if bus else 1440}", SLATE, dashed=True, end=False)
    s.vtext(1520, 1120, "gRPC to shared services", 12, "#cbd5e1")

    L = spec["arrows"]
    s.conn("M246 430 H288", WHITE); s.badge(267, 408, 1)
    s.conn("M560 430 H598", a1["c1"]); s.badge(579, 408, 2)
    s.conn("M1180 520 H1218", tiles["c1"], L[3], (1199, 556)); s.badge(1199, 494, 3)
    s.conn("M1350 710 V740 H465 V768", a3["c1"], L[4], (880, 734)); s.badge(760, 740, 4)
    rb = spec["row_b"]
    s.conn("M640 950 H678", rb[0]["c1"], L[5], (659, 975)); s.badge(659, 928, 5)
    s.conn("M960 950 H998", rb[1]["c1"], L[6], (979, 975)); s.badge(979, 928, 6)
    s.conn("M1240 950 H1278", rb[2]["c1"], L[7], (1259, 975)); s.badge(1259, 928, 7)
    s.conn("M1380 1130 V1155 H480 V1178", rb[3]["c1"], L[8], (930, 1150)); s.badge(760, 1155, 8)
    if L.get(9):  # users report from any surface → edge → feedback
        s.conn("M248 1300 H288", c1["c1"], dashed=True); s.badge(268, 1278, 9)
        s.text(268, 1330, L[9], 11, "#e5e7eb", 500, anchor="middle")
    else:
        s.conn("M290 1300 H248", c1["c1"], dashed=True); s.badge(269, 1278, 9)
    s.conn("M670 1300 H688", c2["c1"], dashed=True)
    if bus:
        s.conn("M480 1430 V1458 H1516", c1["c1"], bus, (1010, 1462)); s.badge(700, 1458, 10, c1["c1"])
    return s.render()


# --------------------------------------------------------------------------- deployment
XS = [84 + i * 282 for i in range(6)]
TW, TH = 262, 112
ROWS = [350, 477, 604]


def deployment_page(spec):
    """spec keys: title, sub, edge/events/plane/training/ops bands: (label, icon, color, tiles[6 × (icon, title, [l1,l2], alt)]),
    serving: (label, icon, stores[6 × (col,row,icon,title,lines,alt)] in cols 0-1, models[3 × (icon,title,lines,alt)],
    micro[6 × (col,row,icon,title,lines)] in cols 4-5), labels {events, counters, plane_up, gutter, examples, deploy}.
    Conventions: micro (5,0) is the entry service, (4,0)/(4,1) call model rows 0/1, (5,2) is the logger; events band col3 is
    the queue, col2 the stream processor, col1 the fast store, col0 the warehouse; plane col3 publishes to the queue."""
    s = Neon(1900, 1520)
    s.text(24, 46, spec["title"], 26, TXT, 700)
    s.text(24, 72, spec["sub"], 13.5, DIM)
    lab = spec["labels"]

    def band(y, label, icon, color, tiles):
        s.frame(64, y, 1716, 160, color, label, icon)
        for i, (ic, title, lines, alt) in enumerate(tiles):
            s.tile(XS[i], y + 26, TW, TH, ic, title, lines, color, alt)

    band(110, *spec["edge"])
    for i in range(4):
        s.conn(f"M{XS[i] + TW} 192 H{XS[i + 1] - 2}", WHITE)
    s.badge(XS[1] - 10, 172, 1)

    slabel, sicon, stores, models, micro = spec["serving"]
    s.frame(64, 300, 1716, 430, AMBER, slabel, sicon)
    s.text(XS[0], 340, "DATA STORES", 11, SKY, 700, font=MONO, ls=1)
    s.text(XS[2], 340, "MODEL SERVING", 11, PINK, 700, font=MONO, ls=1)
    s.text(XS[4], 340, "MICROSERVICES ON GKE · HPA  (≈ EKS)", 11, AMBER, 700, font=MONO, ls=1)
    for c, r, ic, t, d, alt in stores:
        s.tile(XS[c], ROWS[r], TW, TH, ic, t, d, SKY, alt)
    mw = XS[3] + TW - XS[2]
    for r, (ic, t, d, alt) in enumerate(models):
        s.tile(XS[2], ROWS[r], mw, TH, ic, t, d, PINK, alt)
    for c, r, ic, t, d in micro:
        s.tile(XS[c], ROWS[r], TW, TH, ic, t, d, AMBER)
    s.conn(f"M{XS[4] + TW // 2} 248 V286 H{XS[5] + TW // 2} V{ROWS[0] - 2}", WHITE); s.badge(XS[4] + TW // 2 + 22, 272, 2)
    s.conn(f"M{XS[5]} {ROWS[0] + 56} H{XS[4] + TW + 2}", AMBER); s.badge(XS[5] - 10, ROWS[0] + 34, 3)
    s.conn(f"M{XS[4]} {ROWS[0] + 56} H{XS[3] + TW + 2}", PINK)
    s.conn(f"M{XS[4]} {ROWS[1] + 56} H{XS[3] + TW + 2}", PINK); s.badge(XS[4] - 10, ROWS[1] + 84, 4)

    band(760, *spec["events"])
    for i in (3, 2):
        s.conn(f"M{XS[i]} 842 H{XS[i - 1] + TW + 2}", YEL)
    for i in (3, 4):
        s.conn(f"M{XS[i] + TW} 842 H{XS[i + 1] - 2}", YEL)
    s.conn(f"M{XS[2] + 40} 898 V910 H{XS[0] + 200} V900", YEL)
    s.conn(f"M{XS[5] + TW // 2} {ROWS[2] + TH} V744 H{XS[3] + TW // 2} V784", AMBER, lab["events"], (XS[4] + 110, 736))
    s.badge(XS[4] + 20, 744, 5)
    s.conn(f"M{XS[1] + TW // 2} 786 V{ROWS[2] + TH + 2}", YEL, lab["counters"], (XS[1] + TW // 2 + 10, 750), anchor="start")
    s.badge(XS[1] + TW // 2 - 22, 752, 6)

    band(950, *spec["plane"])
    s.conn(f"M{XS[3] + TW // 2} 974 V902", spec["plane"][2], lab["plane_up"], (XS[3] + TW // 2 + 10, 940), anchor="start")
    s.badge(XS[3] + TW // 2 - 22, 940, 7)
    s.conn(f"M64 1032 H36 V406 H{XS[0] - 2}", spec["plane"][2])
    s.vtext(36, 700, lab["gutter"], 12, "#f5d0fe")
    s.badge(36, 1000, 8)

    band(1140, *spec["training"])
    for i in (0, 1, 2):
        s.conn(f"M{XS[i] + TW} 1222 H{XS[i + 1] - 2}", ORANGE)
    s.conn("M330 900 V925 H356 V1164", YEL, lab["examples"], (366, 1132), anchor="start")
    s.badge(356, 1030, 9)
    s.conn("M1780 1222 H1830 V520 H1782", GREEN)
    s.vtext(1850, 860, lab["deploy"], 12, "#d1fae5")
    s.badge(1830, 1190, 10)

    band(1330, *spec["ops"])
    return s.render()


def write(out, pages, png_dir=None):
    """pages: [(name, svg, height)]. Writes <out>/<name>.svg, optional PNG previews."""
    from render_png import svg_to_png
    out.mkdir(exist_ok=True)
    for name, svg, h in pages:
        (out / f"{name}.svg").write_text(svg)
        print(out / f"{name}.svg")
        if png_dir:
            svg_to_png(svg, f"{png_dir}/{out.name}_{name}.png", 1900, h)
