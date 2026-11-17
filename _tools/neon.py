"""Neon-on-dark SVG diagram kit: glowing gradient cards, header chips, Lucide icons, labeled curved connectors."""
import base64
import re
from pathlib import Path

ICON_DIR = Path(__file__).resolve().parent / "icons"
FONT_DIR = Path(__file__).resolve().parent / "fonts"
CLOUD_DIR = Path(__file__).resolve().parent / "cloud-icons"  # official AWS / GCP architecture icons (gitignored)
SANS = "'Plus Jakarta Sans', 'Liberation Sans', Arial, sans-serif"
MONO = "'JetBrains Mono', 'DejaVu Sans Mono', monospace"
BG = "#07090d"
CARD = "#0c0f15"
TXT = "#f1f3f7"
DIM = "#9aa3b2"
CHIP_CH = 8.6  # chip label advance: JetBrains Mono 12.5px (0.6em) + 1px letter-spacing

_icon_cache = {}


def icon_body(name):
    if name not in _icon_cache:
        svg = (ICON_DIR / f"{name}.svg").read_text()
        _icon_cache[name] = re.search(r"<svg[^>]*>(.*)</svg>", svg, re.S).group(1).strip()
    return _icon_cache[name]


def cloud_icon(ref):
    """'aws:amazon-simple-queue-service' / 'gcp:pubsub' → data URI of the official service icon."""
    if ref not in _icon_cache:
        provider, name = ref.split(":", 1)
        svg = (CLOUD_DIR / provider / f"{name}.svg").read_bytes()
        _icon_cache[ref] = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()
    return _icon_cache[ref]


def font_faces():
    """@font-face rules with the woff2 files inlined, so the SVG renders the same as an <img> (e.g. on GitHub)."""
    faces = [("Plus Jakarta Sans", w, f"jakarta-{w}") for w in (400, 500, 600, 700)]
    faces += [("JetBrains Mono", 400, "mono-500"), ("JetBrains Mono", 500, "mono-500"), ("JetBrains Mono", 700, "mono-700")]
    out = []
    for fam, weight, fname in faces:
        b64 = base64.b64encode((FONT_DIR / f"{fname}.woff2").read_bytes()).decode()
        out.append(f"@font-face{{font-family:'{fam}';font-weight:{weight};"
                   f"src:url(data:font/woff2;base64,{b64}) format('woff2')}}")
    return "".join(out)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Neon:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.parts, self.defs = [], []
        self._grads, self._marks = set(), set()

    # ---------- primitives
    def text(self, x, y, s, size=12, color=TXT, weight=400, anchor="start", font=SANS, ls=0, italic=False):
        extra = f' letter-spacing="{ls}"' if ls else ""
        extra += ' font-style="italic"' if italic else ""
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}"{extra}>{esc(s)}</text>'
        )

    def icon(self, name, x, y, size=20, color=TXT, px=1.7, glow=True):
        if ":" in name:  # official cloud service icon, embedded as-is
            self.parts.append(f'<image x="{x}" y="{y}" width="{size}" height="{size}" href="{cloud_icon(name)}"/>')
            return
        sw = px * 24 / size
        f = ' filter="url(#gS)"' if glow else ""
        self.parts.append(
            f'<g transform="translate({x},{y}) scale({size / 24})" fill="none" stroke="{color}" stroke-width="{sw:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"{f}>{icon_body(name)}</g>'
        )

    def _grad(self, c1, c2):
        gid = f"g{c1[1:]}{c2[1:]}"
        if gid not in self._grads:
            self._grads.add(gid)
            self.defs.append(
                f'<linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1">'
                f'<stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/></linearGradient>'
            )
        return gid

    def _mark(self, c):
        mid = f"m{c[1:]}"
        if mid not in self._marks:
            self._marks.add(mid)
            self.defs.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" '
                f'orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9" fill="none" stroke="{c}" stroke-width="1.8" '
                f'stroke-linecap="round" stroke-linejoin="round"/></marker>'
            )
        return mid

    # ---------- components
    def chip(self, x, y, label, icon=None, color=TXT):
        w = (30 if icon else 14) + len(label) * CHIP_CH + 12
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.0f}" height="28" rx="6" fill="#ffffff" fill-opacity="0.05" '
            f'stroke="#ffffff" stroke-opacity="0.18"/>'
        )
        tx = x + 12
        if icon:
            self.icon(icon, x + 9, y + 6, 16, color, glow=False)
            tx = x + 32
        self.text(tx, y + 19, label, 12.5, TXT, 500, font=MONO, ls=1)
        return w

    def card(self, x, y, w, h, c1, c2, label=None, icon=None, sub=None, rx=16, glow=1.0):
        gid = self._grad(c1, c2)
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{CARD}" fill-opacity="0.94"/>')
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="none" stroke="url(#{gid})" '
            f'stroke-width="2" filter="url(#gL)" opacity="{glow}"/>'
        )
        if label:
            self.chip(x + 14, y + 14, label, icon, c1)
        if sub:
            self.text(x + 16, y + 62, sub, 11, DIM)

    def frame(self, x, y, w, h, color, label, icon, sub=None):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="20" fill="none" stroke="{color}" '
            f'stroke-opacity="0.55" stroke-width="1.5" filter="url(#gS)"/>'
        )
        cw = (30 if icon else 14) + len(label) * CHIP_CH + 12
        # mask the frame line behind the chip
        self.parts.append(f'<rect x="{x + 12}" y="{y - 16}" width="{cw + 8:.0f}" height="32" fill="{BG}"/>')
        self.chip(x + 16, y - 14, label, icon, color)
        if sub:
            self.text(x + 28 + cw, y + 5, sub, 11.5, DIM)

    def row(self, x, y, icon, title, lines=(), color=TXT, isz=20, title_size=13.5):
        """Icon + bold title + dim detail lines. Returns the height used."""
        self.icon(icon, x, y, isz, color)
        tx = x + isz + 12
        self.text(tx, y + 14, title, title_size, TXT, 600)
        for i, ln in enumerate(lines):
            self.text(tx, y + 32 + i * 16, ln, 11.5, DIM)
        return 18 + 16 * len(lines)

    def bullets(self, x, y, items, color, gap=21):
        for i, (term, rest) in enumerate(items):
            cy = y + i * gap
            self.parts.append(f'<circle cx="{x + 3}" cy="{cy - 4}" r="2.5" fill="{color}" filter="url(#gS)"/>')
            self.parts.append(
                f'<text x="{x + 14}" y="{cy}" font-family="{SANS}" font-size="12"><tspan fill="{TXT}" font-weight="600">'
                f'{esc(term)}</tspan><tspan fill="{DIM}"> {esc(rest)}</tspan></text>'
            )

    def tile(self, x, y, w, h, icon, title, detail, color, alt=None):
        """`icon` may be a Lucide name or an official cloud icon ("aws:…" / "gcp:…").
        `alt` = (cloud icon ref, label) adds an equivalent-service line at the bottom, e.g. ("aws:amazon-dynamodb", "DynamoDB")."""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#ffffff" fill-opacity="0.035" '
            f'stroke="{color}" stroke-opacity="0.28"/>'
        )
        isz = 28 if ":" in icon else 20
        self.icon(icon, x + 10, y + 8 if isz == 28 else y + 10, isz, color)
        self.text(x + isz + 18, y + 27, title, 13, TXT, 600)
        for i, ln in enumerate(detail):
            self.text(x + 10, y + 52 + i * 15, ln, 11, DIM)
        if alt:
            ref, label = alt
            self.icon(ref, x + 10, y + h - 24, 16)
            self.text(x + 32, y + h - 12, f"≈ {label}", 10.5, DIM, 500)

    def conn(self, d, color, label=None, at=None, dashed=False, both=False, anchor="middle", end=True):
        m = self._mark(color)
        dash = ' stroke-dasharray="6 6"' if dashed else ""
        me = f' marker-end="url(#{m})"' if end else ""
        ms = f' marker-start="url(#{m})"' if both else ""
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"{dash}{me}{ms} filter="url(#gS)"/>'
        )
        if label and at:
            self.parts.append(
                f'<text x="{at[0]}" y="{at[1]}" font-family="{SANS}" font-size="12" font-weight="500" fill="#e5e7eb" '
                f'text-anchor="{anchor}" stroke="{BG}" stroke-width="6" paint-order="stroke">{esc(label)}</text>'
            )

    def pills(self, x, y, items, color, label=None):
        """Row of small service pills (e.g. GCP products). Returns the x after the last pill."""
        if label:
            self.text(x, y + 15, label, 10.5, color, 700, font=MONO, ls=0.5)
            x += len(label) * 7 + 10
        for it in items:
            w = len(it) * 6.4 + 18
            self.parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="21" rx="10.5" fill="{color}" fill-opacity="0.12" '
                f'stroke="{color}" stroke-opacity="0.55"/>'
            )
            self.text(x + w / 2, y + 14.5, it, 11, TXT, 500, anchor="middle")
            x += w + 6
        return x

    def vtext(self, x, y, s, size=12, color=TXT, weight=500):
        self.parts.append(
            f'<text transform="translate({x},{y}) rotate(-90)" font-family="{SANS}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="middle" stroke="{BG}" stroke-width="6" paint-order="stroke">{esc(s)}</text>'
        )

    def badge(self, x, y, n, color="#ffffff"):
        self.parts.append(
            f'<circle cx="{x}" cy="{y}" r="12" fill="{BG}" stroke="{color}" stroke-width="1.6" filter="url(#gS)"/>'
        )
        self.text(x, y + 4.5, str(n), 12.5, TXT, 700, anchor="middle", font=MONO)

    # ---------- output
    def render(self):
        base_defs = (
            '<filter id="gL" x="-10%" y="-10%" width="120%" height="120%"><feGaussianBlur stdDeviation="5" result="b"/>'
            '<feMerge><feMergeNode in="b"/><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
            f'<filter id="gS" filterUnits="userSpaceOnUse" x="-50" y="-50" width="{self.w + 100}" height="{self.h + 100}">'
            '<feGaussianBlur stdDeviation="2.2" result="b"/>'
            '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
            '<pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">'
            '<path d="M40 0H0V40" fill="none" stroke="#ffffff" stroke-opacity="0.045"/></pattern>'
            '<radialGradient id="vig" cx="0.5" cy="0.45" r="0.75"><stop offset="0.6" stop-color="#000" stop-opacity="0"/>'
            '<stop offset="1" stop-color="#000" stop-opacity="0.55"/></radialGradient>'
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}">'
            f"<defs><style>{font_faces()}</style>{base_defs}{''.join(self.defs)}</defs>"
            f'<rect width="{self.w}" height="{self.h}" fill="{BG}"/><rect width="{self.w}" height="{self.h}" fill="url(#grid)"/>'
            f'<rect width="{self.w}" height="{self.h}" fill="url(#vig)"/>'
            + "".join(self.parts)
            + "</svg>"
        )
