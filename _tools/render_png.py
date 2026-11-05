"""Render diagram HTML to PNG with headless Chrome, then trim the extra bottom rows (pure stdlib)."""
import struct, subprocess, tempfile, zlib
from pathlib import Path

SCALE, PAD = 2, 200  # device scale; extra window height for Chrome's hidden UI

def crop_bottom(path, height_px):
    data = Path(path).read_bytes()
    pos, chunks = 8, []
    while pos < len(data):
        n, typ = struct.unpack(">I4s", data[pos:pos + 8])
        chunks.append((typ, data[pos + 8:pos + 8 + n]))
        pos += 12 + n
    ihdr = chunks[0][1]
    w, h, depth, ctype = struct.unpack(">IIBB", ihdr[:10])
    bpp = {2: 3, 6: 4}[ctype] * depth // 8
    raw = zlib.decompress(b"".join(c for t, c in chunks if t == b"IDAT"))
    # rows only reference earlier rows, so dropping trailing rows is safe
    raw = raw[: (w * bpp + 1) * height_px]
    def chunk(t, c):
        return struct.pack(">I", len(c)) + t + c + struct.pack(">I", zlib.crc32(t + c) & 0xFFFFFFFF)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">II", w, height_px) + ihdr[8:])
    out += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(out)

FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700'
         '&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap">')


def svg_to_png(svg, png, w, h):
    """Wrap an SVG string in a page with the diagram fonts and screenshot it to `png`."""
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "page.html"
        html.write_text(f'<html><head>{FONTS}</head><body style="margin:0;background:#07090d">{svg}</body></html>')
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                        f"--force-device-scale-factor={SCALE}", f"--window-size={w},{h + PAD}",
                        "--virtual-time-budget=8000",  # let web fonts load before the shot
                        f"--screenshot={Path(png).resolve()}", f"file://{html}"], check=True,
                       stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    crop_bottom(png, h * SCALE)
