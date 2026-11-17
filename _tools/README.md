# Diagram tooling

- `neon.py`: neon-on-dark SVG kit (cards, header chips, icon rows, tiles, pills, labeled connectors, badges).
  - Fonts in `fonts/` and all icons are embedded into every SVG, so it renders the same on GitHub.
  - Icons can be Lucide names (`"database"`) or official cloud icons (`"aws:amazon-simple-queue-service"`, `"gcp:pubsub"`).
- `layouts/<design>.py`: one layout per design; writes `<design>/offline.svg`, `online.svg` and `deployment.svg`. Shared geometry for spec-driven layouts lives in `layouts/_template.py` (used by `amazon_recs.py`, `amazon_fraud.py`, `amazon_forecasting.py`): the design script supplies only content.
- `clean/`: the light **clean hub** style (`<design>/online-clean.svg`). `clean/kit.py` holds the fixed page geometry (hub card, neighbours, shared state, feedback band, numbered path ① → ⑪); each `clean/<design>.py` supplies a content spec plus small chart callbacks. No icons or fonts are embedded, so it needs no setup: `cd _tools/clean && python3 amazon_fraud.py`.
- `render_png.py`: optional PNG export via headless Chrome (`python3 _tools/layouts/<design>.py --png`).

## Setup (icon sets are gitignored)

```bash
cd _tools

# Lucide icons
curl -sS https://registry.npmjs.org/lucide-static/-/lucide-static-0.460.0.tgz | tar xz package/icons \
  && mv package/icons icons && rm -rf package

# Official AWS Architecture Icons + Google Cloud icons → cloud-icons/{aws,gcp}/<normalized-name>.svg
# AWS: https://aws.amazon.com/architecture/icons/ (quarterly "Icon package" zip)
# GCP: https://cloud.google.com/icons (core-products, category, legacy zips)
mkdir -p cloud-icons/_dl && cd cloud-icons/_dl
curl -sS -o aws.zip "https://d1.awsstatic.com/onedam/marketing-channels/website/public/shared/architecture-icon-release/Icon-package_07312026.5846e92413caa21490223536cc97f1269e44fa92.zip"
for z in core-products-icons category-icons google-cloud-legacy-icons; do
  curl -sS -o gcp-$z.zip https://services.google.com/fh/files/misc/$z.zip; done
python3 -I - <<'EOF'
import re, zipfile
from pathlib import Path
norm = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
for d in ("../aws", "../gcp"): Path(d).mkdir(exist_ok=True)
zf = zipfile.ZipFile("aws.zip")
for n in zf.namelist():
    if "__MACOSX" in n or not n.endswith(".svg"): continue
    p = Path(n)
    if "Architecture-Service-Icons" in n and p.stem.endswith("_64"):
        out = norm(re.sub(r"^Arch_", "", p.stem[:-3]))
    elif "Resource-Icons" in n and p.stem.endswith("_48"):
        out = "res-" + norm(re.sub(r"^Res_", "", p.stem[:-3]))
    else: continue
    Path(f"../aws/{out}.svg").write_bytes(zf.read(n))
for z in Path(".").glob("gcp-*.zip"):
    zf = zipfile.ZipFile(z)
    for n in zf.namelist():
        if "__MACOSX" in n or not n.endswith(".svg"): continue
        out = norm(Path(n).stem.replace("-512-color-rgb", "").replace("-512-color", ""))
        Path(f"../gcp/{out}.svg").write_bytes(zf.read(n))
EOF
cd .. && rm -rf _dl
```

The icons are used under each vendor's terms for architecture diagrams.
