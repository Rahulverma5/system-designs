# Diagram tooling

- `neon.py` — neon-on-dark SVG kit (cards, header chips, icon rows, tiles, labeled connectors, badges). Fonts in `fonts/` are embedded into every SVG, so it renders the same on GitHub.
- `layouts/<design>.py` — one layout per design; writes `<design>/offline.svg` and `<design>/online.svg`.
- `render_png.py` — optional PNG export via headless Chrome (`python3 _tools/layouts/<design>.py --png`).

Setup (icons are gitignored):

```bash
cd _tools && curl -sS https://registry.npmjs.org/lucide-static/-/lucide-static-0.460.0.tgz | tar xz package/icons \
  && mv package/icons icons && rm -rf package
```
