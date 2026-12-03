---
name: export
description: Export figures from this agentfigs workspace to PNG, JPEG, PDF, SVG or standalone HTML, choose formats and resolution, and use the results in PowerPoint, Keynote, LaTeX or the web.
---

# Exporting figures

```
npm run export                         # every figure, configured formats
npm run export -- my-figure other      # some figures
npm run export -- my-figure --formats png,svg
npm run export -- --force              # re-render even if current
```

Files go to `exports/<slug>.<ext>` (gitignored). An export is skipped when the figure, the theme, `shared/`, and
the relevant settings haven't changed since the last run. The output lists each written file, `current` lines for
skipped ones, `error` lines for formats that couldn't be written, and `warn` lines for files that may not look
right. Each line says what to do. Failures and warnings are saved, so `npm run list` and the dashboard show them too,
and a failed format is retried on the next export.

## Settings (`figures.config.json`)

```json
"export": { "formats": ["png", "pdf"], "pngScale": 6, "jpegQuality": 92, "transparent": false, "outDir": "exports" }
```

- A per-figure override goes in the registry: `"figures": { "my-figure": { "export": { "formats": ["png", "svg"] } } }`.
- `pngScale` multiplies the CSS pixel size, so a 1280-wide figure at 6 becomes 7680 px. It is lowered
  automatically if an image side would pass 16,000 px.
- `transparent` drops the background in PNGs.

## Formats

| Format | Notes |
|---|---|
| `png` | Raster at `pngScale`. Safe everywhere. |
| `jpeg` | Raster, no transparency. Smaller files for photos and gradients. |
| `pdf` | Vector, one page exactly the figure's size. Best for LaTeX (`\includegraphics`) and print. |
| `svg` | Vector, with styles inlined. Only works when the root holds exactly one `<svg>`, or for an external `figure.svg`, which is copied as is. Good for PowerPoint, Keynote and the web. |
| `html` | A single self-contained file, with stylesheets, scripts and images inlined. Data the page fetches at runtime is not inlined. |

For PowerPoint or Keynote, insert the SVG or PDF to stay sharp at any size; the PNG is the fallback.
For LaTeX, use the PDF.
