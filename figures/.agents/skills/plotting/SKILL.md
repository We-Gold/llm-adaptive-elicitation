---
name: plotting
description: Make charts in this agentfigs workspace with a plotting library (Observable Plot, Vega-Lite, D3, ECharts and similar) or hand-drawn SVG, styled with the theme tokens and exported like any other figure.
---

# Plotting

Charts are ordinary figures: a page with a `data-figure` root that draws a chart inside it.

## Choosing an approach

| Need | Use |
|---|---|
| A few bars or points with exact control | Hand-written inline SVG (see `src/example/`) |
| Standard statistical charts from data | Observable Plot: concise and produces clean SVG |
| A declarative spec, possibly shared with Python (Altair) | Vega-Lite via vega-embed, with the SVG renderer |
| Custom or unusual visualizations | D3 |

Prefer libraries that render to **SVG**: it stays vector in PDF and allows SVG export. Canvas output is raster in
every format.

## Loading a library

Pin an exact version from a CDN, or vendor the file into `shared/vendor/` for offline rendering:

```html
<script type="module">
  import * as Plot from "https://cdn.jsdelivr.net/npm/@observablehq/plot@0.6.17/+esm";
  const root = document.querySelector('[data-figure]');
  const css = (name) => getComputedStyle(root).getPropertyValue(name).trim();
  const data = await (await fetch('data.csv')).text();   // data lives next to index.html
  // ... parse, then:
  root.append(Plot.plot({
    width: root.clientWidth, height: root.clientHeight,
    style: { fontFamily: css('--fig-font'), fontSize: '1em', color: css('--fig-ink') },
    marks: [Plot.barX(rows, { x: 'value', y: 'name', fill: css('--fig-line') })],
  }));
  root.removeAttribute('data-pending');
</script>
```

- Because rendering is asynchronous, put `data-pending` on the root and remove it when drawing has finished.
  Exports wait for that.
- Read colors from the tokens with `getComputedStyle`, as shown above, so charts follow the theme. Reserve
  `--fig-accent` for the series or point that matters.
- Size the chart from the root (`root.clientWidth`, `root.clientHeight`), which the size preset fixes.
- For SVG export, the root must end up holding exactly one `<svg>`. Some libraries wrap the SVG in a `<figure>`
  or `<div>`; append the inner SVG instead.

Snapshot and look after every change, as with any figure.
