---
name: new-figure
description: Create or edit a figure in this agentfigs workspace. Covers the root element and size contract, theme tokens, layout techniques, and the snapshot-and-look loop to use until the figure is right.
---

# Creating and editing figures

## Start

```
npm run new -- my-figure --size slide-16x9 --title "Retrieval pipeline"
```

This creates `src/my-figure/index.html` from the template and registers it in `figures.config.json`. Without
`--size`, the `new.size` preset from the config is used. For a custom size, use `--width 900 --height auto`.

## The contract

```html
<link rel="stylesheet" href="../../theme.css">
...
<body>
<main data-figure data-size="slide-16x9"> ... </main>
</body>
```

- `data-size` names a preset in `figures.config.json` (`width`, optional `height`, `fontScale`). Use
  `data-width` / `data-height` for a one-off size; `data-height="auto"` fits the content.
- The root gets its width, its height and `--fig-font-scale` from the tool. Don't set its width or height in CSS.
- Everything drawn must fit inside the root. Snapshots report any overflow.

## Drawing techniques

- **Boxes, text, flows:** HTML and CSS (flex or grid), with arrows drawn using borders or a small inline SVG.
- **Diagrams with arbitrary geometry:** one inline `<svg viewBox="...">` with `width: 100%; height: auto`, which
  scales with the root. Inside SVG, set colors through CSS classes that use tokens (`.edge { stroke: var(--fig-line) }`).
  Gotcha: a CSS rule such as `text { fill: ... }` overrides `fill="..."` attributes, so use classes or `style=""` for
  colors that vary per element.
- **Generated geometry** (many nodes, computed layouts): a `<script>` at the end of `<body>` that builds the SVG.
  Keep the data in the same folder; see `data-driven-figures`.
- **SVG export** only works when the root contains exactly one `<svg>`. Choose that structure if a vector SVG file
  is wanted.

## Style

- Use colors only from tokens: `--fig-accent` (emphasis), `--fig-accent-soft`, `--fig-ink`, `--fig-muted`,
  `--fig-line`, `--fig-border`, `--fig-surface`, `--fig-bg`. Use fonts `--fig-font` and `--fig-font-mono`, and
  the radius `--fig-radius`.
- Size text in `em` so the preset's font scale applies. Inside a scaled SVG, user units scale with the drawing.
- Use the accent sparingly, for the one thing the viewer should notice. Keep everything else neutral.
- Leave whitespace. Align elements to a few shared edges. Prefer direct labels over legends.
- Don't put titles, captions or explanatory paragraphs in the figure unless asked: slides and papers supply those.

## The loop (required)

1. Edit `src/<slug>/index.html`.
2. Run `npm run snapshot -- <slug>`. It prints the PNG path and any `error` or `warn` lines.
3. Open the PNG and look at it: overlaps, clipped text, crowded areas, alignment, balance, unused space.
4. Fix and repeat until it looks finished and reports no errors or warnings. Mention anything left uncertain.

When the figure is done, set `"status": "final"` in its registry entry if the user agrees.
