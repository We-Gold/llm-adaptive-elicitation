---
name: external-figures
description: Bring figures made outside this agentfigs workspace (matplotlib, seaborn, ggplot2, other tools) into it so they appear in the dashboard and export with the rest, and match their styling to the theme.
---

# External figures

A folder holding `figure.svg`, `figure.png`, `figure.jpg` or `figure.webp` (and no `index.html`) is an external
figure. It shows in the dashboard, takes tags and status, and exports like other figures:

- **SVG source:** rendered as vector, so PNG uses `pngScale` and PDF stays vector. Prefer this.
- **Raster source:** exported at its native pixel size. PDF wraps the image. SVG export is not available.

`npm run check` registers new folders. Give the figure a title in the registry.

## Writing into the workspace

How to save depends on the parent project; pick what fits and tell the user. Any of these work:

```python
# matplotlib: write straight into the workspace (path relative to the script)
fig.savefig("figures/src/loss-curve/figure.svg", bbox_inches="tight")
```

```r
ggsave("figures/src/effects/figure.svg", plot, width = 7, height = 4)
```

- Prefer SVG output. Use a raster format only for images, heatmaps with many cells, or very dense scatter plots.
- If a script produces the figure, note its location and how to run it in the registry entry's `title`, or in a
  `README.md` next to the figure.

## Matching the theme

Read the tokens from `theme.css` so external plots use the same palette and fonts:

```python
import re, matplotlib as mpl
tokens = dict(re.findall(r"(--fig-[\w-]+)\s*:\s*([^;]+);", open("figures/theme.css").read()))
mpl.rcParams.update({
    "axes.prop_cycle": mpl.cycler(color=[tokens["--fig-accent"], tokens["--fig-line"], tokens["--fig-muted"]]),
    "text.color": tokens["--fig-ink"], "axes.labelcolor": tokens["--fig-muted"],
    "axes.edgecolor": tokens["--fig-border"], "xtick.color": tokens["--fig-muted"], "ytick.color": tokens["--fig-muted"],
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
})
```

`svg.fonttype: none` keeps text as text in the SVG, so it renders with the theme's system fonts.

If the figure is simple, such as a few bars or a line, consider rebuilding it as an HTML figure with the data
exported instead (see `data-driven-figures`). It will match the theme exactly.
