---
name: data-driven-figures
description: Options for building figures in this agentfigs workspace from data or code (data files read in the page, generator scripts in Python or Node, results copied from the parent project), and how to keep them reproducible.
---

# Data-driven figures

Choose based on where the data lives and what the parent project already uses. Ask the user if it's unclear.

## Option A: the page reads a data file (default for small data)

Put `data.json` or `data.csv` next to `index.html`. A script in the page fetches it and draws the figure, with
`data-pending` on the root until drawing has finished. Export hashes include the folder, so a changed data file
re-exports automatically. Best when the data is small and stable, and the drawing logic is easiest in JS
(see `plotting`).

## Option B: a generator script writes the figure

A script outputs the finished `index.html`, or an inline SVG inside it. This fits complex layouts computed
offline, or projects with logic in Python or R.

- Put the script next to the figure (`src/<slug>/generate.py`), or in the parent project if it imports project
  code. Note its location and how to run it in a comment at the top of `index.html`.
- Write colors as `var(--fig-*)` in the generated markup, not as hex values, so the theme still applies.
- Run the generator, then snapshot. Exports don't rerun generators.

## Option C: the parent project exports data for figures

The project's own pipeline writes `src/<slug>/data.json`, for example at the end of an analysis step, and the
figure page reads it as in option A. This keeps numbers in sync with results without copying them by hand.
Agree on the file shape and document it in the figure's comment.

## Rules for every option

- Never paste numbers into a figure by hand when a source of truth exists. Read them or generate them.
- Keep paths relative and inside the workspace, so exports and the dashboard can serve them.
- After the data changes, run `npm run export` (current figures are skipped) and spot-check snapshots.
