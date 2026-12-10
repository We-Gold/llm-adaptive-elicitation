# Figures

The paper's figures and diagrams, made with [agentfigs](https://www.npmjs.com/package/agentfigs).

```
npm install          # first time only
npm run dashboard    # browse and export figures (or `make figures` from the repo root)
npm run export       # write every figure to exports/ (not committed)
```

To make or change figures, start your coding agent inside this folder and ask in plain language,
for example: "Make a paper-full diagram of how the elicitor picks the next question."

## Sizes

The paper has two columns. Pick the preset by where the figure goes:

| Preset | Use |
|---|---|
| `paper-column` | one column wide, height fits the content |
| `paper-column-square` | one column wide and square, for plots that need the height |
| `paper-full` | spans both columns, at the top or bottom of a page (`figure*` in LaTeX) |

The widths keep text the same size in both: with 15px text, a 440px figure scaled to a 3.25in column and a 912px
figure scaled to a 6.75in text width both print their text at about 8pt. Include figures at the full column or text
width (`width=\columnwidth` / `width=\textwidth`) so this holds.

## Colors

`theme.css` keeps the agentfigs defaults for text, lines and the accent, and adds one token per method
(`--fig-explicit`, `--fig-implicit`, `--fig-wang`, `--fig-random`, `--fig-oracle`) with the colors from
`notebooks/presentation_figures.py`, so each method has the same color in every chart and diagram.

## Data

Charts read a `data.json` next to their `index.html`, written from the run results by the project's code rather than
copied by hand. These files are committed, so figures render without the experiment outputs. The script that writes
them isn't set up yet.

## Result charts and tables

The presentation notebook's `fig_*` and `table_*` charts are external figures: `src/<name>/figure.svg`, in the
`results` collection. `make figures-results` (or `make bundle`) rewrites them from the current results, and
`make figures-export` turns them into vector PDFs in `exports/` for LaTeX. Don't edit these SVGs by hand. You can
change their titles and status in `figures.config.json`, and those edits are kept.
