---
name: theme
description: Change the shared look of all figures in this agentfigs workspace (colors, fonts, base text size, radius, size presets) through theme.css tokens and config presets, and verify every figure afterwards.
---

# Theme

`theme.css` defines `--fig-*` custom properties on `:root`, plus base rules for `[data-figure]`. Every figure links
it, so a token change restyles all of them. The dashboard's Theme panel edits these same values in place.

## Tokens

| Token | Role |
|---|---|
| `--fig-accent`, `--fig-accent-soft` | Emphasis, and the tint behind emphasized items |
| `--fig-ink`, `--fig-muted` | Primary and secondary text |
| `--fig-line`, `--fig-border` | Connectors and arrows; dividers and outlines |
| `--fig-surface`, `--fig-bg` | Box fills; figure background |
| `--fig-font`, `--fig-font-mono`, `--fig-font-size` | Typefaces and the base size |
| `--fig-radius` | Corner radius |

## Changing the theme

- Change a value: edit it in `theme.css`, keeping the token names. Figures depend on the names.
- Add a token: add it to `:root` with a comment giving its role, then use it in figures as `var(--fig-new-name)`.
  Avoid one-off tokens for a single figure; put those values in the figure's own `<style>`.
- Fonts: a web font must be available offline when rendering, so put the files in `shared/fonts/` and add an
  `@font-face` in `theme.css` that points to `shared/fonts/...` relative to `theme.css`.
- Text scale per output: edit `fontScale` on the size presets in `figures.config.json`. For example, raise it for
  slides that will be projected.

## Verify

Run `npm run check -- --render`, then snapshot the figures that use the changed tokens and look at them. Contrast
and emphasis often shift in ways that need small fixes to individual figures.
