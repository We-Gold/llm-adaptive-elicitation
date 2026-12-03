---
name: customize
description: Change how this agentfigs workspace itself works by ejecting a part (dashboard, exporter, server, cli, template) into system/ and editing it, and merge upstream fixes into ejected parts when upgrading.
---

# Customizing agentfigs

The system runs from `node_modules/agentfigs` until a part is ejected. An ejected part runs from
`system/<part>/` and belongs to this project.

| Part | What it is |
|---|---|
| `template` | The files `npm run new` copies (`figure/index.html`) |
| `dashboard` | Dashboard server routes (`index.js`) and UI (`ui/index.html`, `ui/app.js`, `ui/style.css`) |
| `exporter` | Rendering, snapshots and every export format |
| `server` | The local server: figure pages, size injection, external-figure pages, file watching |
| `cli` | Commands behind the npm scripts |

The core (config loading, figure discovery, part loading) can't be ejected. Change behavior through the config
or an ejected part instead.

## Eject

```
npm run eject -- dashboard
```

This copies the part to `system/dashboard/` (edit it freely) and to `system/.base/dashboard/` (a pristine copy;
don't edit it), and records `"ejected": { "dashboard": "<version>" }` in the config. Ejected code imports shared
helpers from `agentfigs/core` and loads other parts through `part(ctx, name)`, which keeps those parts swappable.
Keep that pattern. After changing a part, exercise it: run a snapshot or export, or reload the dashboard.

Eject only what needs changing. Parts that aren't ejected keep receiving fixes.

## Upgrade

```
npm run upgrade
```

1. This installs the latest `agentfigs`. Parts that aren't ejected are now updated.
2. For each ejected part with upstream changes, it writes `system/<part>/UPSTREAM.diff`: the changes between the
   version you ejected and the new one.
3. Apply each diff to `system/<part>/`, keeping the project's own changes. This is a three-way merge: the diff
   shows what upstream changed, and the local code shows what the project changed. Resolve conflicts by intent,
   then test the part.
4. Run `npm run upgrade -- --finish` to make the new version the base and remove the diffs.

To undo an eject, delete `system/<part>/` and `system/.base/<part>/`, and remove the part from `"ejected"`.
