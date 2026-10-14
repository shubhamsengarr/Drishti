# Drishti design reference — how to read these files

`Main.reference.html` and `App.reference.html` are the **actual approved design**
(the "god level" Apple-style frontend), extracted from the Claude canvas/Artifact
I built it in. They are not meant to run as-is — a few bits of syntax only exist
inside Claude's canvas runtime. This file explains exactly what that syntax means
so it can be translated faithfully into the real `frontend/index.html` and
`frontend/workspace.html`, instead of being reinterpreted from a prose spec again.

`Main.reference.html` = the landing page (`index.html`).
`App.reference.html` = the interactive workspace (`workspace.html`).

## Syntax that needs translating

**`{{accent}}`**
A single accent-color variable, default `#F5A524` (gold). Treat it as a CSS
custom property, e.g. `--accent: #F5A524;` on `:root`, and replace every
`{{accent}}` with `var(--accent)`. There's no need to make it switchable —
just bake in the gold value everywhere it appears. (The canvas let the color
be swapped between gold/teal/periwinkle/red as an editor option; the real app
doesn't need that control.)

**`<sc-if value="{{cond}}">...content...</sc-if>`**
A conditionally-rendered block — `content` is shown only when `cond` is
truthy. In the real page this becomes a DOM element that's hidden/shown (or
inserted/removed) by JS based on real state, not a templating tag.

**`<sc-for list="{{items}}" as="x">...{{x.field}}...</sc-for>`**
A repeated block — one copy of `content` per item in `items`, with `{{x.field}}`
substituted from that item's `field`. In the real page this becomes a loop in
JS that renders one DOM node per item (e.g. `items.map(...).join('')` or a
template literal), reading `field` off whatever real object replaces `x`.

**`<script type="text/x-dc" data-dc-script>...class Component extends DCLogic...</script>`**
This is the exact interactivity logic — which demo tab is selected, which
sample question is active, what colors/text each state produces. Read
`renderVals()` carefully: it is the literal spec for what should change and
when. Translate it into plain JS (a small state object + a render/update
function), not into anything resembling `DCLogic`, which doesn't exist outside
the canvas.

## Which parts are illustrative vs. which must be real

**`Main.reference.html` (landing page) — stays illustrative.**
This is marketing/explainer content. Everything in it (the hero demo card,
the "How it works" scroll story, the language-switcher demo under
`#languages`, the showcase tabs under `#showcase`, the evaluation numbers)
is sample/illustrative content and should stay exactly as designed — same
copy, same fake sample data, same animations. Do not wire these to the real
API. The only change already agreed: once Phase 6 eval numbers exist, swap
the evaluation section's example numbers for the real computed ones (it's
already marked "Example figures for layout. Replace with your own test-set
results." — leave that marked until the real numbers are in).

Nav links/CTAs that point to `App.dc.html` should point to `workspace.html`
instead (and `Main.dc.html`/landing links in App.reference.html should point
to `index.html`).

**`App.reference.html` (workspace) — must become real.**
This page's `Component.renderVals()` currently fabricates everything: a
hardcoded `Q = { date: {...}, late: {...}, curfew: {...} }` object standing in
for the backend's real `/ask` response, a hardcoded single document
("fee-notice.pdf"), and a hardcoded pipeline/facts table. In the real
`workspace.html`, replace every one of these sample objects with the already-
working Phase 5 integration:
- Upload dropzone, document list, pipeline checklist, facts table → already
  wired to the real `/upload` response in the current `workspace.js` /
  `viewer.js`. Keep that wiring; only change the **visual** markup/CSS to
  match this reference, not the data flow.
- The three sample-question chips (`Try a question`) → in the current app
  these trigger the three canned examples (date/late fee/curfew) against the
  already-uploaded sample doc via the real `/ask` endpoint. Keep that
  behavior; just restyle the chips and the resulting chat bubbles / cited
  region / relevance bars to match this reference's markup exactly (the
  `pop`/`typeonce`/`caret` animations, the passage relevance bars, the red
  refusal styling with "NO MATCHING REGION").
- The free-text input at the bottom (`#q` + send button) → already wired to
  real `/ask`; just restyle it to match.
- The cited-region highlight on the page image (`dateBg`/`dateOutline` /
  `lateBg`/`lateOutline` / `refused` logic in `renderVals()`) is exactly the
  behavior the real app already has in `viewer.js` (pixel-placed overlay from
  a real bbox). Keep that real pixel-placement logic; just match this
  reference's visual treatment (yellow highlight `#FFE066` + `{{accent}}`
  border, dashed teal outline when not cited, red "NO MATCHING REGION" pill
  centered over the page when refused).

In short: **keep every real API-driven behavior Phase 5 already built —
upload, OCR pipeline status, real bbox highlighting, real chat answers, real
relevance scores — and only replace the markup/CSS/animations around it** so
the real page's DOM structure, classes, and inline styles match
`App.reference.html` line for line where possible.

## What must not be lost

Every CSS keyframe, class, and inline style in both reference files is part of
the approved design — the scroll-driven entry animations gated behind
`@supports (animation-timeline: view())`, the `prefers-reduced-motion` and
`min-height:3001px` fallbacks, the marquee/orbit/shine/typewriter effects, the
exact hex design tokens. Port the `<style>` blocks verbatim (they're already
valid CSS, nothing canvas-specific is in them) and port the markup structure
and classes as closely as the real DOM allows, rather than rebuilding sections
from a text description.
