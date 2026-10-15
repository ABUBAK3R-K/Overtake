# Overtake UI redesign: design plan

Status: built (October 2026). This is the plan as approved; what changed
while building, and why, is in `docs/ui-design-log.md`. The largest change:
the call compares plans on wins, podiums or points per 100 simulated races,
not seconds, because the simulator does not track race time. Section 9
records what the critique changed before any code was written.

---

## 1. What exists today

`frontend/dist/` is three hand-written files, no build step, no React:

| File | What it is |
|---|---|
| `index.html` (267 lines) | One page: top bar (race and driver selects, flag chip, temps), lap scrubber with 1x/2x/5x, timing tower on the left, seven view tabs in the middle (Race, Strategy, Simulation, Tyres, Driver, Models, Backtest), the call box on the right with the engine toggle. Google Fonts CDN (Archivo, JetBrains Mono) and Plotly from the CDN. |
| `app.js` (903 lines) | One global `state` object, a request-token scheme to drop stale responses, Plotly for every chart, deep link in the URL hash (`#race=&lap=&driver=&view=&engine=`), keyboard: Space, Left, Right. |
| `style.css` (364 lines) | Graphite tokens from Design.md §10, tile rows, tables. |

API calls it makes: `/api/races`, `/api/replay/{race}/{lap}`,
`/api/replay/{race}/events/{lap}`, `/api/strategy/{race}/{lap}?driver&engine&sims`,
`/api/simulation/{race}/{lap}?driver&sims&pit_lap&compound`,
`/api/tyre/{race}/{driver}/{lap}`, `/api/corner-analysis/{race}/{driver}/{lap}`,
`/api/evaluation/models`, `/api/evaluation/backtest`.

Not used today: `/api/lap-prediction` (pace model), `/api/safety-car/{circuit}`,
`/api/replay/{race}/summary`.

Facts that shape this plan, all checked against the repo:

- **The brief says "keep React + TypeScript, Vite"; there is no React yet.**
  This is a rewrite onto a new stack, and it adds a build step. CLAUDE.md
  ("static frontend, no build step") and the Dockerfile change with it.
- A lap seek on the server costs about 22 ms and returns 16 KB
  (`2023_bahrain`, 57 seeks in 1.24 s). Fast enough to keep the spoiler
  boundary strict (Section 7).
- No car X/Y is ingested. `telemetry` holds per-lap summaries only. Track
  outlines must be extracted once from the FastF1 cache (Section 8).
- Team names exist in `laps.team`; team colours do not exist anywhere.
- The GNN pace model has **no trained checkpoint** (`data/models/lap_time_gnn/`
  does not exist; the API answers 503), and GRU/GNN held-out scoring has never
  run (`data/models/lap_time/test_report.json` is missing).
- The Bayesian tyre model (`src/models/tyre_bayes.py`) has `predict_interval`
  but is fitted only inside the eval harness; nothing is saved to serve.
- Tyre eval has error by race and by compound separately
  (`race:*`, `compound_*` keys), not crossed.
- Strategy candidates already carry `finish_prob_by_position`, `percentiles`,
  `win_prob`, `podium_prob`, `ci_95`. `run_monte_carlo` takes a `seed`.

---

## 2. Stack

As the brief lists, with three stated deviations:

1. **npm instead of pnpm.** pnpm is not installed here; npm 11 is. Nothing in
   the brief needs pnpm. shadcn's CLI runs with `npx shadcn@latest`.
2. **Build in Docker.** A Node stage runs `vite build` into `frontend/dist`,
   the Python stage copies it. `docker compose up --build` stays one command.
   `frontend/dist` stops being source and goes in `.gitignore`.
3. **No GSAP.** The one landing entrance is a short sequence Motion can do.

Source layout: `frontend/src/{app,views,components,charts,lib,state,copy}`,
`frontend/src/copy/glossary.ts` as the one glossary file.

---

## 3. Tokens

### 3.1 Colour, dusk theme (default)

| Name | Hex | Role |
|---|---|---|
| Tarmac | `#10202B` | App background. Petrol-blue ink, hue 204. |
| Pit wall | `#172C3A` | Panel surface. |
| Gantry raised | `#1F3849` | Hover, selected row, popovers. |
| Gantry | `#2D4759` | Dividers and rules (decorative, not control edges). |
| Floodlight | `#E9EFF2` | Primary text. 12.4:1 on Pit wall. |
| Haze | `#97AAB7` | Secondary text. 6.0:1 on Pit wall, 5.1:1 on raised. |
| Signal | `#EEF3F4` | The call panel only. Cool white, hue 190. Tarmac text on it: 14.8:1. |

Control edges (inputs, toggles, inactive tabs) use `--edge` = Haze at 60%
on the surface, which keeps WCAG 1.4.11's 3:1 for component boundaries.
Gantry at 1.5:1 is for rules only.

### 3.2 Colour, day paddock theme

Designed separately, not inverted. Pale concrete with the same blue cast, and
the call panel flips to Tarmac, so the call is always the opposite of the room.

| Name | Hex | Role |
|---|---|---|
| Concrete | `#E4EAEE` | Background |
| Garage white | `#F6F8F9` | Panel |
| Raised | `#FFFFFF` | Hover, popovers |
| Rule | `#C3CFD7` | Dividers |
| Ink | `#12212C` | Primary text, 15.4:1 on panel |
| Slate | `#4A5E6B` | Secondary text, 6.3:1 on panel |
| Call surface | `#10202B` | The call panel, Signal text on it |

### 3.3 Reserved functional colours

Never decorative, never reused for another meaning.

| Meaning | Hex | Shape that always comes with it |
|---|---|---|
| Soft / Medium / Hard | `#DA291C` / `#FFD100` / `#F0F0F0` | Circle chip, letter S/M/H, 1.5 px ring in the theme's text colour |
| Intermediate / Wet | `#43B02A` / `#0067B1` | Circle chip, letter I/W, same ring |
| Fastest overall | `#9B30FF` | Text or line only, never a chip |
| Personal best | `#3CB878` | Text or line only, never a chip |
| Yellow flag, SC, VSC | `#FFB000` | Flag glyph or diagonal hatching, always with words |
| Red flag | `#E10600` | Flag glyph or solid band, always with words |

Measured collisions and how they are resolved:

- Medium `#FFD100` and flag yellow are both yellow. Flags use amber
  `#FFB000` and are never round; tyres are always round with a letter.
- Intermediate `#43B02A` and personal-best `#3CB878` are both green. Timing
  green appears only as text or a trace line; tyres only as lettered chips.
- Soft `#DA291C` is red, so **time lost is never shown in red**. Deltas use a
  sign and weight; on the corner map, losses are drawn in Haze with stroke
  width scaling with the loss, gains in purple.
- Several fills fail 3:1 on some surface (Soft 2.96 and Wet 2.45 on Pit wall;
  Medium 1.37 and Hard 1.07 on Garage white). The ring and the letter carry
  the chip; fills are not relied on. For lines and text, each colour gets a
  legible variant per theme (`--soft-ink`, `--purple-ink` ...) derived and
  checked at build; the canonical hex is kept for fills.

### 3.4 Accent

`--accent` is the selected driver's team colour, from a static map
`frontend/src/lib/teams.ts` keyed by `(season, team)` covering 2018 to 2024.
At runtime the colour is checked against the panel; if it is under 3:1 it is
lightened (dusk) or darkened (day) in OKLCH until it passes, keeping hue.
With no driver selected the accent is Haze (dusk) or Slate (day).

Accent is used for: focus ring, the selected driver's tower bar, map dot and
trace, the active view marker, the scrubber thumb. Nothing else.

### 3.5 Type

| Role | Face | Size / line | Notes |
|---|---|---|---|
| The call sentence | Newsreader 450, opsz 24 | 32/38 desktop, 24/30 phone | Optical size held below display so it reads sturdy, spoken, not magazine |
| Strategist voice | Newsreader 400, opsz 16 | 18/28 | "Why this call", onboarding. Max 64 characters a line |
| View title | Instrument Sans 600 | 22/28 | A sentence, not a label: "Where Verstappen finishes from here" |
| Section heading | Instrument Sans 600 | 15/20 | |
| Body, controls | Instrument Sans 400 / 500 | 14/20 | |
| Small, meta | Instrument Sans 500 | 12.5/16 | Sentence case, never tracked caps |
| Timing tower, scrubber | Instrument Sans 500, wdth 82 | 13/18 | Condensed cut of the same family, tabular figures |
| Key figures | Instrument Sans 600, wdth 88 | 28/32 | Tabular figures |

Why Instrument Sans: it has a width axis (75 to 100). The tower and timeline
get a condensed cut that echoes the condensed lettering of F1 timing graphics,
without a third family, and the UI stays at normal width. Its squared
terminals read engineered rather than friendly. Hanken Grotesk was the
runner-up; it has no width axis and reads softer, closer to generic SaaS.
Schibsted Grotesk is good but newsprint-flavoured and also has no width axis.
The width axis and tabular figures (`tnum`) must be confirmed in the
Fontsource variable build at Pass 3; if either is missing, Hanken Grotesk
replaces it and the tower uses weight, not width, for density.

Why Newsreader: an optical-size axis, made for screen reading, and warm at
text sizes. Used in exactly two places.

No monospace anywhere unless a raw telemetry table needs it. Sentence case
everywhere. Fonts self-hosted via Fontsource.

### 3.6 Space, radius, depth, motion

- Space: 4 px base. 4, 8, 12, 16, 24, 32, 48, 64.
- Radius by role: tyre chips and driver dots are circles; controls 6 px;
  panels 3 px; the call panel 0 (it is a board, not a card); flag glyphs 0.
- Depth: tonal steps (Tarmac, Pit wall, raised) and 1 px rules. One shadow in
  the system, for things that float over content (popover, command palette,
  sheet). No gradients anywhere.
- Motion: 120 ms for control feedback, 240 ms for in-place updates, spring
  (stiffness 380, damping 34) for tower reorders. Seven behaviours only, as
  the brief lists in its Section 7; all replaced by instant or opacity-only
  under `prefers-reduced-motion`.

---

## 4. The one memorable thing: the call

When the engine recommends an action, a Signal-white board, docked right,
says it the way a calm race engineer would on the radio:

> **Box this lap. Hards.**
> **Expect to come out in fourth and gain about four seconds on the stay-out plan.**

The serif sentence is the largest type on the screen. Beneath it, one row of
figures (expected finish, gain, chance of a podium), then a plain statement of
confidence ("Clear call. The next-best plan is half a position worse.") with a
three-step meter, and a small predicted-pace sparkline.

It borrows from the **pit board**, the sign held out over the pit wall to the
driver: rectangular, no radius, a thick bar down its left edge in the driver's
team colour, and the lap stamp in the corner (`Lap 23`), the way a board
carries `L23`. When the recommendation changes, the sentence swaps in place
and only the figures that changed are underlined for 1.2 s.

Everything else on screen stays quiet so this lands. It is the only inverted
surface in the product, in both themes.

The second device, which carries information and the spoiler rule at once:
**the lap timeline shows only the race so far.** Laps already run are drawn
with the selected driver's stints in compound colour and hatching for SC and
VSC. Laps not yet run are an empty dashed track. Scrubbing forward "races"
the timeline.

---

## 5. Wireframes

Figures and sentences inside the wireframes are illustrative, not data.

### 5.1 App shell, 1440 px

```
┌────┬──────────────────────────────────────────────────────────────────────────────────┐
│ ▣  │ Bahrain 2023 ▾  │ ●VER ●PER ●ALO ＋ │  Search  Game theory  RL  │  Baseline  GNN │ ◐  ? │
│Race│──────────────────────────────────────────────────────────────────────────────────│
│ ◇  │ ◂ ▶ ▸   Lap 23 of 57   ━━━━S━━━━━━━━━┃━M━━━━━━▌┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄ │
│Strt│                       ▲pit 18        ▨▨SC 20-22  ▲ you are here, laps 24-57 not run│
│ ◇  │──────────────────────────────────────────────────────────────────────────────────│
│Sim │                                                                                  │
│ ◇  │                                  active view                                     │
│Tyre│                                                                                  │
│ ◇  │                                                                                  │
│Drvr│                                                                                  │
│ ◇  │                                                                                  │
│Modl│                                                                                  │
│    │                                                                                  │
│ ⌘K │                                                                                  │
└────┴──────────────────────────────────────────────────────────────────────────────────┘
 rail 64 px, icon over a short label; collapses to 48 px icon-only at ≤1100 px.
 Top bar 52 px, timeline 44 px, both pinned.
```

Top bar, left to right, in order of how often it changes: race, drivers
(chips with team-colour dot, first chip is the focus driver), engine lens,
pace model, theme, help. The GNN segment is present but disabled until a
trained checkpoint exists, with a tooltip that says so.

At 390 px: the rail becomes a bottom tab bar (six icons with labels); the top
bar keeps race and lap and moves drivers, engine and model into a sheet; the
timeline stays, shortened, with a lap readout above it.

### 5.2 Race view, 1440 px

```
┌ Timing tower ──────────────┬ Track ─────────────────────────────────┬ The call ───────────────┐
│ 1 ▌VER  Leader       ⓜ 14  │                                        │▌               Lap 23   │
│ 2 ▌PER  +4.21  +4.21 ⓗ  8  │         ╭──────────╮                   │▌ Stay out. The mediums  │
│ 3 ▌ALO  +11.0  +6.79 ⓜ 14  │     ╭───╯   ●VER    ╰──╮              │▌ have about eight good  │
│ 4 ▌SAI  +14.6  +3.60 ⓗ  6  │     │  ●PER              │              │▌ laps left; box on 31.  │
│ 5 ▌HAM  +19.2  +4.55 ⓗ  6  │     ╰──●ALO  ●SAI ●HAM ──╯              │▌                        │
│ …                          │                                        │▌ P1.2    +0.0 s   94%   │
│                            │  Green flag   Track 33 °C   Dry        │▌ expected gain  podium  │
│                            │  Cars spaced by time gap at the line    │▌                        │
│                            ├ This lap ─────────────────────────────┤▌ Clear call ▮▮▮▯         │
│                            │ 22  PER boxed, mediums to hards, 2.4 s │▌ Next-lap pace ╱╲_╱‾    │
│ Out: MAG (gearbox)         │ 20  Safety car in                      │▌ Search, 200 sims       │
└────────────────────────────┴────────────────────────────────────────┴─────────────────────────┘
   280 px                        flex                                     360 px
```

- Tower rows reorder with a layout spring; the focus driver's row has a wider
  team bar and raised surface. Fastest-lap holder's time in purple.
- Map: outline from a reference lap's X/Y; each car placed behind the leader
  by its time gap, converted to distance along the outline. The data is
  lap-by-lap, so the map is a snapshot as the leader crosses the line; that
  is said under the map, not hidden. Dots glide along the outline between laps.
- The call is computed when playback is paused (as today), and shows which lap
  it was computed for if you have moved since.

At 1024 px: tower narrows to position, driver, gap, tyre (interval moves to
hover); the call panel moves under the map at full width. At 390 px: the call
comes first, then the map, and the tower is a bottom sheet opened from a
"Running order" bar that shows the focus driver's line.

### 5.3 Strategy view, 1440 px

```
┌ Lens:  [ Search ]  Game theory   RL         Tries every plan from here     ┌ Reveal what happened ┐
│                                                                             └──────────────────────┘
├ The call (same board, compact) ──────────┬ Why this call ───────────────────────────────────────────┤
│▌ Stay out. Box on 31 for hards.   Lap 23 │ The mediums are losing about 0.08 s a lap more each lap, │
│▌ P1.2   +0.0 s   94% podium               │ but a stop now costs 22 seconds and drops Verstappen     │
│                                           │ behind Pérez. Waiting eight laps keeps track position.   │
│                                           │ Tyre wear, rest of race   ━━━━━━━━━━━     +9.1 s         │
│                                           │ Pit lane                  ━━━━━━━━━━━━━━  22.0 s         │
│                                           │ Safety car in next 10     ━━              14%            │
│                                           │ Clear call ▮▮▮▯  Would change if: a safety car before 28 │
├ Plans, best first ─────────────── laps 24 ┊ 30         40         50     57 ───────────────────────┤
│ 1  Stay out, box 31 for hards        ⓜ━━━━━━━━┃ⓗ━━━━━━━━━━━━━━━━━━━━━━━━━━━━  P1.2   best         │
│ 2  Box now for hards                 ┃ⓗ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  P1.4   −0.2         │
│ 3  Box 27 for mediums                ⓜ━━━━━┃ⓜ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  P1.9   −0.7         │
│ 4  Two stops, mediums then hards     ⓜ━━┃ⓜ━━━━━━━━━━━━┃ⓗ━━━━━━━━━━━━━━━━━━━  P2.6   −1.4         │
├ How the three engines see it right now ────────────────────────────────────────────────────────────┤
│ Search                         │ Game theory                     │ RL                               │
│ Stay out, box 31, hards        │ Box now, hards                  │ Stay out                         │
│ P1.2, podium 94%               │ P1.3 if Pérez answers on 24     │ policy is 71% sure               │
│ 1.8 s to compute               │ 9.4 s                           │ 0.2 s                            │
└────────────────────────────────┴─────────────────────────────────┴──────────────────────────────────┘
```

Switching lens keeps every region in place; only the contents change (the
"changing a lens, not a page" requirement). Game theory adds one line to each
plan row: the rival's best reply. RL adds the policy's probability. The
factor bars are inputs the engine weighed, read from existing endpoints (tyre
wear curve, pit loss constant, safety-car probability), labelled as inputs,
not as an explanation of the engine's internals.

At 390 px the plan rows keep their stint bars (they are the point) and the
three-engine columns become three stacked rows.

---

## 6. Other views, in one paragraph each

- **Simulation**: one ridgeline per plan (finishing-position distribution),
  shared x axis P1 to P20, the chosen plan in the accent. Win, podium, points
  as one sentence above, not tiles. "Run 1,000 simulations" button, count and
  seed visible and editable; histograms fill as batches of 100 arrive.
- **Tyre**: wear curves for the three dry compounds, current tyre marked;
  switch "Point estimate (XGBoost)" vs "With a range (Bayesian)". XGBoost has
  no interval and the UI says so instead of inventing one. Crossover chart:
  cumulative cost of staying out vs pitting, crossing point labelled. One
  sentence: "About 8 laps of useful life left." SHAP as plain-labelled bars.
- **Driver / corner**: track outline coloured per segment vs the benchmark
  lap (purple where faster, Haze with width for loss), corner table, uPlot
  traces (speed, throttle, brake, gear) sharing a cursor that the map hover
  moves. Needs the FastF1 cache; with no cache (Docker without the mount) the
  view says exactly that and how to mount it.
- **Model**: one section per model, not identical cards: tyre XGBoost, tyre
  Bayesian, lap-time baseline, lap-time GNN. MAE, RMSE with intervals,
  Bayesian coverage said plainly: its 90% intervals hold 84% of held-out
  points overall, 92% on new circuits, but only 62% on circuits it trained
  on, so it is overconfident exactly where it looks most sure. Heat grid of
  error by held-out race (rows) and model (columns), plus a compound strip.
  The GNN section says it has not been trained or scored yet. Backtest regret
  table and race-by-race grid moved here from today's separate Backtest tab,
  with the "when to trust this" note and the simulator-calibration figure.
- **Race library (landing)**: one sentence ("Replay any Formula 1 race since
  2018, stop on any lap, and see what an AI race engineer would call."), one
  button ("Start with Bahrain 2023, lap 14"). Then "Start with a moment": four
  real decision points from the backtest set, as rows on a shared lap axis,
  each a silhouette, a lap marker and one sentence. Then the library: rows
  with track silhouette, season, circuit, condition chips (wet, mixed,
  safety cars, red flag), stops, and a one-line reason generated from
  `configs/race_tags.json` facts, never invented. Filter by season, wet,
  safety car; search by name.

---

## 7. The spoiler boundary

Rule: nothing from a lap after the current lap is requested or shown, except
through the "Reveal what happened" control.

- Lap data is requested only when the cursor reaches that lap. At about 22 ms
  per seek, dragging uses a trailing-throttled fetch (one request per 50 ms of
  drag) and the lap number updates instantly; the tower and map catch up
  within a frame or two. During playback the next lap is requested on the
  tick that moves to it, never before.
- Laps already seen are cached by TanStack Query, so scrubbing backwards is
  instant. A bulk endpoint fills that cache for laps 1 to N when a race is
  opened at lap N (deep links).
- The timeline draws markers only for laps already run (Section 4).
- `total_laps` is shown; it is the scheduled distance, known before the start.
- The race library shows whole-race tags (wet, safety cars, stops). They are
  selection context, like a race-results page, and CLAUDE.md already treats
  them as stratification data. Inside a race, nothing from the library row is
  shown.
- "Reveal what happened" is one labelled toggle on Strategy and Tyre. It
  overlays the team's real stops and the real finish in a distinct hatched
  style and a caption, and a banner stays up while it is on.

This drops the brief's "prefetch laps ahead of the cursor". Prefetching ahead
is a request for future laps; the measured seek time makes it unnecessary.

---

## 8. Additive endpoints

No existing endpoint changes shape. New fields are only added where noted.

| Endpoint | Why |
|---|---|
| `GET /api/replay/{race_id}/frames?to_lap=N` | Compact per-lap frames (positions, gaps, tyres, status) for laps 1..N in one response, to fill the cache on open. Refuses `to_lap` beyond what was asked, so it can only return the past. |
| `GET /api/track/{race_id}` | Circuit outline (about 400 points) and corner positions. Read from `data/processed/track_outline/<race_id>.json`, written once by a new script `scripts/build_track_outlines.py` from the FastF1 cache, small enough to bake into the image. Feeds the map, the library silhouettes and the corner map. |
| `GET /api/race/{race_id}/drivers` | Driver code, name, team per driver, for chips and team colour. |
| `GET /api/library` | `/api/races` joined with `race_tags.json` and stop counts, for the landing list. |
| `GET /api/simulation/{race_id}/{lap}/stream` | Server-sent events, one aggregate per batch of 100 simulations, so histograms fill as they run. Same parameters plus `seed`. |
| `GET /api/tyre/{race_id}/{driver}/{lap}/curves?model=xgboost\|bayes` | Curves with an interval for the Bayesian model; needs a fitted Bayesian model saved by a new `python -m src.models.tyre_bayes` (a new artifact, noted in PROJECT_STATUS). Also returns `pit_loss_s` for the crossover chart. |
| `GET /api/telemetry-trace/{race_id}/{driver}/{lap}` | Speed, throttle, brake, gear and X/Y over distance for the lap and its benchmark (benchmark chosen as of `lap`, as corner analysis does). |
| `GET /api/reveal/{race_id}/{driver}?after_lap=N` | What really happened after lap N: real stops, compounds, finish. The only endpoint that returns future laps, and the UI calls it only from the Reveal control. |

---

## 9. Pass 2: critique against the brief

### 9.1 The default I would produce for any dark analytics dashboard

Written down first, then compared:

- Background `#0F172A` (Tailwind slate-900), panels gray-800, Inter.
- One electric-blue or cyan accent on everything interactive.
- A row of four KPI tiles at the top of every view: big number, small grey
  label, a trend arrow.
- Content in identical `rounded-xl` cards with `shadow-lg`.
- Area charts with gradient fills fading to transparent.
- A sidebar with icon plus label; tracked-out uppercase section labels.
- Section entrances that fade and slide up as you scroll.
- Buttons ending in an arrow; badges everywhere.

### 9.2 Where the plan matched it, and what changed

| # | Starting point | Why it read as default | Revision |
|---|---|---|---|
| 1 | Ink `#0F1B2D` (brief) | Measured: hue 216, sat 50%, light 12%. slate-900 is hue 222, sat 47%, light 11%. It is the Tailwind dashboard navy. | Tarmac `#10202B`, hue 204: petrol ink, the blue-grey of floodlit asphalt. Same darkness, so the brief's intent survives. |
| 2 | Paper `#F3F1EC` + serif call panel (brief) | Measured: hue 43, light 94%. The design skill's top tell is cream near `#F4F1EA` + serif; Design.md §10 lists "cream background + serif" under explicitly avoid. | Kept the inverted panel and the serif (the brief's memorable thing), changed the surface to Signal `#EEF3F4`, a cool white (hue 190), no warm accent anywhere, and gave it pit-board form: no radius, team-colour edge bar, lap stamp. In day theme it inverts to Tarmac. |
| 3 | Tile rows (today's app has them on four views) | The KPI-tile row is the most generic dashboard element there is. | Figures sit in sentences ("94% chance of a podium") or directly on the chart. One figure row in the whole product: under the call. |
| 4 | Panels per region | Risk of the identical-card kit. | No cards. Each view is one surface split by 1 px rules; regions are named by a sentence heading. Radius by role (Section 3.6), one shadow for floating layers only. |
| 5 | Monospace numbers (Design.md §10 today) | Mono for small data labels is a listed tell; the brief bans it as ambient styling. | Tabular figures on Instrument Sans; the condensed width axis gives timing-screen density. |
| 6 | Uncertainty bands | Gradient area fills are the default. | Flat fills at fixed opacity, edges unstroked; bands mean intervals and nothing else. |
| 7 | "Start with a moment" as a strip of 3-5 cards | That is a card row. | Rows on one shared lap axis: you can see where in each race the moment is. |
| 8 | Landing hero | Default is headline, gradient, CTA, three counters. | One sentence, one button, and a real race silhouette with the call board for that moment. The one orchestrated entrance: the outline draws once, cars settle on it, the board lands. |
| 9 | Confidence as a percentage bar | A bare % implies precision the engines do not have (search and game theory do not return a calibrated confidence). | Plain statement from the gap between the top two plans relative to their spread, a three-step meter, and "would change if" from simple rules (e.g. safety car cuts pit loss from 22.0 s to 12.5 s, the constants in `monte_carlo.py`). |
| 10 | Brief's functional colours as given | Medium tyre and flag yellow collide; Intermediate and personal-best green collide; Soft red would collide with "time lost" red. | Section 3.3: amber flags with flag shapes, timing colours as text and lines only, no red for loss. |
| 11 | Sidebar with icon and label | Default, but the brief pins it and it is the right pattern for six peers. | Kept, kept quiet. The active marker is the accent bar, and Strategy shows a dot when the call has changed since you last looked, so the rail carries information. |
| 12 | "Why this call" factor bars | Could imply the bars explain the engine's internals; they do not. | Labelled "What the engine weighed", sourced from tyre, pit-loss and safety-car numbers it uses as inputs. |
| 13 | Prefetch ahead (brief §7) vs spoiler boundary (brief §5) | The brief contradicts itself here. | Spoiler boundary wins; Section 7. |

Checked and absent from the plan: tracked-out caps eyebrows, middle-dot meta
strings, "WORD - fragment" labels, arrows on buttons, per-section entrance
animation, hover transitions on every panel, numbered markers on things that
are not sequences (plans are numbered because they are ranked).

### 9.3 What stays risky

- A dark blue-grey dashboard with a bright accent is still a family
  resemblance to the default. What separates it is the call board, the
  half-drawn timeline, the circuit map and the tyre language, so those must
  look finished in the first Race view screenshots, or the rest will not save it.
- Team colours vary widely (Haas white, Alpine pink, Williams blue). The
  accent rules will be checked against every 2018-2024 team in both themes.
- The map approximation (gap converted to distance) is honest but coarse;
  if it looks wrong at real races (cars bunched under SC, lapped cars), I will
  say so at the Race view check-in rather than tune it to look right.
