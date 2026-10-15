# Overtake UI redesign: design log

What was tried, what was cut, and why. Newest last.

## 2026-10-15, passes 0 to 2

- Read PRD.md, Design.md, the old `frontend/dist` (vanilla JS, Plotly, no
  build), `backend/main.py` and the data the views depend on.
- Installed the `frontend-design` skill (`npx skills add ... --skill
  frontend-design`, landed in `.agents/skills/`, symlinked into
  `.claude/skills/`). The optional skills were not installed yet.
- Measured instead of guessing: lap seek 22 ms / 16 KB; palette contrast in
  both themes; hue/saturation of the brief's Ink and Paper against Tailwind
  slate-900 and the skill's cream tell. Both were near-matches and were
  revised (plan Section 9.2, rows 1 and 2).
- Cut: KPI tile rows, the separate Backtest tab (folded into Model, to keep
  the brief's six views), prefetching laps ahead of the cursor (conflicts
  with the spoiler boundary; not needed at 22 ms a seek), GSAP, monospace.
- Caught in my own draft: a Bayesian coverage figure written from memory
  (87%) that was wrong. The report says 84% overall and 62% on seen circuits.
  Every figure in shipped copy is to come from an endpoint, not from the plan.

## 2026-10-15, pass 3 (foundations) and pass 4 (Race view)

Built: Vite + React + TypeScript app in `frontend/`, Tailwind v4 tokens in
`src/index.css`, shadcn (Radix) components restyled to the tokens, Zustand
store mirrored to the URL, TanStack Query data layer, shell (rail / tab bar,
top bar, lap timeline, command palette, shortcuts, help sheet, three-step
tour), and the Race view (timing tower, track map, the call, race feed).
Backend: `/api/replay/{race}/frames`, `/api/track/{race}`,
`/api/race/{race}/drivers`, `/api/library`, SPA fallback for deep links.
Data: `scripts/build_track_outlines.py` (110 of 112 races; the two 2018 races
without telemetry borrow the nearest season's outline and say so),
`scripts/build_team_colors.py`.

Tried, then changed:
- The call board ran the full height of the right column. A 360 x 800 white
  slab was the loudest thing on screen by far, louder than the message on it.
  Now it is sized to its content, like a real pit board, and the race feed
  sits under it; the map gained the whole centre column.
- Tyre chips as flat compound-coloured discs failed on the light panel
  (Hard 1.07:1, Medium 1.37:1). Switched to how Pirelli marks a tyre: dark
  rubber, compound band, letter. Readable on both themes without touching
  the reserved hex values.
- Corner numbers sat on the racing line and covered cars. Now offset along
  the outward normal, and scaled so they never render under 11 px.
- "Italian 2022", "Australian 2023": event names are adjectives. Race names
  now come from the race id ("Italy 2022").
- Red-flag laps showed every gap as "+10 laps" and an interval of +909.9 s:
  timing gaps include the stoppage. The replay reports those laps as safety
  car (it checks code 4 before 5 in `track_status`, e.g. "451"). The UI now
  takes red flags from race control, withholds gaps, holds cars in order on
  the map, and the call says the engine does not model free tyre changes.
  The replay's precedence is left alone: changing it changes what the Monte
  Carlo charges for a stop on those laps, which is a decision-lane change.
- The first `tnum` check failed. It had measured before the font loaded.
  Instrument Sans figures are tabular by default (11111 and 88888 both
  120.0 px; 105.4 px at 82% width), so the font stays.
- shadcn's `CommandDialog` in this version does not wrap children in
  `<Command>`; Ctrl+K silently rendered nothing. The palette is built on
  `Dialog` + `Command` directly.

Cut: "Pit" tag next to the tyre age (it overflowed the tower; it now replaces
the age, which is meaningless on the stop lap anyway).

Measured: `scripts/verify.mjs` passes 12 of 12: axe 0 violations in both
themes; 49 requests across keyboard steps, playback and a drag, none for a
lap after the cursor; URL state, Back, 1-6, Ctrl+K.

My own misreads, noted so they are not repeated: twice I judged the call
board to be rendering dark from a screenshot; pixel sampling showed Signal
white both times. Colour claims get a pixel check now.

## 2026-10-15, pass 4 (the other five views and the landing page) and pass 5

Approved at the Race-view check-in: keep the snapshot map; fix the red-flag
label in the replay; add a streaming strategy endpoint for real progress.

Built: Strategy (lens, compact board, "why this call" with wear and
safety-car inputs, ranked plans as stint bars, the three engines side by
side, reveal), Simulation (every plan as a ridgeline filling batch by batch,
count and seed editable), Tyre (wear curves, single estimate or with a
range, stay-out-or-stop crossover, SHAP), Driver (map coloured by gain and
loss, sortable corner table, linked uPlot traces), Model (trust notes,
heat grid, lap-time results, GNN stated as not scored, backtest), landing
(one sentence, four real moments, the library).

Backend: red-flag label fixed without changing `safety_car` (so the
simulator prices those laps exactly as before); engines and the batch
simulator take an optional `progress` callback; strategy and simulation
streams that stop when the client leaves (measured: 0 s of CPU 2 to 7 s
after a dropped stream, down from 22 s in 8 s); the served Bayesian tyre
model (`python -m src.models.tyre_bayes`); tyre curves, telemetry trace,
reveal, capabilities; gzip; year-long caching for hashed assets.

Found and fixed while building, in order of how much they mattered:
- The call said "about 0.5 seconds quicker to the flag than staying out".
  The simulator re-zeroes every car to the leader each lap, so its "time"
  is the gap to the winner, not race time. The call now compares plans on
  what the simulator does measure: "Wins in 72 of 100 simulated races;
  staying out, 71", and the board's figure is "+1 wins in 100". The
  Simulation chart is labelled "gap to the winner at the flag" and its
  stream fields were renamed from time_* to gap_*.
- Abandoned streams kept simulating after the browser left, slowing every
  other request (the race list took seconds to load during screenshots).
- The Driver view sentence said the biggest corner loss was "most of" a lap
  loss that was smaller than it. Corners exclude the straights; the copy now
  states the biggest loss and gain separately and says why they need not add
  up.
- "When to trust this" was first written with facts typed in ("Monaco and
  Canada are the hardest"); computing them from the report showed Monaco and
  Japan. All such claims now come from the data at run time.
- Light-theme timing purple failed AA (4.06:1) on the page background: the
  ink variants had been checked against the panel only. All light *-ink
  values are now checked against Concrete, the darkest light surface.
- Heat-grid cells flipped text colour on strong fills and failed contrast in
  both themes; the fill is capped at 45% so the number never changes colour.
- Charts were drawn in a fixed viewBox and scaled down on phones, taking
  axis labels to about 7 px; they now draw at the measured width.
- The first-visit tour opened over the race uninvited and was the page's
  largest paint in Lighthouse. It is now a small, dismissible offer.
- Asset caching never applied on Windows (Starlette passes "assets\x.js").

Cut, and why:
- The sliding marker in segmented controls (Motion `layoutId`): it pulled
  Motion's layout-projection engine into the first load. The active option
  now fills in and every option scales slightly when pressed.
- sonner: no part of the app raises a toast; it was 68 KB of unused source.
- Apache ECharts and Plotly: every chart is visx/d3 or uPlot.
- The race-time distribution the brief asks for: the simulator does not
  produce race time (see above). The gap to the winner is shown instead.

Measured: axe, WCAG 2.1 A/AA, no violations on any of the seven pages in
either theme. Spoiler boundary: 48 requests over keyboard, playback and a
drag, none ahead of the cursor. Lighthouse, Race view: desktop 93
performance, 100 accessibility, 100 best practices; mobile emulation 54
performance (from 49). First-load JS 634 KB minified, 204 KB gzipped.

Known and not fixed:
- Mobile-emulated performance is far from 90. The app renders on the
  client; a 4x-slowed CPU spends about a second running ~200 KB of gzipped
  JS before first paint. Prerendering the shell is the real fix.
- The corner module (`src/performance/corner.py`) reports Turn 13 at
  -0.64 s and Turn 15 at +0.64 s for Bahrain 2023 lap 20 (VER vs PER),
  a mirror image the continuous gap trace does not show. Looks like an
  alignment problem near the end of the lap; outside this redesign.
- The GNN has no trained checkpoint and has never been scored; the toggle is
  disabled with that reason and the Model view says so.
- The Docker build is updated but untested here (no Docker daemon).
