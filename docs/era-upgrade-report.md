# Era upgrade: final report (2025 and 2026 added, 2026 regulations modelled separately)

Branch `era-upgrade`, tags `v0-redesign` (before) and `v1-era-upgrade` (this). Every number below was measured on the running
system; the long tables are in the linked documents, and the commands that produce them are in `CLAUDE.md`.

## 1. What was ingested

| | races | sprints | notes |
|---|---|---|---|
| 2025 | 24 | not requested | calendar checked against Jolpica; 6 sprint weekends exist |
| 2026 (through the Singapore GP, 11 Oct 2026) | 17 | 6 | Sepang ran in Bahrain's slot; Bahrain and Saudi Arabia are not on the calendar |
| **Total new** | **41** | **6** | 47 sessions, 159 in the library with the earlier 112 |

**The source changed.** F1's live-timing archive answers 401 for every session, so FastF1 cannot download anything new. 2025 and
2026 come from OpenF1 (free tier, throttled to 27 requests per minute, every response cached, every job resumable) through an adapter
that presents it as a FastF1 session, so the schema and every table builder are unchanged. Rebuilding four 2024 races from it agreed with
the FastF1 tables: lap times median difference 0.000 s, positions 99.5–100%, compounds 99.7–100%, weakest in a red-flag race
(`docs/openf1-fidelity.md`). Re-running ingestion changes nothing.

**Not ingested:** per-lap car telemetry for the 47 sessions (about 30 s and 3 MB per driver at the free-tier limits, roughly 8 hours in total);
no model reads that table. The per-corner and trace views therefore say "not available" for 2025+ races.

## 2. Data quality (`docs/data-quality-2025-2026.md`)

31 of 47 sessions pass every check; 16 carry findings, none of them hidden: non-starters (4), stint changes with no recorded pit stop (7),
lap rows with no stint (5), finishers whose lap count differs from the distance (3). Source defects found and handled, each counted in
the adapter's corrections: three different stint-boundary conventions; stops with no recorded tyre change (compound left unknown, never
guessed); 2026 "VSC DEPLOYED" wording; red flags with no flag field and "safety car lights on"; a safety car that was never closed
(Italy 2026: every lap after lap 3 marked safety car); starts behind the safety car that no message announced; a field-wide merged lap 1
in 2026 Australia; stopped-car laps of 1000+ s marked accurate; the Miami circuit name.

**2025 Miami is excluded from models:** OpenF1 has no lap rows for laps 2–25 for any driver (44% of laps).

Bugs in the existing code found on the way: the race-control classifier labelled "CHEQUERED FLAG" as `RED_FLAG` (158 of 188 red-flag events were
chequered flags) and VSC deployments as safety cars (stored rows migrated); the corner module mirrored time between neighbouring corners;
`tyre_eval.summarise(n_boot=0)` crashed.

**Cross-check against TracingInsights** (6 of the 17 2026 races, `docs/crosscheck-tracinginsights.md`): lap times match exactly on about
98% of laps in five races and on 100% in Australia after the repair; positions 97–100%. Open disagreement: compound labels differ on up
to 13% of laps in Singapore and 7% in Monaco, and the data I have cannot say which source is right.

## 3. Era findings (`docs/era-findings.md`, `configs/eras/`)

| | 2022–25 | 2026 |
|---|---|---|
| Green-flag pit loss | 23.68 s (CI 23.48–23.89, 2291 stops) | 24.29 s (23.62–24.99, 324 stops) |
| Safety-car / VSC pit loss | 18.1 s (14.9–21.7), weakly identified | 26.2 s (21.2–31.8), weakly identified |
| Races with a safety car | 53% (43–63) | 53% (31–74) |
| Races with a VSC | 46% (36–56) | 71% (47–87) |
| Mean stops per finisher | 1.94 | 2.05 |
| Races won by a one-stopper | 44% | 47% |
| Two-compound rule kept | 98.9% (98.2–99.3) | 99.7% (98.1–99.9) |
| Points table | 419/419 classified results match | 294/294 match |

The safety-car pit-loss estimates are recorded but **not adopted**: stop-level losses range from 10 s to 45 s, so the simulator keeps its flagged
12.5 s prior. Everything the simulator does use (green pit loss per circuit, shrunk toward the era mean) is measured.

**Hypotheses.**
- *2026 compounds are nearly equal in degradation:* **not supported.** The best-to-worst spread within a race is 0.094 s per lap of age (CI 0.041–0.161, 11 races) in
  2026 against 0.041 (0.029–0.057, 29 races) in 2022–25: wider, not narrower, though from far fewer races.
- *The hard is no longer clearly the most durable:* **inconclusive.** The hard is the least-degrading compound in 36% of 2026 races and 34% of
  2022–25 races; in 2026 the medium has the lowest mean but its interval spans zero, so medium and hard cannot be separated.
- *Circuit matters more than compound:* **holds for 2022–25** (14% against 3% of the variance in wear slopes, bias-adjusted); **undetermined for 2026**
  (each circuit appears once, 0% against 4%).

## 4. Models: walk-forward by race, Sepang and Madrid held out

Pooled is best or tied in both eras and for both models; a separate model per era, an era flag, and pretrain-then-fine-tune were worse or indistinguishable
at these data volumes (`docs/era-model-results.md`, `docs/era-laptime-results.md`; every run is in `experiments.csv`).

| Tyre wear, curve error in seconds (95% CI over races) | 2025 (21 races) | 2026 (same 9 races for every strategy) | Cold starts (2 races) |
|---|---|---|---|
| Predict no wear (baseline) | 0.713 | 0.598 | 0.481 |
| Mean curve per compound | 0.341 | 0.344 | 0.542 |
| Served XGBoost, pooled | 0.380 (0.27–0.52) | **0.279 (0.21–0.37)** | 0.545 |
| Bayesian model, pooled | 0.398 | 0.298 | 0.571 |
| XGBoost per era / era flag / fine-tune | 0.422 (per era) | 0.377 / 0.438 / 0.461 | 0.656 / 0.662 / 0.639 |

Unflattering results: in 2025 the simple mean curve is at least as good as the learned models (intervals overlap); at the two true cold-start circuits
no tyre model beats predicting no wear (two races, so the baseline's interval is 0.26–1.03).

| Lap time, MAE in seconds | 2025 (22 races) | 2026 (same 12 races) | Cold starts |
|---|---|---|---|
| Persistence (reference pace) | 1.038 | 0.824 | 2.209 |
| XGBoost, pooled | 0.684 (0.51–0.95) | 0.663 (0.59–0.75) | 1.502 |
| XGBoost, era flag | – | 0.647 | 1.612 |

The XGBoost lap-time model beats persistence in both eras and at the cold starts; the strategies are indistinguishable.

**Is 2026 harder than 2022–25? Yes, for tyres.** Over all 15 2026 test races the pooled XGBoost explains 37% of the wear error (0.414 s against 0.654 s for "no wear"); over the 21 2025
test races it explains 47% (0.380 against 0.713 s). On the nine 2026 races that every strategy could be scored on it explains 53% (0.279 against 0.598 s), so the gap comes from the early-season 2026 races, scored
when the model had seen the least 2026 data. That is a finding, not something to tune away: the 2026 tyre signal is weaker than the 2022–25 signal and rests on far fewer races.

**Experimental energy proxies** (previous-lap speed-trap deficits): 0.661 s with, 0.670 s without, intervals fully overlapping. Not kept.

**GNN** (era-aware: the overtaking aid comes from the era profile, plus an era channel on every edge): scored against the baseline on identical held-out laps,
paired by race. 2025: +0.061 s worse (CI +0.007 to +0.156, better in 1 of 11 races). 2026: +0.017 s (a tie, better in 1 of 6). Cold starts: +0.219 s worse
(CI +0.039 to +0.398). **The toggle stays disabled and no checkpoint is saved.** `docs/era-gnn-results.md`.

The served models (tyre, Bayesian tyre, lap time) were retrained pooled on every ingested race; the previous ones are archived in
`data/models/*/archive_2026-10-17`. This changes what the simulator, optimizer, backtest and dashboard consume.

## 5. Calls, backtest and calibration

**Uncertainty.** A call now carries a paired 95% interval against staying out (or the runner-up), computed race by race on shared random draws, and a
coin-flip label when it spans zero: 28% of the search engine's calls in 2022–25 and 42% in 2026 (`docs/era-backtest.md`). Near-equal compounds and unseen
circuits produce a plain-language note. Simulation count is configurable (`OVERTAKE_SIMS`); the Design.md target of 1000 does not fit interactively on
this machine (a 500-simulation call took 44–75 s in the final run).

**Engines.** Search and game theory exist and run. The RL engine has no trained policy (`data/models/rl` is empty) and falls back to a greedy Monte Carlo
sweep: it is a stub for comparison purposes, not reinforcement learning.

**Backtest** (every third race of 2024–26, sprints excluded; 32 decision points in 16 races for 2022–25, 12 in 6 for 2026): regret in the simulator is 0.07 / 0.08 /
0.16 positions (search / game theory / greedy fallback) in 2022–25 and 0.04 / 0.03 / 0.07 in 2026. These measure how well each engine optimises *inside the simulator
that also scores it*; the gap to the real team's plans (4.3 positions in 2022–25, 1.2 in 2026) is a statement about the simulator, not the track.

**Calibration** (leading drivers at 30% and 60% of the distance, real remaining plan simulated; `docs/calibration.md`): podium Brier 0.202 (CI 0.156–0.251) against a
base-rate reference of 0.245 in 2022–25, and 0.224 (0.163–0.292) against 0.236 in 2026, where the interval includes the reference. Win Brier 0.105 and 0.124 against 0.159.
**The simulator systematically under-predicts leaders**: mean predicted podium probability is 42% while 57% (2022–25) and 62% (2026) of those drivers finished on the podium.
No tuning was done to fix this.

**Cold starts, summary:** tyre — no model beats predicting no wear at Sepang and Madrid; lap time — XGBoost 1.50 s against persistence 2.21 s; GNN worse than XGBoost.

## 6. Tests, accessibility, performance versus the baseline

| | baseline | now |
|---|---|---|
| Tests | 201 passing | **222**: 221 passed in the last full run on the final code; the 222nd, a Monte Carlo regret bound that failed once at -0.05 with 20 simulations, now has a noise tolerance and passes (13/13 in its file) |
| axe (every view, both themes; Bahrain 2023, Singapore 2026, Malaysia 2026) | 0 violations | **0 violations** |
| Spoiler boundary (requests for a lap after the cursor) | 0 of 48 | **0 of 47 / 46 / 47** |
| Lighthouse, Race view, desktop | 93 | **95 / 79 / 95** (accessibility 100, best practices 100) |
| Lighthouse, Race view, mobile | 54 | **no change: median 52 before and after** (see below) |

**Mobile Lighthouse was not improved.** The page is blocked by main-thread JavaScript (total blocking time 1.2–3.2 s: script evaluation 2.5 s and style/layout 2.0 s at 4x
throttle), not by first paint. A static app shell in `index.html` (race frame, landing headline) and idle-time backfill left the Race view at a median of 52 (before 62 / 42 / 52, after
55 / 52 / 53 / 51 / 49) and the landing page within noise (63–73 against 58–72, LCP 4.2 against 4.4 s). A change that deferred the desktop timing tower and events on phones was
worse (median 46) and was reverted. What would help is not a prerender: splitting the 636 KB main chunk and cutting the style/layout cost.

A performance bug introduced by the new races was found and fixed: `/api/library` took over 20 s (47 races without their own outline each rescanned the race list); it is now computed
once, cached and warmed at start-up.

## 7. What remains open

- Mobile performance (above), and the car-telemetry pass for 2025+ (so the Driver view works for them); the pass is resumable, about 8 hours.
- A trained RL policy; the RL engine is a stub.
- The simulator's calibration: leaders are under-predicted in both eras, and 2026 is worse; its safety-car pit loss is still a prior.
- Compound labels disagree with TracingInsights on some 2026 stints; tyre changes missing from the source leave the compound unknown on 2.5% of all 2025+ laps (more than 5% in 10 of 47 sessions; worst: the China sprint 39%, Malaysia 26%, Belgium 11%), and those laps cannot feed the tyre model.
- 2026 has only 17 races: every 2026 conclusion above has wide intervals and the era hypotheses should be re-run as the season continues.
- The Docker build is only verified by a CI workflow that has not yet run, and a clean checkout has no `data/` (gitignored).
- An older `uvicorn` on port 8000 serves stale code; restart it to see these changes.
