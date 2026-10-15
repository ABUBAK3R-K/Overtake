import { useState } from "react";
import { TyreChip } from "@/components/f1/TyreChip";
import { placeName } from "@/components/shell/TopBar";
import { Segmented } from "@/components/Segmented";
import { Term } from "@/components/Term";
import { Section, ViewHeader } from "@/components/ViewParts";
import { fixed, pct } from "@/lib/format";
import { useBacktestReport, useEvalModels } from "@/lib/queries";
import { cn } from "@/lib/utils";

/* eslint-disable @typescript-eslint/no-explicit-any */

const race = (id: string) => `${placeName(id)} ${id.slice(0, 4)}`;
const TYRE_MODELS: [string, string][] = [
  ["zero", "No wear at all"],
  ["mean_curve", "Average curve"],
  ["bayes", "Bayesian"],
  ["xgb_current", "XGBoost, circuit-aware"],
  ["xgb_no_circuit_no_temp", "XGBoost, circuit-agnostic"],
];

export default function ModelView() {
  const models = useEvalModels();
  const bt = useBacktestReport();
  const m = models.data;
  return (
    <div className="pb-8">
      <ViewHeader
        title="How far to trust all of this"
        sub="Every figure here comes from races the models never trained on. Lower error is better; seconds are per lap unless stated."
      />
      {models.isError ? (
        <p className="px-4 py-8 text-text-2 md:px-6">The evaluation reports did not load: {(models.error as Error).message}</p>
      ) : !m ? (
        <p className="px-4 py-8 text-text-2 md:px-6">Loading the evaluation reports…</p>
      ) : (
        <>
          <Trust m={m} bt={bt.data} />
          <TyreSection t={m.tyre} />
          <LapTimeSection lt={m.lap_time?.metrics} tracks={m.lap_time_tracks} />
          <Backtest bt={bt.data} error={bt.isError ? (bt.error as Error).message : undefined} rl={m.rl_policy} />
        </>
      )}
    </div>
  );
}

function Trust({ m, bt }: { m: any; bt?: any }) {
  const t = m.tyre;
  const held = m.lap_time?.metrics?.held_out_test_races;
  const s = bt?.summary?.all;
  const cal = bt?.summary?.simulator_calibration;
  const rl = m.rl_policy?.held_out;
  const items: string[] = [];
  if (t) {
    const byComp = (["SOFT", "MEDIUM", "HARD"] as const)
      .map((c) => [c, t.xgb_current[`compound_${c}`]?.curve_mae] as const)
      .filter(([, v]) => v != null)
      .sort((a, b) => a[1] - b[1]);
    const name = (c: string) => c.toLowerCase() + "s";
    items.push(
      `Tyre wear is out by about ${fixed(t.xgb_current.all.curve_mae, 2)} seconds a lap on average, against ${fixed(t.zero.all.curve_mae, 2)} for assuming no wear at all.` +
        (byComp.length > 1 ? ` It is best on ${name(byComp[0][0])} and worst on ${name(byComp[byComp.length - 1][0])}.` : "") +
        " Wet-race numbers use dry-compound laps only and are unreliable.",
    );
  }
  if (held) {
    const hardest = Object.entries((m.lap_time?.metrics?.held_out_test_races_mae_h1_by_race ?? {}) as Record<string, number>)
      .sort((a, b) => b[1] - a[1])
      .map(([r]) => placeName(r));
    const uniq = [...new Set(hardest)].slice(0, 2);
    items.push(
      `The next lap is predicted to within ${fixed(held.mae_h1, 2)} seconds on average, against ${fixed(held.baseline_mae_h1, 2)} for repeating the recent pace.` +
        (uniq.length === 2 ? ` ${uniq[0]} and ${uniq[1]} are the hardest.` : ""),
    );
  }
  items.push(m.lap_time_tracks ? "The graph network has been scored against the baseline; see below." : "The graph network (GNN) has not been trained or scored yet, so it cannot be compared.");
  if (s?.search && cal) items.push(`The search engine picks the best plan ${fixed(s.search.picked_best_pct, 0)}% of the time, but that is judged inside the simulator, and the simulator lands ${fixed(cal.mae_real_strategy_vs_actual_finish, 1)} places from real finishing positions on average. Treat engine-versus-team comparisons as indicative.`);
  if (rl?.rl_policy && rl?.always_stay_out && rl.rl_policy.mean_regret > rl.always_stay_out.mean_regret)
    items.push(`The RL policy does worse than simply always staying out on races it never saw (${fixed(rl.rl_policy.mean_regret, 2)} places of regret against ${fixed(rl.always_stay_out.mean_regret, 2)}).`);
  if (bt?.summary?.all?.n_points != null) items.push(`The backtest covers ${bt.summary.all.n_points} decision points across ${bt.summary.n_races} races: enough to see large differences, not small ones.`);
  return (
    <Section title="When to trust this">
      <ul className="flex max-w-[78ch] flex-col gap-2">
        {items.map((s) => (
          <li key={s} className="grid grid-cols-[0.75rem_1fr] gap-2">
            <span aria-hidden className="mt-2 size-1.5 rounded-full bg-text-2" />
            <span>{s}</span>
          </li>
        ))}
      </ul>
    </Section>
  );
}

/** A heat cell: stronger fill means a larger error; the number is always printed. */
function Heat({ v, lo, hi, best }: { v?: number; lo: number; hi: number; best?: boolean }) {
  if (v == null || Number.isNaN(v)) return <td className="px-2 py-1.5 text-center text-text-2">–</td>;
  // Fill capped at 45% so the number keeps 4.5:1 in both themes without changing colour.
  const k = Math.max(0, Math.min(1, (v - lo) / Math.max(1e-6, hi - lo)));
  return (
    <td
      className={cn("t-condensed px-2 py-1.5 text-right", best && "font-semibold underline decoration-2 underline-offset-4")}
      style={{ background: `color-mix(in oklab, var(--text-2) ${Math.round(8 + k * 37)}%, transparent)` }}
    >
      {fixed(v, 2)}
    </td>
  );
}

function TyreSection({ t }: { t: any }) {
  if (!t) return null;
  const races = Object.keys(t.zero).filter((k) => k.startsWith("race:")).map((k) => k.slice(5));
  const vals = TYRE_MODELS.flatMap(([k]) => races.map((r) => t[k]?.[`race:${r}`]?.curve_mae)).filter((v) => v != null);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const cov = t.bayes_interval_coverage_90;
  const xgb = t.xgb_current.all;
  const bayes = t.bayes.all;
  return (
    <Section title={<>Tyre <Term term="degradation">wear</Term> models</>} aside={`${t.zero.all.n_races} held-out races, ${t.zero.all.n_laps.toLocaleString("en-GB")} laps`}>
      <div className="mb-4 grid max-w-4xl gap-x-8 gap-y-3 sm:grid-cols-2">
        <Fig title="XGBoost (served)" lines={[
          `Wear curve error ${fixed(xgb.curve_mae, 2)} s (95% range ${fixed(xgb.curve_mae_ci[0], 2)} to ${fixed(xgb.curve_mae_ci[1], 2)})`,
          `Single-lap error ${fixed(xgb.lap_mae, 2)} s, RMSE ${fixed(xgb.lap_rmse, 2)} s`,
          "Gives one estimate, no range.",
        ]} />
        <Fig title="Bayesian" lines={[
          `Wear curve error ${fixed(bayes.curve_mae, 2)} s, single lap ${fixed(bayes.lap_mae, 2)} s`,
          cov ? `Its 90% ranges held the real average ${pct(cov.all)} of the time: ${pct(cov.unseen_circuit)} on new circuits, ${pct(cov.seen_circuit)} on known ones.` : "",
          "Calibration is good on new circuits and too confident on known ones.",
        ].filter(Boolean)} />
      </div>
      <div className="overflow-x-auto">
        <table className="min-w-[46rem] border-collapse text-[13.5px]">
          <caption className="mb-2 text-left t-small text-text-2">
            Wear curve error by held-out race, seconds a lap. Darker cells are worse; the best model per race is underlined.
          </caption>
          <thead>
            <tr className="t-small text-text-2">
              <th scope="col" className="py-1.5 pr-4 text-left font-medium">Race</th>
              {TYRE_MODELS.map(([k, l]) => (
                <th key={k} scope="col" className="px-2 py-1.5 text-right font-medium">{l}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {races.map((r) => {
              const row = TYRE_MODELS.map(([k]) => t[k]?.[`race:${r}`]?.curve_mae as number | undefined);
              const best = Math.min(...row.filter((v): v is number => v != null));
              return (
                <tr key={r} className="border-t border-gantry/60">
                  <th scope="row" className="py-1.5 pr-4 text-left font-normal">{race(r)}</th>
                  {row.map((v, i) => <Heat key={i} v={v} lo={lo} hi={hi} best={v === best} />)}
                </tr>
              );
            })}
            <tr className="border-t border-text/40">
              <th scope="row" className="py-1.5 pr-4 text-left font-semibold">By compound</th>
              <td colSpan={TYRE_MODELS.length} />
            </tr>
            {(["SOFT", "MEDIUM", "HARD"] as const).map((c) => {
              const row = TYRE_MODELS.map(([k]) => t[k]?.[`compound_${c}`]?.curve_mae as number | undefined);
              const best = Math.min(...row.filter((v): v is number => v != null));
              return (
                <tr key={c} className="border-t border-gantry/60">
                  <th scope="row" className="py-1.5 pr-4 text-left font-normal">
                    <TyreChip compound={c} size={15} /> <span className="ml-1">{c.charAt(0) + c.slice(1).toLowerCase()}</span>
                  </th>
                  {row.map((v, i) => <Heat key={i} v={v} lo={lo} hi={hi} best={v === best} />)}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

function Fig({ title, lines }: { title: string; lines: string[] }) {
  return (
    <div>
      <h3 className="font-semibold">{title}</h3>
      {lines.map((l) => (
        <p key={l} className="text-text-2">{l}</p>
      ))}
    </div>
  );
}

function LapTimeSection({ lt, tracks }: { lt: any; tracks: any }) {
  const held = lt?.held_out_test_races;
  const dry = lt?.held_out_dry_test_races;
  const byRace = Object.entries((lt?.held_out_test_races_mae_h1_by_race ?? {}) as Record<string, number>).sort((a, b) => b[1] - a[1]);
  const max = Math.max(0.1, ...byRace.map(([, v]) => v));
  return (
    <Section title="Lap-time models" aside={lt?.n_train_races ? `Trained on ${lt.n_train_races} races; ${byRace.length} held out` : undefined}>
      <div className="grid gap-8 lg:grid-cols-2">
        <div>
          <h3 className="font-semibold">Baseline (XGBoost), the one in use</h3>
          {held ? (
            <>
              <p className="text-text-2">
                Next lap: {fixed(held.mae_h1, 2)} s average error (RMSE {fixed(held.rmse_h1, 2)} s) against {fixed(held.baseline_mae_h1, 2)} s for
                repeating recent pace. Dry races only: {fixed(dry?.mae_h1, 2)} s. Big misses are rain, safety cars and incidents.
              </p>
              <dl className="mt-3 flex flex-col gap-1.5">
                {byRace.map(([r, v]) => (
                  <div key={r} className="grid grid-cols-[9rem_1fr_3.5rem] items-center gap-3">
                    <dt>{race(r)}</dt>
                    <dd className="h-2.5 bg-gantry/60">
                      <div className="h-full bg-text-2" style={{ width: `${(v / max) * 100}%` }} />
                    </dd>
                    <dd className="t-condensed text-right">{fixed(v, 2)} s</dd>
                  </div>
                ))}
              </dl>
            </>
          ) : (
            <p className="text-text-2">No held-out numbers on disk.</p>
          )}
        </div>
        <div>
          <h3 className="font-semibold">Graph network (GNN)</h3>
          {tracks ? (
            <pre className="text-text-2">{JSON.stringify(tracks, null, 1)}</pre>
          ) : (
            <div className="text-text-2">
              <p>Not compared yet. No GNN has been trained, and the held-out comparison against the baseline has not been run, so there is no honest number to show.</p>
              <p className="mt-2">
                To produce one: <code className="text-text">python -m src.models.lap_time_gnn</code>, then{" "}
                <code className="text-text">python scripts/run_lap_time_eval.py</code>. Both models are then scored on the same held-out laps.
              </p>
            </div>
          )}
        </div>
      </div>
    </Section>
  );
}

const SUBSETS = [
  { value: "all", label: "All races" },
  { value: "held_out_races", label: "Held-out races" },
  { value: "tag_wet", label: "Wet" },
  { value: "tag_sc_heavy", label: "Safety-car heavy" },
] as const;
const CONTENDERS: [string, string][] = [
  ["search", "Search"],
  ["gametheory", "Game theory"],
  ["rl", "RL"],
  ["real", "What the team did"],
];

function Backtest({ bt, error, rl }: { bt?: any; error?: string; rl?: any }) {
  const [subset, setSubset] = useState<string>("all");
  if (error) return <Section title="Three engines against history"><p className="text-text-2">{error}</p></Section>;
  if (!bt) return <Section title="Three engines against history"><p className="text-text-2">Loading the backtest…</p></Section>;
  const s = bt.summary;
  const block = s[subset] ?? { n_points: 0 };
  const cal = s.simulator_calibration;
  return (
    <>
      <Section
        title={<>Three engines against history: <Term term="regret">regret</Term></>}
        aside="One lap before a real pit stop, each engine makes its call; every call and the team's real one are re-simulated on a shared seed"
      >
        <Segmented label="Races" value={subset} onChange={setSubset} options={SUBSETS.map((x) => ({ ...x }))} className="mb-4" />
        {!block.n_points ? (
          <p className="text-text-2">No decision points in this group.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-[40rem] border-collapse text-[13.5px]">
              <caption className="mb-2 text-left t-small text-text-2">
                {block.n_points} decision points. Regret: places lost against the best option, 0 is perfect.
              </caption>
              <thead>
                <tr className="t-small text-text-2">
                  {["Strategy", "Decisions", "Mean regret", "95% range", "Picked the best", "Better than the team", "Same", "Worse"].map((h, i) => (
                    <th key={h} scope="col" className={cn("py-1.5 font-medium", i ? "px-3 text-right" : "pr-4 text-left")}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {CONTENDERS.filter(([k]) => block[k]).map(([k, label]) => {
                  const b = block[k];
                  const vr = b.vs_real ?? {};
                  return (
                    <tr key={k} className={cn("border-t border-gantry/60", k === "real" && "border-t-text/40")}>
                      <th scope="row" className="py-1.5 pr-4 text-left font-normal">{label}</th>
                      <td className="t-condensed px-3 text-right">{b.n}</td>
                      <td className="t-condensed px-3 text-right font-semibold">{fixed(b.mean_regret, 2)}</td>
                      <td className="t-condensed px-3 text-right text-text-2">{b.mean_regret_ci95 ? `${fixed(b.mean_regret_ci95[0], 2)} to ${fixed(b.mean_regret_ci95[1], 2)}` : "–"}</td>
                      <td className="t-condensed px-3 text-right">{b.picked_best_pct != null ? `${fixed(b.picked_best_pct, 0)}%` : "–"}</td>
                      <td className="t-condensed px-3 text-right">{vr.better_pct != null ? `${fixed(vr.better_pct, 0)}%` : "–"}</td>
                      <td className="t-condensed px-3 text-right">{vr.tie_pct != null ? `${fixed(vr.tie_pct, 0)}%` : "–"}</td>
                      <td className="t-condensed px-3 text-right">{vr.worse_pct != null ? `${fixed(vr.worse_pct, 0)}%` : "–"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {cal && (
          <p className="mt-4 max-w-[78ch] text-text-2">
            How far to trust the table: re-simulating what each team really did lands {fixed(cal.mae_real_strategy_vs_actual_finish, 1)} places from the
            real result on average (correlation {fixed(cal.correlation, 2)}, {cal.n} points). The engines are judged inside the same simulator they plan
            with, which flatters them; the team's real choice was made without it.
          </p>
        )}
        {rl?.held_out && (
          <p className="mt-2 max-w-[78ch] text-text-2">
            RL policy on {rl.held_out.n_states} states from races it never saw: regret {fixed(rl.held_out.rl_policy?.mean_regret, 2)}, against{" "}
            {fixed(rl.held_out.always_stay_out?.mean_regret, 2)} for always staying out and {fixed(rl.held_out.random?.mean_regret, 2)} for choosing at random.
          </p>
        )}
      </Section>
      <Section title="Every decision point" aside="Each engine's choice, and its regret in places">
        <div className="max-h-[32rem] overflow-auto" tabIndex={0} aria-label="Every decision point">
          <table className="w-full min-w-[52rem] border-collapse text-[13.5px]">
            <thead className="sticky top-0 bg-tarmac">
              <tr className="t-small text-text-2">
                {["Race", "Driver", "Lap", "The team did", "Finished", "Search", "Game theory", "RL"].map((h, i) => (
                  <th key={h} scope="col" className={cn("py-1.5 font-medium", i === 2 || i === 4 ? "px-2 text-right" : "pr-3 text-left")}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(bt.points ?? []).map((p: any, i: number) => (
                <tr key={i} className="border-t border-gantry/60">
                  <td className="py-1.5 pr-3">{race(p.race_id)}</td>
                  <td className="pr-3 font-semibold">{p.driver}</td>
                  <td className="t-condensed px-2 text-right">{p.decision_lap}</td>
                  <td className="pr-3">
                    {p.real?.pit_laps?.length ? (
                      <span className="inline-flex items-center gap-1.5">
                        Lap {p.real.pit_laps.join(", ")}
                        {(p.real.compounds ?? []).map((c: string, j: number) => <TyreChip key={j} compound={c} size={15} />)}
                      </span>
                    ) : (
                      "–"
                    )}
                  </td>
                  <td className="t-condensed px-2 text-right">{p.actual_finish != null ? `P${p.actual_finish}` : "–"}</td>
                  {(["search", "gametheory", "rl"] as const).map((e) => (
                    <td key={e} className="pr-3">
                      {p.engines?.[e]?.strategy ? (
                        <>
                          {String(p.engines[e].strategy).replace(/_/g, " ").toLowerCase()}{" "}
                          <span className={cn("t-condensed", p.engines[e].regret > 0.5 ? "font-semibold" : "text-text-2")}>{fixed(p.engines[e].regret, 2)}</span>
                        </>
                      ) : (
                        "–"
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
    </>
  );
}
