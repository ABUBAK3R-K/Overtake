import { useEffect, useRef } from "react";
import { useLocation, useNavigate, useParams } from "react-router";
import type { Engine, PaceModel, ViewId } from "@/lib/types";
import { useReplay, VIEWS } from "./store";

const ENGINES: Engine[] = ["search", "gametheory", "rl"];
const MODELS: PaceModel[] = ["baseline", "gnn"];

/**
 * The URL is the shareable form of the replay state:
 *   /:raceId/:view?lap=20&driver=VER&engine=search&model=baseline
 * URL -> store on load and on back/forward; store -> URL on every change.
 * Lap changes replace the history entry (scrubbing would flood it); everything
 * else pushes, so Back undoes a race, view, driver or engine change.
 */
export function useUrlSync() {
  const params = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const hydrated = useRef(false);

  // URL -> store
  useEffect(() => {
    const q = new URLSearchParams(location.search);
    const view = VIEWS.some((v) => v.id === params.view) ? (params.view as ViewId) : "race";
    const engine = q.get("engine") as Engine;
    const model = q.get("model") as PaceModel;
    const lap = Number(q.get("lap"));
    useReplay.getState().hydrate({
      raceId: params.raceId ?? "2023_bahrain",
      view,
      lap: Number.isFinite(lap) && lap >= 1 ? lap : 1,
      driver: q.get("driver") || null,
      engine: ENGINES.includes(engine) ? engine : "search",
      model: MODELS.includes(model) ? model : "baseline",
    });
    hydrated.current = true;
  }, [params.raceId, params.view, location.search]);

  // store -> URL
  useEffect(() => {
    let last = useReplay.getState();
    let timer: number | undefined;
    const write = () => {
      const s = useReplay.getState();
      const q = new URLSearchParams({ lap: String(s.lap), engine: s.engine, model: s.model });
      if (s.driver) q.set("driver", s.driver);
      const url = `/${s.raceId}/${s.view}?${q}`;
      if (url === `${window.location.pathname}${window.location.search}`) return;
      const onlyLap =
        s.raceId === last.raceId && s.view === last.view && s.driver === last.driver &&
        s.engine === last.engine && s.model === last.model;
      navigate(url, { replace: onlyLap || !hydrated.current });
      last = s;
    };
    const unsub = useReplay.subscribe((s, prev) => {
      if (s.lap !== prev.lap && s.raceId === prev.raceId && s.view === prev.view) {
        window.clearTimeout(timer);
        timer = window.setTimeout(write, 150); // throttle while scrubbing or playing
      } else {
        window.clearTimeout(timer);
        write();
      }
    });
    return () => {
      unsub();
      window.clearTimeout(timer);
    };
  }, [navigate]);
}
