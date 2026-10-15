import { create } from "zustand";
import { ApiError } from "./api";

/** Latest progress event per stream, keyed by the query key. */
export const useStreamProgress = create<Record<string, unknown>>(() => ({}));

export const progressKey = (key: readonly unknown[]) => JSON.stringify(key);

/**
 * Read a server-sent-event stream from the backend (`progress` events, then
 * one `result` or `error`). Resolves with the result; progress lands in
 * useStreamProgress under `key` so any component can show it.
 */
export function streamQuery<T>(url: string, key: string, signal?: AbortSignal, onProgress?: (d: unknown) => void): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const es = new EventSource(url);
    let settled = false;
    const done = () => {
      settled = true;
      es.close();
    };
    signal?.addEventListener("abort", () => {
      if (settled) return;
      done();
      reject(new DOMException("The request was replaced by a newer one.", "AbortError"));
    });
    es.addEventListener("progress", (e) => {
      const data = JSON.parse((e as MessageEvent).data);
      useStreamProgress.setState({ [key]: data });
      onProgress?.(data);
    });
    es.addEventListener("result", (e) => {
      done();
      const data = JSON.parse((e as MessageEvent).data) as T;
      useStreamProgress.setState({ [key]: undefined });
      resolve(data);
    });
    // Both the server's own "error" event (with a detail) and a dropped connection land here.
    es.addEventListener("error", (e) => {
      if (settled) return;
      done();
      const raw = (e as MessageEvent).data;
      const detail = raw ? (JSON.parse(raw) as { detail?: string }).detail : undefined;
      reject(new ApiError(raw ? 500 : 0, detail ?? "The connection to the Overtake server dropped. Check that it is still running.", url));
    });
  });
}
