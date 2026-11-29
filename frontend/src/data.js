import { useEffect, useState } from "react";

export async function api(path, options = {}) {
  const response = await fetch("/api/" + path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : body.detail?.errors?.join("\n") ||
            "Request failed (HTTP " + response.status + ")",
    );
  }
  return response.json();
}

export function useData(path, revision = 0) {
  const [state, setState] = useState({});
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    setState({ path });
    api(path, { signal: controller.signal })
      .then((data) => setState({ path, data }))
      .catch((e) => {
        if (!controller.signal.aborted) setState({ path, error: e.message });
      });
    return () => controller.abort();
  }, [path, revision]);
  return state.path === path ? state : {};
}

export const eventNames = {
  trip: "Drive",
  dcfc: "DC fast charge",
  ac: "AC charge",
};
export const fmtDate = (t) =>
  t
    ? new Date(t).toLocaleDateString("en-GB", {
        day: "2-digit",
        month: "short",
        year: "numeric",
      })
    : "—";
export const shortTime = (t) => t?.slice(11, 16) || "—";
