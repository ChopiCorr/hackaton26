import React, { useEffect, useState } from "react";
import { Fingerprint, Play, FlaskConical, History } from "lucide-react";
import { api, useData } from "./data";

function Verdict({ v, openEvent, events }) {
  const cause = v.root_cause || {};
  const repair = v.workshop_repair_assessment;
  return (
    <>
      <section className="card report">
        <div className="eyebrow">
          <Fingerprint size={15} /> AGENT VERDICT
        </div>
        <h2>{cause.statement}</h2>
        <p>{v.case_summary}</p>
        <div className="tags">
          <b>{cause.confidence} confidence</b>
          {cause.component && <b>{cause.component}</b>}
        </div>
        {cause.onset && <p>Onset · {cause.onset}</p>}
        {cause.trigger && <p>Trigger · {cause.trigger}</p>}
      </section>
      <section className="card report">
        <h2>Hypothesis review</h2>
        {v.hypotheses?.map((h) => (
          <article key={h.id}>
            <div className="eyebrow">
              {h.kind} · {h.status}
            </div>
            <h3>{h.statement}</h3>
            <p>{h.reasoning}</p>
            {h.evidence?.map((e, i) => (
              <blockquote key={i}>
                <strong>
                  {e.supports ? "Supporting" : "Contradicting"} evidence
                </strong>
                <p>{e.finding}</p>
                <small>
                  {e.tool} · {e.when}
                </small>
              </blockquote>
            ))}
          </article>
        ))}
      </section>
      <section className="card report">
        <h2>Causal chain</h2>
        <ol>
          {v.causal_chain?.map((s) => (
            <li key={s.step}>
              <strong>{s.description}</strong>
              <p>{s.evidence}</p>
              <small>{s.when}</small>
            </li>
          ))}
        </ol>
        {repair && (
          <>
            <h3>Workshop repair assessment</h3>
            <p>
              {repair.quoted_repair} ·{" "}
              {repair.justified ? "Justified" : "Not justified"}
            </p>
            <p>{repair.reason}</p>
          </>
        )}
        {[
          ["Recommended actions", v.recommended_actions],
          ["Missing data", v.missing_data],
        ].map(
          ([title, items]) =>
            items?.length > 0 && (
              <div key={title}>
                <h3>{title}</h3>
                <ul>
                  {items.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
            ),
        )}
        {v.charts?.map((c, i) => (
          <div key={i}>
            <strong>{c.title}</strong>
            <p>{c.why}</p>
            {events.some((e) => e.event_id === c.event_id) && (
              <button onClick={() => openEvent(c.event_id)}>
                Inspect {c.event_id}
              </button>
            )}
          </div>
        ))}
      </section>
    </>
  );
}

export function Investigations({ health, openEvent, events }) {
  const [revision, refresh] = useState(0),
    list = useData("investigations", revision);
  const [chosen, choose] = useState(""),
    [effort, setEffort] = useState("low"),
    [busy, setBusy] = useState(false),
    [notice, setNotice] = useState("");
  const id = chosen || list.data?.[0]?.id;
  const [record, setRecord] = useState(null);
  useEffect(() => {
    setRecord(null);
    if (!id) return;
    const controller = new AbortController();
    let timer,
      cursor = 0,
      trace = [];
    async function poll() {
      try {
        const r = await api(
          "investigations/" + encodeURIComponent(id) + "?since=" + cursor,
          { signal: controller.signal },
        );
        if (controller.signal.aborted) return;
        // Each poll returns only new events. trace_total is the offset for the next request.
        cursor = r.trace_total;
        trace = trace.concat(r.trace || []);
        setRecord({ ...r, trace });
        setNotice("");
        if (["starting", "running"].includes(r.status))
          timer = setTimeout(poll, 2500);
      } catch (e) {
        if (!controller.signal.aborted) setNotice(e.message);
      }
    }
    poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [id, revision]);
  async function launch() {
    setBusy(true);
    setNotice("");
    try {
      const r = await api("investigations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ effort }),
      });
      choose(r.id);
      refresh((n) => n + 1);
    } catch (e) {
      setNotice(e.message);
    } finally {
      setBusy(false);
    }
  }
  const run = record?.id === id ? record : null;
  return (
    <>
      <section className="card report">
        <div className="eyebrow">
          <FlaskConical size={16} /> DR. HOUSE
        </div>
        <h2>Agent investigation</h2>
        <p>
          Test cell degradation, cooling faults and operating conditions against
          the case evidence.
        </p>
        <div className="controls">
          <label>
            Effort{" "}
            <select value={effort} onChange={(e) => setEffort(e.target.value)}>
              <option value="low">Low</option>
              <option value="high">High</option>
              <option value="max">Maximum</option>
            </select>
          </label>
          <button
            className="primary"
            disabled={
              busy || !health?.llm_configured || !health?.scenario_ready
            }
            onClick={launch}
          >
            <Play size={15} /> {busy ? "Starting…" : "Start investigation"}
          </button>
        </div>
        {health && !health.llm_configured && (
          <p className="note">
            Agent offline. Configure the LLM API key on the backend to start a
            run.
          </p>
        )}
      </section>
      <section className="card report">
        <div className="card-head">
          <h2>
            <History size={20} /> Run history
          </h2>
          <button onClick={() => refresh((n) => n + 1)}>Refresh</button>
        </div>
        {list.error || notice ? (
          <p role="alert">{notice || list.error}</p>
        ) : null}
        {list.data?.length > 0 ? (
          <select
            aria-label="Investigation"
            value={id}
            onChange={(e) => choose(e.target.value)}
          >
            {list.data.map((r) => (
              <option key={r.id}>{r.id}</option>
            ))}
          </select>
        ) : (
          <p>
            {list.data ? "No saved investigations." : "Loading investigations…"}
          </p>
        )}
        {run && (
          <>
            <p className="mono">
              {run.status} · {run.tool_calls} tool calls · {run.effort} effort
            </p>
            {run.error && <p role="alert">{run.error}</p>}
            <details>
              <summary>Investigation timeline</summary>
              {run.trace
                .filter((e) => !["reasoning", "verdict"].includes(e.type))
                .map((e, i) => (
                  <p className="trace" key={i}>
                    <small>{e.t}</small>
                    <strong>
                      {e.type.replaceAll("_", " ")} {e.tool}
                    </strong>
                    {e.text ||
                      e.error ||
                      e.problems?.join(" · ") ||
                      (e.input && JSON.stringify(e.input))}
                  </p>
                ))}
            </details>
          </>
        )}
      </section>
      {run?.verdict && (
        <Verdict v={run.verdict} openEvent={openEvent} events={events} />
      )}
    </>
  );
}
