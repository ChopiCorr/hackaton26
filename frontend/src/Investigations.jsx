import React, { useEffect, useState } from "react";
import { Fingerprint, Play, FlaskConical, History } from "lucide-react";
import { api, useData } from "./data";
import { confidenceEstimate, HypothesisConfidence } from "./HypothesisConfidence";

function Verdict({ v, openEvent, events }) {
  const cause = v.root_cause || {};
  const repair = v.workshop_repair_assessment;
  const hypotheses = [...(v.hypotheses || [])].sort(
    (a, b) => (confidenceEstimate(b) ?? -1) - (confidenceEstimate(a) ?? -1),
  );
  return (
    <>
      <section className="card report diagnosis" aria-label="Agent diagnosis">
        <div className="eyebrow verdict-label">
          <Fingerprint size={18} /> AGENT DIAGNOSIS
        </div>
        <h2>{cause.statement}</h2>
        <div className="tags">
          <b>{cause.confidence} confidence</b>
        </div>
        {cause.onset && <p>Onset · {cause.onset}</p>}
        {cause.trigger && <p>Trigger · {cause.trigger}</p>}
      </section>
      <section className="card report">
        <h2>Hypothesis review</h2>
        <p className="confidence-note">
          Confidence is the agent's uncalibrated assessment of each hypothesis
          based on the evidence. Hypotheses can overlap; estimates do not need to
          add up to 100%. Sorted from highest to lowest confidence; unassessed
          hypotheses appear last.
        </p>
        {hypotheses.map((h) => (
          <details className="hypothesis" key={h.id}>
            <summary>
              <span className="hypothesis-summary">
                <span className="eyebrow">
                  {h.kind} · {h.status}
                </span>
                <span className="hypothesis-heading">
                  <span className="hypothesis-title">{h.statement}</span>
                  <HypothesisConfidence hypothesis={h} />
                </span>
              </span>
            </summary>
            <p>{h.reasoning}</p>
            {h.confidence_reason && (
              <p className="confidence-reason">
                <strong>Confidence assessment: </strong>
                {h.confidence_reason}
              </p>
            )}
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
          </details>
        ))}
      </section>
      <section className="card report">
        <details className="causal-chain">
          <summary>Causal chain</summary>
          <ol>
            {v.causal_chain?.map((s) => (
              <li key={s.step}>
                <strong>{s.description}</strong>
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
              {events.some((e) => e.event_id === c.event_id) && (
                <button onClick={() => openEvent(c.event_id)}>
                  Inspect {c.event_id}
                </button>
              )}
            </div>
          ))}
        </details>
      </section>
    </>
  );
}

export function Investigations({ openEvent, events, log }) {
  const [healthRevision, refreshHealth] = useState(0);
  const healthState = useData("health", healthRevision);
  const health = healthState.data;
  useEffect(() => {
    const timer = setInterval(() => refreshHealth((n) => n + 1), 10000);
    return () => clearInterval(timer);
  }, []);
  const [revision, refresh] = useState(0),
    history = useData(log.caseId ? "investigations" : null, revision);
  const list = {
    ...history,
    data: history.data?.filter((r) => r.case_id === log.caseId),
  };
  const [chosen, choose] = useState(""),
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
        body: JSON.stringify({ effort: "max", case_id: log.caseId }),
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
        {healthState.error && (
          <p role="alert">
            Cannot check agent configuration. {healthState.error}
          </p>
        )}
        <div className="controls">
          <button
            className="primary"
            disabled={
              busy ||
              !!log.agentNote ||
              !log.caseId ||
              !health?.llm_configured ||
              !health?.scenario_ready
            }
            onClick={launch}
          >
            <Play size={15} /> {busy ? "Starting…" : "Start Investigations"}
          </button>
        </div>
        {log.agentNote && <p className="note note-error">{log.agentNote}</p>}
        {!log.agentNote && health && !health.llm_configured && (
          <p className="note">
            The backend has no LLM key in its environment. After updating .env,
            recreate the backend container to apply the configuration.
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
            {list.data || !log.caseId
              ? "No investigations for this file."
              : "Loading investigations…"}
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
