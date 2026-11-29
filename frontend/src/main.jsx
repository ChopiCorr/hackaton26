import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowLeft,
  CalendarDays,
  ChevronRight,
  CircuitBoard,
  Fingerprint,
  Gauge,
  FileJson,
  CircleHelp,
  Layers3,
  LayoutDashboard,
  ListFilter,
  ListTree,
  Radio,
  ScanLine,
  TriangleAlert,
  Waypoints,
} from "lucide-react";
import { fmtDate, eventNames } from "./data";
import { ImportLog } from "./ImportLog";
import { millis, timeLabel } from "./log";
import { Telemetry } from "./Telemetry";
import { Investigations } from "./Investigations";
import "./style.css";

const pages = [
  ["Overview", LayoutDashboard],
  ["Event log", ListTree],
  ["Investigations", Fingerprint],
];
function Metric({ icon: Icon, label, value, unit, detail, tone }) {
  return (
    <article className="metric">
      <div className="metric-label">
        <Icon size={17} />
        {label}
      </div>
      <div className={"value " + (tone || "")}>
        {value}
        <small>{unit}</small>
      </div>
      <span>{detail}</span>
    </article>
  );
}
function sessionDuration(event) {
  const seconds = Math.round((millis(event.end) - millis(event.start)) / 1000);
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  return seconds < 60
    ? seconds + " s"
    : Math.floor(seconds / 60) +
        " min" +
        (seconds % 60 ? " " + (seconds % 60) + " s" : "");
}

function EventLog({ data, inspect, preview = false, openAll }) {
  const [filter, setFilter] = useState("all"),
    [dtcOnly, toggle] = useState(false);
  const rows = data.events
    .filter(
      (e) =>
        (filter === "all" || e.type === filter) &&
        (!dtcOnly || e.dtc_codes.length),
    )
    .sort((a, b) => millis(b.start) - millis(a.start));
  const shown = preview ? rows.slice(0, 5) : rows;
  return (
    <section className="card report session-list">
      <div className="card-head">
        <div>
          <div className="eyebrow">
            <ListTree size={15} /> EVENT LOG
          </div>
          <h2>
            {preview ? "Choose a session to explore" : "Recorded sessions"}
          </h2>
        </div>
        {preview ? (
          <button onClick={openAll}>
            View all sessions <ChevronRight size={16} />
          </button>
        ) : (
          <ListFilter size={20} />
        )}
      </div>
      <p className="session-intro">
        {preview
          ? "Start with a drive or charge, then inspect its measurements and diagnostic signals. Latest sessions shown first."
          : "Select a drive or charge to open its charts and analysis. Latest sessions shown first."}
      </p>
      {!preview && (
        <div className="controls">
          <select
            aria-label="Event type"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          >
            <option value="all">All event types</option>
            {Object.entries(eventNames).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
          <label>
            <input
              type="checkbox"
              checked={dtcOnly}
              onChange={(e) => toggle(e.target.checked)}
            />{" "}
            With diagnostic codes
          </label>
        </div>
      )}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {[
                "Session",
                "Start",
                "Activity",
                "Duration",
                "Diagnostics",
                "",
              ].map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((e) => (
              <tr key={e.event_id}>
                <td className="mono">{e.event_id}</td>
                <td>{timeLabel(e.start)}</td>
                <td>
                  <span className={"session-type type-" + e.type}>
                    {eventNames[e.type] || e.type}
                  </span>
                </td>
                <td className="session-duration">{sessionDuration(e)}</td>
                <td>
                  <span
                    title={e.dtc_codes.join(", ")}
                    className={
                      e.dtc_codes.length ? "session-alert" : "session-clear"
                    }
                  >
                    {e.dtc_codes.length
                      ? e.dtc_codes.length +
                        " code" +
                        (e.dtc_codes.length === 1 ? "" : "s")
                      : "No codes"}
                  </span>
                </td>
                <td>
                  <button
                    aria-label={"Analyze session " + e.event_id}
                    onClick={() => inspect(e.event_id)}
                  >
                    Analyze <ChevronRight size={15} />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {!rows.length && <p>No matching events.</p>}
      </div>
    </section>
  );
}

const codeNames = {
  CELL_VOLTAGE_DEVIATION: "Cell voltage differs from its neighbours",
  MODULE_TEMP_HIGH: "High module temperature",
  CHARGE_CURRENT_DERATED: "Charging current limited",
  POWER_LIMIT_ACTIVE: "Driving power limited",
};

function DiagnosticSignals({
  counts = {},
  changePage,
  hasFaultLog,
  sessionCodes,
}) {
  const [help, setHelp] = useState(false);
  const session = !!sessionCodes;
  const entries = session
    ? sessionCodes.map((code) => [code, null])
    : Object.entries(counts).sort((a, b) => b[1] - a[1]);
  return (
    <section className="card codes">
      <div className="eyebrow">
        <Radio size={15} /> BMS RECORD
      </div>
      <h2>Diagnostic signals</h2>
      <div
        className="signal-help"
        onMouseEnter={() => setHelp(true)}
        onMouseLeave={() => setHelp(false)}
        onBlur={() => setHelp(false)}
      >
        <button
          aria-label="About diagnostic signals"
          aria-expanded={help}
          aria-describedby={help ? "signals-tip" : undefined}
          onFocus={() => setHelp(true)}
          onClick={() => setHelp(true)}
          onKeyDown={(e) => {
            if (e.key === "Escape") setHelp(false);
          }}
        >
          <CircleHelp size={18} />
        </button>
        {help && (
          <div id="signals-tip" role="tooltip">
            The battery management system (BMS) records unusual readings and
            protective actions.{" "}
            {session
              ? "These codes are associated with the selected session."
              : "Counts show how often each signal occurred in the whole file."}{" "}
            Inspect the measurements around an event to investigate its cause.
          </div>
        )}
      </div>
      {entries.map(([code, n]) => (
        <div key={code} className="code-row">
          <div>
            <span>
              {codeNames[code] || code.replaceAll("_", " ").toLowerCase()}
            </span>
            {!session && <b>{n}</b>}
          </div>
          {!session && (
            <div className="bar">
              <i
                style={{ width: (100 * n) / Math.max(1, entries[0][1]) + "%" }}
              />
            </div>
          )}
        </div>
      ))}
      {!entries.length && (
        <p>
          {hasFaultLog
            ? session
              ? "No diagnostic codes recorded for this session."
              : "No diagnostic codes recorded."
            : "This file contains measurements only."}
        </p>
      )}
      <button className="text-btn" onClick={() => changePage("Event log")}>
        {session ? "Back to sessions" : "Inspect event log"}{" "}
        <ListTree size={15} />
      </button>
    </section>
  );
}
function Workspace({ log, onReplace }) {
  const [page, setPage] = useState("Overview"),
    [day, setDay] = useState(""),
    [selected, select] = useState("");
  const counts = log.counts,
    events = log.events;
  const visible = events.filter((e) => !day || e.days.includes(day));
  const activeEvent = visible.find((e) => e.event_id === selected);
  const flag = log.flag;
  function inspect(event) {
    if (!visible.some((e) => e.event_id === event)) setDay("");
    select(event);
    setPage("Event log");
    window.scrollTo(0, 0);
  }
  function openSessions() {
    select("");
    setDay("");
    setPage("Event log");
    window.scrollTo(0, 0);
  }
  const numDtcs = Object.values(counts).reduce((a, b) => a + b, 0);
  return (
    <>
      <header className="top">
        <div className="brand">
          <div className="brand-icon">
            <Activity size={23} />
          </div>
          IonTrace <span>/</span>
          <small>Battery Forensics</small>
        </div>
        <button onClick={onReplace}>
          <FileJson size={16} /> Change log
        </button>
      </header>
      <aside>
        <div className="navlabel">WORKSPACE</div>
        <nav>
          {pages.map(([p, Icon]) => (
            <button
              key={p}
              aria-current={page === p ? "page" : undefined}
              onClick={() => {
                setPage(p);
                if (p === "Event log") select("");
                window.scrollTo(0, 0);
              }}
            >
              <Icon size={18} />
              {p}
            </button>
          ))}
        </nav>
        <div className="aside-bottom">
          <CircuitBoard size={20} />
          EV diagnostic suite
        </div>
      </aside>
      <main>
        <div className="crumb">
          <FileJson size={15} />
          {log.name}
          <ChevronRight size={13} />
          {page}
          {page === "Event log" && activeEvent && (
            <>
              <ChevronRight size={13} />
              {activeEvent.event_id}
            </>
          )}
        </div>
        <div className="heading">
          <div>
            <h1>{page === "Overview" ? "Case overview" : page}</h1>
            <p>
              {log.vehicle.model}
              {log.vehicle.id && " · " + log.vehicle.id}
            </p>
          </div>
        </div>
        {page === "Event log" && (
          <div className="day-filter">
            <CalendarDays size={17} />
            <label>
              Recording day{" "}
              <select
                value={day}
                disabled={!log.days.length}
                onChange={(e) => {
                  setDay(e.target.value);
                  select("");
                }}
              >
                <option value="">
                  {log.days.length ? "All days" : "Elapsed time only"}
                </option>
                {log.days.map((d) => (
                  <option key={d} value={d}>
                    {fmtDate(d + "T12:00:00")}
                  </option>
                ))}
              </select>
            </label>
            <small>
              {visible.length} {visible.length === 1 ? "event" : "events"}
            </small>
          </div>
        )}
        {page === "Investigations" ? (
          <Investigations log={log} openEvent={inspect} events={events} />
        ) : page === "Event log" ? (
          <>
            <div hidden={!!activeEvent}>
              <EventLog data={{ events: visible }} inspect={inspect} />
            </div>
            {activeEvent && (
              <>
                <section className="card report session-detail">
                  <button className="text-btn" onClick={() => select("")}>
                    <ArrowLeft size={16} /> Back to sessions
                  </button>
                  <div className="session-detail-heading">
                    <div>
                      <div className="eyebrow">SESSION ANALYSIS</div>
                      <h2>
                        {activeEvent.event_id}{" "}
                        <span
                          className={"session-type type-" + activeEvent.type}
                        >
                          {eventNames[activeEvent.type] || activeEvent.type}
                        </span>
                      </h2>
                      <p>
                        {timeLabel(activeEvent.start)} —{" "}
                        {timeLabel(activeEvent.end)}
                      </p>
                    </div>
                    <div className="session-duration">
                      <strong>{sessionDuration(activeEvent)}</strong>
                      <small>Recorded duration</small>
                    </div>
                  </div>
                </section>
                <div className="analysis-layout">
                  <Telemetry
                    key={activeEvent.event_id}
                    log={log}
                    day={day}
                    id={activeEvent.event_id}
                    focus={flag?.module || 1}
                  />
                  <DiagnosticSignals
                    hasFaultLog={!!log.caseId}
                    sessionCodes={activeEvent.dtc_codes}
                    changePage={() => select("")}
                  />
                </div>
              </>
            )}
          </>
        ) : (
          <>
            <section className="case-banner">
              <div>
                <div className="eyebrow">
                  <ScanLine size={16} /> VEHICLE CASE FILE
                </div>
                <h2>
                  {log.pack
                    ? "Traction battery / " + log.pack.chemistry
                    : "Battery measurements"}
                </h2>
                <p>
                  {log.pack
                    ? log.pack.modules.length +
                      " modules · " +
                      log.pack.cells_in_series +
                      " series cells · " +
                      log.pack.cooling +
                      " cooling"
                    : log.vehicle.model + " driving log"}
                </p>
                {flag && (
                  <span className="flag">
                    BMS flagged · Module {flag.module} / Cell {flag.cell}
                  </span>
                )}
              </div>
              <div className="pack-mark" aria-hidden="true">
                <CircuitBoard size={64} />
              </div>
            </section>
            <div className="metrics">
              <Metric
                icon={Gauge}
                label="Measurements"
                value={log.signals.channels.length}
                unit={
                  log.signals.channels.length === 1 ? "channel" : "channels"
                }
                detail="Recorded in the file"
              />
              <Metric
                icon={TriangleAlert}
                label="Diagnostic signals"
                value={log.caseId ? numDtcs : "—"}
                unit={log.caseId ? (numDtcs === 1 ? "record" : "records") : ""}
                detail={
                  log.caseId
                    ? "Across the complete file"
                    : "No fault memory supplied"
                }
                tone="orange"
              />
              <Metric
                icon={Waypoints}
                label="Operating history"
                value={events.length}
                unit={events.length === 1 ? "event" : "events"}
                detail="Across the complete file"
              />
            </div>
            <div className="analysis-layout">
              <EventLog
                data={{ events }}
                inspect={inspect}
                preview
                openAll={openSessions}
              />
              <DiagnosticSignals
                counts={counts}
                hasFaultLog={!!log.caseId}
                changePage={openSessions}
              />
            </div>
            <section className="card report">
              <div className="eyebrow">
                <Layers3 size={15} /> WORKSHOP INTAKE
              </div>
              <h2>Preliminary assessment</h2>
              <p>
                {log.workshop_preliminary_diagnosis ||
                  "No preliminary diagnosis supplied."}
              </p>
              {log.customer_complaint?.length > 0 && (
                <ul>
                  {log.customer_complaint.map((s, i) => (
                    <li key={i}>{s}</li>
                  ))}
                </ul>
              )}
              <button onClick={() => setPage("Investigations")}>
                <Fingerprint size={16} /> Review agent diagnosis
              </button>
            </section>
          </>
        )}
      </main>
    </>
  );
}
function App() {
  const [log, setLog] = useState(null),
    [importing, setImporting] = useState(true);
  if (importing)
    return (
      <ImportLog
        onOpen={(next) => {
          setLog(next);
          setImporting(false);
        }}
        cancel={log ? () => setImporting(false) : null}
      />
    );
  return <Workspace log={log} onReplace={() => setImporting(true)} />;
}
createRoot(document.getElementById("root")).render(<App />);
