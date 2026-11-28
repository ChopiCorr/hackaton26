import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  CalendarDays,
  ChevronRight,
  CircuitBoard,
  Fingerprint,
  Gauge,
  Layers3,
  LayoutDashboard,
  ListFilter,
  ListTree,
  Radio,
  ScanLine,
  TriangleAlert,
  Waypoints,
} from "lucide-react";
import { useData, fmtDate, eventNames, shortTime } from "./data";
import { Telemetry } from "./Telemetry";
import { Investigations } from "./Investigations";
import "./style.css";

const pages = [
  ["Overview", LayoutDashboard],
  ["Event log", ListTree],
  ["Investigations", Fingerprint],
];
function Pack({ module }) {
  return (
    <svg
      className="pack"
      viewBox="0 0 312 150"
      role="img"
      aria-label={
        "Six-module battery schematic. Module " + module + " flagged."
      }
    >
      <g transform="matrix(1,-.22,.61,.78,14,72)">
        {Array.from({ length: 6 }, (_, i) => {
          const x = (i % 3) * 76,
            y = Math.floor(i / 3) * 46,
            active = i + 1 === module;
          return (
            <g
              key={i}
              transform={"translate(" + x + "," + y + ")"}
              stroke={active ? "#ffa470" : "#69a997"}
            >
              <path d="M0 0h69v36H0z" fill={active ? "#a1512d" : "#28504c"} />
              <path d="M0 36h69v7H0z" fill={active ? "#6b3524" : "#193d3b"} />
              <path d="M69 0v36l0 7V7z" fill="none" />
              {Array.from({ length: 8 }, (_, j) => (
                <line
                  key={j}
                  x1={5 + j * 8.4}
                  x2={5 + j * 8.4}
                  y1="4"
                  y2="31"
                  opacity=".55"
                />
              ))}
              <rect
                x="23"
                y="12"
                width="24"
                height="14"
                rx="2"
                fill={active ? "#ffd1aa" : "#a4c9b9"}
                stroke="none"
              />
              <text
                x="35"
                y="22"
                textAnchor="middle"
                fill="#143733"
                fontSize="9"
                fontFamily="monospace"
              >
                M0{i + 1}
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );
}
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
function EventLog({ data, inspect }) {
  const [filter, setFilter] = useState("all"),
    [dtcOnly, toggle] = useState(false);
  const rows = data.events
    .filter(
      (e) =>
        (filter === "all" || e.type === filter) &&
        (!dtcOnly || e.dtc_codes.length),
    )
    .reverse();
  return (
    <section className="card report">
      <div className="card-head">
        <h2>Recorded events</h2>
        <ListFilter size={20} />
      </div>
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
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {["Event", "Start", "Activity", "Codes", "Telemetry"].map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((e) => (
              <tr key={e.event_id}>
                <td className="mono">{e.event_id}</td>
                <td>
                  {fmtDate(e.start)} · {shortTime(e.start)}
                </td>
                <td>{eventNames[e.type]}</td>
                <td>{e.dtc_codes.join(", ") || "—"}</td>
                <td>
                  <button onClick={() => inspect(e.event_id)}>Inspect</button>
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

function App() {
  const [page, setPage] = useState("Overview"),
    [revision, reload] = useState(0),
    [selected, select] = useState("");
  const health = useData("health", revision),
    file = useData("case", revision),
    log = useData("events", revision);
  const c = file.data,
    events = log.data?.events || [],
    sym = c?.symptoms_observed_by_workshop,
    flag = sym?.flagged_cell;
  const range = sym?.range_at_100pct_km_first_10_trips_vs_last_5;
  const id = selected || events.at(-1)?.event_id;
  function inspect(event) {
    select(event);
    setPage("Overview");
    requestAnimationFrame(() =>
      document
        .querySelector(".chart-card")
        ?.scrollIntoView({ block: "center" }),
    );
  }
  const errors = [health.error, file.error, log.error].filter(Boolean);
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
        <div className="online">
          <i className={health.data ? "ok" : ""} />
          {health.data
            ? "API connected"
            : health.error
              ? "API offline"
              : "Connecting"}
        </div>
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
          <span>
            EV diagnostic suite<small>Dr. House agent</small>
          </span>
        </div>
      </aside>
      <main>
        <div className="crumb">
          Workspace <ChevronRight size={13} /> <b>{page}</b>
        </div>
        <div className="heading">
          <div>
            <h1>{page === "Overview" ? "Case overview" : page}</h1>
            <p>
              {page === "Overview"
                ? "Battery condition, operating history and diagnostic evidence."
                : page === "Event log"
                  ? "Inspect the drives and charging sessions behind the case."
                  : "Review agent runs, competing hypotheses and physical evidence."}
            </p>
          </div>
          {c && (
            <div className="date">
              <CalendarDays size={15} />
              {fmtDate(c.reported_on)}
            </div>
          )}
        </div>
        {errors.length > 0 && (
          <div className="card report" role="alert">
            {errors.join(" · ")}{" "}
            <button onClick={() => reload((n) => n + 1)}>Retry</button>
          </div>
        )}
        {page === "Investigations" ? (
          <Investigations
            health={health.data}
            openEvent={inspect}
            events={events}
          />
        ) : !c || !log.data ? (
          !errors.length && <p>Loading case evidence…</p>
        ) : page === "Event log" ? (
          <EventLog data={log.data} inspect={inspect} />
        ) : (
          <>
            <section className="case-banner">
              <div>
                <div className="eyebrow">
                  <ScanLine size={16} /> VEHICLE CASE FILE
                </div>
                <h2>
                  Traction battery <em>/</em> NMC
                </h2>
                <p>{c.vehicle}</p>
                <span className="flag">
                  <span /> BMS flagged · Module {flag.module} / Cell {flag.cell}
                </span>
              </div>
              <Pack module={flag.module} />
            </section>
            <div className="metrics">
              <Metric
                icon={Gauge}
                label="Displayed range"
                value={range[1]}
                unit="km"
                detail={"Previously " + range[0] + " km at full charge"}
              />
              <Metric
                icon={TriangleAlert}
                label="Diagnostic codes"
                value={Object.keys(sym.dtc_counts).length}
                unit="types"
                detail={
                  Object.values(sym.dtc_counts).reduce((a, b) => a + b, 0) +
                  " recorded occurrences"
                }
                tone="orange"
              />
              <Metric
                icon={Waypoints}
                label="Operating history"
                value={events.length}
                unit="events"
                detail="Drive and charging sessions"
              />
            </div>
            <div className="analysis-layout">
              <Telemetry events={events} id={id} select={select} flag={flag} />
              <section className="card codes">
                <div className="eyebrow">
                  <Radio size={15} /> BMS RECORD
                </div>
                <h2>Diagnostic signals</h2>
                {Object.entries(sym.dtc_counts).map(([code, n]) => (
                  <div key={code} className="code-row">
                    <div>
                      <span>{code.replaceAll("_", " ").toLowerCase()}</span>
                      <b>{n}</b>
                    </div>
                    <div className="bar">
                      <i
                        style={{
                          width:
                            (100 * n) /
                              Math.max(...Object.values(sym.dtc_counts)) +
                            "%",
                        }}
                      />
                    </div>
                  </div>
                ))}
                <button
                  className="text-btn"
                  onClick={() => setPage("Event log")}
                >
                  View event log <ListTree size={15} />
                </button>
              </section>
            </div>
            <section className="card report">
              <div className="eyebrow">
                <Layers3 size={15} /> WORKSHOP INTAKE
              </div>
              <h2>Preliminary diagnosis</h2>
              <p>{c.workshop_preliminary_diagnosis}</p>
              <ul>
                {c.customer_complaint.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
              <button onClick={() => setPage("Investigations")}>
                <Fingerprint size={16} /> Review investigations
              </button>
            </section>
          </>
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
